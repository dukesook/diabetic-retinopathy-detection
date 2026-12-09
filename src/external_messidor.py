"""External test on Messidor-2 (no retraining, nothing tuned on Messidor-2).

Messidor-2: 874 examinations, two macula-centred images per examination (one per eye).
Grades: adjudicated consensus of three retina specialists (Krause et al. 2018), from the
Kaggle dataset google-brain/messidor2-dr-grades (messidor_data.csv; the Kaggle copy
mariaherrerot/messidor2preprocess names the same columns id_code, diagnosis). Ungradable images and
examinations without two gradable eyes are dropped.

The pairing file from ADCIS (messidor-2.csv or .xls) lists the two image names of each
examination. It does not say which image is the left eye. This does not matter: every rule
we use is symmetric in the two eyes (patient = max, gap = |L - R|), so image 1 is stored as
"left" and image 2 as "right" only as names.

Steps (each step skips work that is already done):
  1. --check     find images, pairs and grades, print counts, stop
  2. preprocess  crop + resize to the checkpoint size (same function as EyePACS)
  3. predict     each B3 seed with flip TTA and its EyePACS temperature, then average
  4. decide      CNN alone and the rule sets, with settings chosen on EyePACS validation
  5. report      metrics with paired bootstrap CIs vs CNN alone; the eye-gap table

Example:
    python -m src.external_messidor --root /home/gojironobackup/snandhikonda/messidor2 --check
    python -m src.external_messidor --root /home/gojironobackup/snandhikonda/messidor2
Writes data/messidor512/, outputs/messidor/, results/messidor/
"""
from __future__ import annotations

import argparse
import json
import re
from multiprocessing import Pool, cpu_count
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .common import CHECKPOINTS, DATA, OUTPUTS, RESULTS, ensure_dirs
from .preprocess import crop_and_resize

IMG_RE = re.compile(r"[\w\-.]+\.(png|jpe?g|tif{1,2})$", re.I)
PCOLS = [f"p{k}" for k in range(5)]

# Settings chosen on EyePACS VALIDATION for the B3 ensemble (results/v2_b3_ens, results/v3_b3_ens).
RULE_SETS = {
    "CNN + CP-SAT (C2, flat)": dict(lam=1.0, beta=0.25),
    "FULL: graded + safety (F1 choice)": dict(lam=1.0, beta=0.0, graded=True, safety_tau=0.5),
    "FULL: graded + safety (Exeter choice)": dict(lam=0.25, beta=0.25, graded=True, safety_tau=0.5),
    "FULL without safety rule": dict(lam=1.0, beta=0.0, graded=True),
}


# ------------------------------------------------------------------ step 1: find files
def stem(name: str) -> str:
    return Path(str(name).strip()).stem


def find_images(root: Path) -> dict[str, Path]:
    out = {}
    for p in root.rglob("*"):
        if p.is_file() and IMG_RE.match(p.name):
            out.setdefault(p.stem, p)
    return out


def read_any_table(p: Path) -> pd.DataFrame:
    if p.suffix.lower() in (".xls", ".xlsx"):
        return pd.read_excel(p, header=None, dtype=str)
    return pd.read_csv(p, header=None, dtype=str, sep=None, engine="python")


def find_pairs(root: Path, grades_file: Path) -> list[tuple[str, str]]:
    """Any table (except the grades file) whose rows hold exactly two image names."""
    best = []
    for p in list(root.rglob("*.csv")) + list(root.rglob("*.xls")) + list(root.rglob("*.xlsx")):
        if p.resolve() == grades_file.resolve():
            continue
        try:
            t = read_any_table(p)
        except Exception:
            continue
        pairs = []
        for row in t.itertuples(index=False):
            names = [stem(c) for c in row if isinstance(c, str) and IMG_RE.match(c.strip())]
            if len(names) == 2:
                pairs.append((names[0], names[1]))
        if len(pairs) > len(best):
            best = pairs
            print(f"  pairing table: {p} ({len(pairs)} examinations)")
    return best


def find_grades(root: Path) -> Path:
    for p in root.rglob("*.csv"):
        try:
            cols = set(pd.read_csv(p, nrows=1).columns)
        except Exception:
            continue
        if ({"image_id", "adjudicated_dr_grade"} <= cols) or ({"id_code", "diagnosis"} <= cols):
            return p
    raise SystemExit("grades file not found: need the Kaggle messidor_data.csv "
                     "(columns image_id, adjudicated_dr_grade) somewhere under --root")


def build_table(root: Path) -> tuple[pd.DataFrame, dict[str, Path]]:
    gfile = find_grades(root)
    print(f"  grades: {gfile}")
    g = pd.read_csv(gfile).rename(columns={"id_code": "image_id", "diagnosis": "adjudicated_dr_grade"})
    g["key"] = g["image_id"].map(stem)
    if "adjudicated_gradable" in g.columns:
        g = g[g["adjudicated_gradable"].fillna(0).astype(int) == 1]
    g = g.dropna(subset=["adjudicated_dr_grade"])
    grade = dict(zip(g["key"], g["adjudicated_dr_grade"].astype(int)))
    imgs = find_images(root)
    print(f"  image files found: {len(imgs)}")
    pairs = find_pairs(root, gfile)
    if not pairs:
        raise SystemExit("pairing file not found: need the ADCIS messidor-2.csv (or .xls) under --root")
    rows, dropped = [], 0
    for i, (a, b) in enumerate(pairs):
        if a in grade and b in grade and a in imgs and b in imgs:
            pid = f"m{i:04d}"
            rows += [{"image": a, "patient_id": pid, "eye": "left", "level": grade[a]},
                     {"image": b, "patient_id": pid, "eye": "right", "level": grade[b]}]
        else:
            dropped += 1
    df = pd.DataFrame(rows)
    print(f"  examinations kept: {len(df) // 2}, dropped (ungradable or missing file): {dropped}")
    return df, imgs


# ------------------------------------------------------------------ step 2: preprocess
def _prep(args):
    src, out, size = args
    if out.exists():
        return
    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"cannot read {src}")
    cv2.imwrite(str(out), crop_and_resize(img, size), [cv2.IMWRITE_JPEG_QUALITY, 95])


# ------------------------------------------------------------------ step 3: predict
def predict(df: pd.DataFrame, tags: list[str], img_dir: Path, batch: int) -> np.ndarray:
    import timm
    import torch
    from torch.utils.data import DataLoader

    from .dataset import EyeDataset
    from .predict import get_logits

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    all_p = []
    for t in tags:
        cache = OUTPUTS / "messidor" / f"probs_{t}.csv"
        if cache.exists():
            all_p.append(pd.read_csv(cache)[PCOLS].to_numpy())
            continue
        ck = torch.load(CHECKPOINTS / f"{t}.pt", map_location="cpu", weights_only=False)
        model = timm.create_model(ck["model"], pretrained=False, num_classes=5)
        model.load_state_dict(ck["state_dict"])
        model.to(device)
        info = json.loads((RESULTS / f"predict_info_{t}.json").read_text())
        T, tta = float(info["temperature"]), bool(info.get("tta", True))
        dl = DataLoader(EyeDataset(df, img_dir, ck["size"], False), batch_size=batch,
                        num_workers=8, pin_memory=amp)
        z = get_logits(model, dl, device, amp, tta)
        p = torch.softmax(z / T, 1).numpy()       # temperature from EyePACS validation
        out = df[["image", "patient_id", "eye", "level"]].copy()
        out[PCOLS] = p
        out.to_csv(cache, index=False)
        print(f"  {t}: T={T:.3f}, tta={tta}, per-eye accuracy {(p.argmax(1) == df.level.to_numpy()).mean():.3f}")
        all_p.append(p)
    avg = np.mean(all_p, axis=0)
    return avg / avg.sum(1, keepdims=True)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder holding the Messidor-2 images, pairing file and grades csv")
    ap.add_argument("--tags", nargs="+", default=["b3_seed42", "b3_seed1", "b3_seed2"])
    ap.add_argument("--eyepacs_tag", default="b3_ens", help="EyePACS val probabilities for the learned combiners")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=max(1, cpu_count() - 1))
    ap.add_argument("--n_boot", type=int, default=1000)
    a = ap.parse_args()
    ensure_dirs()
    root = Path(a.root)
    print("step 1: files")
    df, imgs = build_table(root)
    lv = df["level"].value_counts().sort_index()
    print("  eye grades:", ", ".join(f"{k}: {v}" for k, v in lv.items()))
    if a.check:
        return

    (OUTPUTS / "messidor").mkdir(parents=True, exist_ok=True)
    rdir = RESULTS / "messidor"
    rdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUTS / "messidor" / "eyes.csv", index=False)

    import torch
    size = torch.load(CHECKPOINTS / f"{a.tags[0]}.pt", map_location="cpu", weights_only=False)["size"]
    img_dir = DATA / f"messidor{size}"
    img_dir.mkdir(parents=True, exist_ok=True)
    print(f"step 2: preprocess to {img_dir} ({size} px)")
    with Pool(a.workers) as pool:
        pool.map(_prep, [(imgs[i], img_dir / f"{i}.jpg", size) for i in df["image"]], chunksize=16)

    print("step 3: predict")
    P = predict(df, a.tags, img_dir, a.batch)
    eyes = df[["image", "patient_id", "eye", "level"]].copy()
    eyes[PCOLS] = P
    eyes.to_csv(OUTPUTS / "messidor" / "probs_ens.csv", index=False)

    print("step 4: decide")
    from .evaluate import boot_metrics, ci, mcnemar, point_metrics
    from .experiments_v2 import learned_combiner
    from .run_conditions import frame, load_patients, probs
    from .symbolic_cpsat import solve_patient

    pt = load_patients(OUTPUTS / "messidor" / "probs_ens.csv")
    PL, PR = probs(pt, "left"), probs(pt, "right")
    L0, R0 = PL.argmax(1), PR.argmax(1)
    dec = {"CNN alone": frame(pt, L0, R0, (np.maximum(L0, R0) >= 2).astype(int))}
    for name, kw in RULE_SETS.items():
        r = np.array([[d.left_level, d.right_level, d.referable_dr] for d in
                      (solve_patient(pl, pr, **kw) for pl, pr in zip(PL.tolist(), PR.tolist()))])
        dec[name] = frame(pt, r[:, 0], r[:, 1], r[:, 2])
    ev = load_patients(OUTPUTS / f"probs_{a.eyepacs_tag}_val.csv")
    for kind, name in (("lr", "Learned combiner (LR, fit on EyePACS val)"),
                       ("rf", "Learned combiner (RF, fit on EyePACS val)")):
        L, R, ref, _ = learned_combiner(ev, pt, kind, a.workers)
        dec[name] = frame(pt, L, R, ref)

    print("step 5: report")
    n = len(pt)
    rng = np.random.default_rng(42)
    idx = [rng.integers(0, n, n) for _ in range(a.n_boot)]
    base = dec["CNN alone"]
    bb = boot_metrics(base, idx)
    show = ["eye_qwk", "patient_qwk", "ref_f1", "ref_recall", "ref_fnr", "ref_specificity"]
    lines = [f"Messidor-2 external test: {n} patients with two gradable eyes. No retraining; every setting",
             "was chosen on EyePACS validation. Diff = paired bootstrap vs CNN alone, 95% CI; * = CI excludes 0.", "",
             "| Method | Eye kappa | Patient kappa | F1 | Recall | FNR | Specificity | Eye kappa diff | Recall diff | McNemar p |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name, d in dec.items():
        d.to_csv(OUTPUTS / "messidor" / f"decisions_{re.sub(r'[^A-Za-z0-9]+', '_', name).strip('_')}.csv", index=False)
        pm, bm = point_metrics(d), boot_metrics(d, idx)

        def dd(m):
            lo, hi = ci(bm[m] - bb[m])
            return f"{pm[m] - point_metrics(base)[m]:+.3f} [{lo:+.3f}, {hi:+.3f}]" + ("*" if lo > 0 or hi < 0 else "")
        p = mcnemar((d.pred_ref == d.true_ref).to_numpy(), (base.pred_ref == base.true_ref).to_numpy())["mcnemar_p"]
        lines.append(f"| {name} | " + " | ".join(f"{pm[m]:.3f}" for m in show) + f" | {dd('eye_qwk')} | {dd('ref_recall')} | {p:.3g} |")

    gap = np.abs(pt.level_left - pt.level_right).to_numpy()
    worst = np.maximum(pt.level_left, pt.level_right).to_numpy()
    lines += ["", "Gap between the two eyes (Messidor-2 grades):", "",
              "| Worse eye grade | Patients | Gap 0 | Gap 1 | Gap 2 or more |", "|---|---|---|---|---|"]
    for g in range(5):
        k = worst == g
        if k.sum():
            lines.append(f"| {g} | {int(k.sum())} | {np.mean(gap[k] == 0):.1%} | {np.mean(gap[k] == 1):.1%} | {np.mean(gap[k] >= 2):.1%} |")
    lines.append(f"| all | {n} | {np.mean(gap == 0):.1%} | {np.mean(gap == 1):.1%} | {np.mean(gap >= 2):.1%} |")
    txt = "\n".join(lines) + "\n"
    (rdir / "messidor_results.md").write_text(txt)
    print(txt)
    print(f"saved to {rdir}/")


if __name__ == "__main__":
    main()
