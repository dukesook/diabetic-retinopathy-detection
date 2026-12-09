"""Extra experiments asked for after Progress Presentation II.

1. More baselines
     B1 threshold      CNN + referral threshold tuned on validation (was C2 in the code)
     B2 learned (LR)   logistic regression on BOTH eyes' probabilities, fit on validation
     B3 learned (RF)   random forest on both eyes' probabilities (the Kaggle winner combined
                       the two eyes with a random forest; Graham 2015)
2. Ablation of the rules (each row adds or changes one rule; all tuned on validation)
     A0 CNN alone                       (C1)
     A1 hard rules only, lambda = 0     (C4)
     A2 + bilateral rule, flat penalty  (C5, the presented system)
     A3 + bilateral rule, graded penalty
     A4 + bilateral (flat) + safety rule
     A5 + bilateral (graded) + safety rule
     A6 + learned pair table            (C7)
   plus a gap ablation (penalty when eyes differ by >= 1, 2 or 3 grades)
   plus a calibration ablation when uncalibrated probabilities exist (single runs only)
3. Two ways to choose settings on validation
     f1       maximize referral F1 (as before)
     exeter   recall >= 0.80 (Exeter screening standard), then maximize eye kappa
4. Test-set sensitivity grid (ORACLE): every lambda x beta value of the flat rule scored on
   the test set, with the validation choice marked. This shows how sensitive the result is to
   the parameters. The best test cell is an upper bound only: it uses test labels to choose.

Example:
    python -m src.experiments_v2 --tag b3_ens --workers 32
    python -m src.experiments_v2 --tag b3_seed42 --workers 32     # also runs the calibration ablation
Writes results/v2_<tag>/ and outputs/v2_<tag>/
"""
from __future__ import annotations

import argparse
import json
from functools import partial
from itertools import product
from multiprocessing import Pool, cpu_count

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .common import DATA, OUTPUTS, REFERRAL_THRESHOLD, RESULTS, ensure_dirs  # noqa: E402
from .evaluate import boot_metrics, ci, mcnemar, point_metrics  # noqa: E402
from .metrics import qwk, referral_metrics  # noqa: E402
from .run_conditions import frame, load_patients, probs, ref_score  # noqa: E402
from .symbolic_cpsat import pair_matrix_from_labels, solve_patient  # noqa: E402

LAMS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
BETAS = [0.0, 0.25, 0.5, 1.0]
TAUS = [0.3, 0.4, 0.5]
MUS = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
EXETER_RECALL = 0.80

POOL: Pool | None = None
W_GLOBAL = None


# ------------------------------------------------------------------ solver helpers
def _solve(pair, cfg):
    lam, beta, mu, gap, graded, tau = cfg
    d = solve_patient(pair[0], pair[1], lam=lam, beta=beta, W=W_GLOBAL if mu else None,
                      mu=mu, gap=gap, graded=graded, safety_tau=tau)
    return d.left_level, d.right_level, d.referable_dr


def _init(W):
    global W_GLOBAL
    W_GLOBAL = W


def run_cfg(PL, PR, cfg) -> np.ndarray:
    pairs = list(zip(PL.tolist(), PR.tolist()))
    return np.array(POOL.map(partial(_solve, cfg=cfg), pairs, chunksize=64))


def cfg_of(lam=0.0, beta=0.0, mu=0.0, gap=2, graded=False, tau=None):
    return (float(lam), float(beta), float(mu), int(gap), bool(graded), tau)


def describe(cfg) -> str:
    lam, beta, mu, gap, graded, tau = cfg
    parts = []
    if mu:
        parts.append(f"mu={mu:g}")
    elif lam:
        parts.append(f"lambda={lam:g}" + (" graded" if graded else "") + (f" gap>={gap}" if gap != 2 else ""))
    else:
        parts.append("lambda=0")
    parts.append(f"beta={beta:g}")
    if tau is not None:
        parts.append(f"tau={tau:g}")
    return ", ".join(parts)


# ------------------------------------------------------------------ metrics on a split
def split_metrics(pt, L, R, ref) -> dict:
    eye_t = np.concatenate([pt.level_left, pt.level_right])
    m = referral_metrics(pt.true_ref, ref)
    return {"eye_qwk": qwk(eye_t, np.concatenate([L, R])),
            "patient_qwk": qwk(pt.true_patient, np.maximum(L, R)),
            "f1": m["f1"], "recall": m["recall"], "specificity": m["specificity"]}


def choose(rows: list[dict], criterion: str) -> dict:
    """rows: dicts with 'cfg' and val metrics. Ties go to the simplest setting (listed first)."""
    if criterion == "f1":
        return max(rows, key=lambda r: r["f1"])
    ok = [r for r in rows if r["recall"] >= EXETER_RECALL]
    if ok:  # best eye kappa; ties (e.g. a threshold never changes grades) -> best specificity
        return max(ok, key=lambda r: (round(r["eye_qwk"], 6), r["specificity"]))
    return max(rows, key=lambda r: r["recall"])


# ------------------------------------------------------------------ learned combiners
def eye_features(pt):
    """Each eye -> [log p(self) x5, log p(other) x5]; returns X (2n x 10), y (2n), patient index."""
    PL, PR = np.log(probs(pt, "left") + 1e-6), np.log(probs(pt, "right") + 1e-6)
    X = np.vstack([np.hstack([PL, PR]), np.hstack([PR, PL])])
    y = np.concatenate([pt.level_left, pt.level_right]).astype(int)
    g = np.concatenate([np.arange(len(pt)), np.arange(len(pt))])
    return X, y, g


def learned_combiner(val, test, kind: str, workers: int, seed: int = 42):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    Xv, yv, gv = eye_features(val)
    Xt, _, _ = eye_features(test)
    if kind == "lr":
        best_c, best_k = None, -1
        for c in [0.01, 0.1, 1.0, 10.0]:
            pred = np.zeros_like(yv)
            for tr, te in GroupKFold(5).split(Xv, yv, gv):
                pred[te] = LogisticRegression(C=c, max_iter=3000).fit(Xv[tr], yv[tr]).predict(Xv[te])
            k = qwk(yv, pred)
            if k > best_k:
                best_c, best_k = c, k
        model = LogisticRegression(C=best_c, max_iter=3000).fit(Xv, yv)
        info = f"C={best_c:g} (5-fold CV on validation, by patient)"
    else:
        model = RandomForestClassifier(n_estimators=300, min_samples_leaf=10, random_state=seed,
                                       n_jobs=workers).fit(Xv, yv)
        info = "300 trees, min leaf 10"
    p = model.predict(Xt)
    n = len(test)
    L, R = p[:n], p[n:]
    return L, R, (np.maximum(L, R) >= REFERRAL_THRESHOLD).astype(int), info


# ------------------------------------------------------------------ main
def main():
    global POOL
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="probability run, e.g. b3_ens or b3_seed42")
    ap.add_argument("--workers", type=int, default=max(1, cpu_count() - 1))
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=None, help="limit patients (smoke test)")
    a = ap.parse_args()
    ensure_dirs()
    tag = a.tag
    rdir, odir = RESULTS / f"v2_{tag}", OUTPUTS / f"v2_{tag}"
    rdir.mkdir(parents=True, exist_ok=True)
    odir.mkdir(parents=True, exist_ok=True)

    val = load_patients(OUTPUTS / f"probs_{tag}_val.csv")
    test = load_patients(OUTPUTS / f"probs_{tag}_test.csv")
    if a.limit:
        val, test = val.head(a.limit).reset_index(drop=True), test.head(a.limit).reset_index(drop=True)
    splits = pd.read_csv(DATA / "splits.csv", dtype={"patient_id": str})
    trp = splits[splits.split == "train"].pivot(index="patient_id", columns="eye", values="level").dropna()
    W = pair_matrix_from_labels(trp["left"].astype(int), trp["right"].astype(int))
    POOL = Pool(a.workers, initializer=_init, initargs=(W,))
    print(f"{tag}: val {len(val)} patients, test {len(test)} patients")

    PLv, PRv, PLt, PRt = probs(val, "left"), probs(val, "right"), probs(test, "left"), probs(test, "right")

    # ---- every solver configuration, scored on VALIDATION ------------------------------
    families = {
        "A1": [cfg_of(0, b) for b in BETAS],
        "A2": [cfg_of(l, b) for l, b in product(LAMS, BETAS)],
        "A3": [cfg_of(l, b, graded=True) for l, b in product(LAMS, BETAS)],
        "A4": [cfg_of(l, b, tau=t) for l, b, t in product(LAMS, BETAS, TAUS)],
        "A5": [cfg_of(l, b, graded=True, tau=t) for l, b, t in product(LAMS, BETAS, TAUS)],
        "A6": [cfg_of(0, b, mu=m) for m, b in product(MUS, BETAS)],
        "gap1": [cfg_of(l, b, gap=1) for l, b in product(LAMS, BETAS)],
        "gap3": [cfg_of(l, b, gap=3) for l, b in product(LAMS, BETAS)],
    }
    val_cache, val_rows = {}, []
    all_cfgs = list(dict.fromkeys(c for fam in families.values() for c in fam))
    for i, cfg in enumerate(all_cfgs, 1):
        r = run_cfg(PLv, PRv, cfg)
        val_cache[cfg] = r
        m = split_metrics(val, r[:, 0], r[:, 1], r[:, 2])
        val_rows.append({"cfg": cfg, "setting": describe(cfg), **m})
        if i % 25 == 0:
            print(f"  validation configs {i}/{len(all_cfgs)}", flush=True)
    pd.DataFrame([{k: v for k, v in r.items() if k != "cfg"} for r in val_rows]).to_csv(
        rdir / "val_grid_all.csv", index=False)
    vrow = {r["cfg"]: r for r in val_rows}

    # ---- threshold baseline, chosen on validation -------------------------------------
    sv, st = ref_score(val), ref_score(test)
    Lv, Rv = PLv.argmax(1), PRv.argmax(1)
    t_rows = [{"t": t, **split_metrics(val, Lv, Rv, (sv > t).astype(int))} for t in np.round(np.arange(0.02, 0.96, 0.01), 2)]

    # ---- test decisions -----------------------------------------------------------------
    Lt, Rt = PLt.argmax(1), PRt.argmax(1)
    test_cache = {}

    def test_run(cfg):
        if cfg not in test_cache:
            test_cache[cfg] = run_cfg(PLt, PRt, cfg)
        return test_cache[cfg]

    dec = {"A0 CNN alone (C1)": frame(test, Lt, Rt, (np.maximum(Lt, Rt) >= 2).astype(int), st)}
    chosen = {}
    names = {"A1": "A1 hard rules only (C4)", "A2": "A2 + bilateral, flat (C5)",
             "A3": "A3 + bilateral, graded", "A4": "A4 + bilateral flat + safety",
             "A5": "A5 + bilateral graded + safety", "A6": "A6 + learned pair table (C7)"}
    tables = {}
    for crit in ("f1", "exeter"):
        d = dict(dec)
        tb = choose(t_rows, crit)
        d["B1 threshold (C2 in code)"] = frame(test, Lt, Rt, (st > tb["t"]).astype(int), st)
        chosen[(crit, "B1")] = f"t={tb['t']:g}"
        for fam, label in names.items():
            best = choose([vrow[c] for c in families[fam]], crit)
            r = test_run(best["cfg"])
            d[label] = frame(test, r[:, 0], r[:, 1], r[:, 2])
            chosen[(crit, fam)] = best["setting"]
        tables[crit] = d

    # learned combiners (no criterion: they predict grades directly)
    comb = {}
    for kind, label in (("lr", "B2 learned combiner, logistic regression"),
                        ("rf", "B3 learned combiner, random forest (Graham 2015)")):
        L, R, ref, info = learned_combiner(val, test, kind, a.workers)
        comb[label] = frame(test, L, R, ref)
        chosen[("any", label)] = info
    for crit in tables:
        tables[crit].update(comb)

    # calibration ablation: same A2 rule on uncalibrated probabilities (single runs only)
    raw_v, raw_t = OUTPUTS / f"probs_raw_{tag}_val.csv", OUTPUTS / f"probs_raw_{tag}_test.csv"
    if raw_v.exists() and raw_t.exists():
        rv, rt = load_patients(raw_v), load_patients(raw_t)
        if a.limit:
            rv, rt = rv.head(a.limit).reset_index(drop=True), rt.head(a.limit).reset_index(drop=True)
        rrows = []
        for cfg in families["A2"]:
            r = run_cfg(probs(rv, "left"), probs(rv, "right"), cfg)
            rrows.append({"cfg": cfg, "setting": describe(cfg), **split_metrics(rv, r[:, 0], r[:, 1], r[:, 2])})
        for crit in tables:
            best = choose(rrows, crit)
            r = run_cfg(probs(rt, "left"), probs(rt, "right"), best["cfg"])
            tables[crit]["A2 on UNCALIBRATED probabilities"] = frame(rt, r[:, 0], r[:, 1], r[:, 2])
            chosen[(crit, "raw")] = best["setting"]

    # ---- score everything on test, with paired comparisons to C1 --------------------------
    rng = np.random.default_rng(42)
    n = len(test)
    idx_sets = [rng.integers(0, n, n) for _ in range(a.n_boot)]
    show = ["eye_qwk", "patient_qwk", "ref_f1", "ref_recall", "ref_fnr", "ref_specificity"]
    summary = {"tag": tag, "test_patients": n, "chosen": {f"{k[0]}|{k[1]}": v for k, v in chosen.items()}}
    for crit, d in tables.items():
        base = d["A0 CNN alone (C1)"].reset_index(drop=True)
        bb = boot_metrics(base, idx_sets)
        rows = []
        for label, df in d.items():
            df = df.reset_index(drop=True)
            slug = label.split()[0] + ("_uncalibrated" if "UNCALIBRATED" in label else "")
            df.to_csv(odir / f"decisions_{slug}_{crit}.csv", index=False)
            pm = point_metrics(df)
            bm = boot_metrics(df, idx_sets)
            key = label.split()[0]
            setting = chosen.get((crit, key)) or chosen.get(("any", label)) or ("-" if key == "A0" else "")
            if key == "A2" and "UNCALIBRATED" in label:
                setting = chosen.get((crit, "raw"), "")
            row = {"condition": label, "setting (chosen on validation)": setting}
            for m in show:
                row[m] = pm[m]
            for m in ("eye_qwk", "ref_f1", "ref_recall"):
                lo, hi = ci(bm[m] - bb[m])
                row[f"{m}_diff_vs_C1"] = pm[m] - point_metrics(base)[m]
                row[f"{m}_diff_lo"], row[f"{m}_diff_hi"] = lo, hi
            c1_ok = (base.pred_ref == base.true_ref).to_numpy()
            row["mcnemar_p_vs_C1"] = mcnemar((df.pred_ref == df.true_ref).to_numpy(), c1_ok)["mcnemar_p"]
            rows.append(row)
        tab = pd.DataFrame(rows)
        tab.to_csv(rdir / f"ablation_{crit}.csv", index=False)
        crit_txt = ("settings chosen by referral F1 on validation" if crit == "f1" else
                    f"settings chosen on validation: recall >= {EXETER_RECALL:.2f} (Exeter standard), then best eye kappa")
        lines = [f"Run {tag}, test set {n} patients; {crit_txt}.",
                 "Diff = paired bootstrap difference vs A0 (CNN alone), 95% CI; * = CI excludes 0.", "",
                 "| Condition | Setting | Eye kappa | Patient kappa | F1 | Recall | FNR | Specificity | Eye kappa diff | F1 diff | Recall diff |",
                 "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            def dd(m):
                lo, hi = r[f"{m}_diff_lo"], r[f"{m}_diff_hi"]
                star = "*" if (lo > 0 or hi < 0) else ""
                return f"{r[f'{m}_diff_vs_C1']:+.3f} [{lo:+.3f}, {hi:+.3f}]{star}"
            lines.append(f"| {r['condition']} | {r['setting (chosen on validation)']} | " +
                         " | ".join(f"{r[m]:.3f}" for m in show) +
                         f" | {dd('eye_qwk')} | {dd('ref_f1')} | {dd('ref_recall')} |")
        (rdir / f"ablation_{crit}.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines) + "\n")

    # ---- gap ablation (flat bilateral rule, gap 1 / 2 / 3), F1 criterion ---------------------
    glines = ["| Penalty when eyes differ by | Setting (F1 on validation) | Test eye kappa | Test F1 | Test FNR |", "|---|---|---|---|---|"]
    for gname, fam in (("1 or more grades", "gap1"), ("2 or more grades (main)", "A2"), ("3 or more grades", "gap3")):
        best = choose([vrow[c] for c in families[fam]], "f1")
        r = test_run(best["cfg"])
        m = split_metrics(test, r[:, 0], r[:, 1], r[:, 2])
        glines.append(f"| {gname} | {best['setting']} | {m['eye_qwk']:.3f} | {m['f1']:.3f} | {1 - m['recall']:.3f} |")
    (rdir / "gap_ablation.md").write_text("\n".join(glines) + "\n")
    print("\n".join(glines) + "\n")

    # ---- ORACLE test-set grid for the flat rule (lambda x beta) ---------------------------
    grid = []
    for cfg in families["A2"]:
        r = test_run(cfg)
        m = split_metrics(test, r[:, 0], r[:, 1], r[:, 2])
        grid.append({"lambda": cfg[0], "beta": cfg[1], "test_eye_qwk": m["eye_qwk"], "test_f1": m["f1"],
                     "test_fnr": 1 - m["recall"], "test_specificity": m["specificity"]})
    g = pd.DataFrame(grid)
    g.to_csv(rdir / "test_grid_ORACLE.csv", index=False)
    vchoice = {c: choose([vrow[x] for x in families["A2"]], c)["cfg"] for c in ("f1", "exeter")}
    oracle = {m: g.loc[g[m].idxmax() if m != "test_fnr" else g[m].idxmin()].to_dict()
              for m in ("test_eye_qwk", "test_f1", "test_fnr")}
    summary["oracle_note"] = "best cells use TEST labels to choose: upper bound only, not a fair result"
    summary["oracle_best"] = oracle
    summary["val_choice_A2"] = {c: describe(v) for c, v in vchoice.items()}
    plot_grid(g, vchoice, rdir, tag)

    (rdir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    POOL.close()
    print(f"saved to {rdir}/")


def plot_grid(g: pd.DataFrame, vchoice: dict, rdir, tag: str):
    """Heatmaps of the ORACLE test grid; single-hue sequential scale, every cell labeled."""
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("teal", ["#EEF6F5", "#0F766E"])
    lams, betas = sorted(g["lambda"].unique()), sorted(g["beta"].unique())
    specs = (("test_eye_qwk", "Eye kappa (higher is better)", False),
             ("test_fnr", "Missed referable patients, FNR (lower is better)", True))
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, (col, title, low_good) in zip(axs, specs):
        M = g.pivot(index="beta", columns="lambda", values=col).loc[betas, lams].to_numpy()
        im = ax.imshow(-M if low_good else M, cmap=cmap, aspect="auto", origin="lower")
        for i in range(len(betas)):
            for j in range(len(lams)):
                v = M[i, j]
                dark = (im.norm(-v if low_good else v) > 0.6)
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=9,
                        color="white" if dark else "#152230")
        for crit, mk in (("f1", "s"), ("exeter", "D")):
            lam, beta = vchoice[crit][0], vchoice[crit][1]
            ax.scatter(lams.index(lam), betas.index(beta), s=520, facecolors="none",
                       edgecolors="#D9772B", linewidths=2, marker=mk)
        ax.set_xticks(range(len(lams)), [f"{x:g}" for x in lams])
        ax.set_yticks(range(len(betas)), [f"{x:g}" for x in betas])
        ax.set_xlabel("lambda (bilateral penalty)")
        ax.set_ylabel("beta (referral bonus)")
        ax.set_title(title, fontsize=11)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(f"Test-set sensitivity of the bilateral rule ({tag}). Orange outline = chosen on validation "
                 "(square: F1, diamond: Exeter). ORACLE view: not used to choose.", fontsize=10)
    fig.tight_layout()
    fig.savefig(rdir / "test_grid_ORACLE.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
