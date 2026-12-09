"""Error analysis of the safety rule (no new runs: reads saved decisions).

Solves every test patient twice with the FULL settings chosen on validation
(default: b3_ens, F1 choice: lambda=1 graded, beta=0, tau=0.5): once with the safety rule
and once with ONLY the safety rule switched off, so nothing else changes:
    rescued      safety rule turned a missed referable patient into a referral
    false alarm  safety rule turned a correct "do not refer" into a referral
For every changed patient it records which eye the rule raised, that eye's true grade,
and the CNN probability of grade >= 2 for that eye.

Example:
    python -m src.error_analysis --tag b3_ens --lam 1 --beta 0 --tau 0.5 --copy_images 10
Writes results/v3_<tag>/safety_error_analysis.md and .csv
(and, with --copy_images, the processed photos of the first N false alarms for a visual check).
"""
from __future__ import annotations

import argparse
import shutil

import numpy as np
import pandas as pd

from .common import DATA, OUTPUTS, RESULTS
from .run_conditions import load_patients, probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="b3_ens")
    ap.add_argument("--crit", default="f1", help="only used in the output file name")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--flat", action="store_true", help="flat instead of graded penalty")
    ap.add_argument("--copy_images", type=int, default=0)
    ap.add_argument("--img_dir", default=str(DATA / "processed512"))
    a = ap.parse_args()
    from .symbolic_cpsat import solve_patient

    rdir = RESULTS / f"v3_{a.tag}"
    rdir.mkdir(parents=True, exist_ok=True)
    m = load_patients(OUTPUTS / f"probs_{a.tag}_test.csv")
    PL, PR = probs(m, "left"), probs(m, "right")
    kw = dict(lam=a.lam, beta=a.beta, graded=not a.flat)
    for suf, tau in (("", a.tau), ("_off", None)):
        ds = [solve_patient(pl, pr, safety_tau=tau, **kw) for pl, pr in zip(PL.tolist(), PR.tolist())]
        m[f"pred_left{suf}"] = [d.left_level for d in ds]
        m[f"pred_right{suf}"] = [d.right_level for d in ds]
        m[f"pred_ref{suf}"] = [d.referable_dr for d in ds]

    rows = []
    for i, r in m.iterrows():
        if r.pred_ref == r.pred_ref_off:
            continue
        kind = "rescued" if r.true_ref == 1 else "false alarm"
        for eye, P in (("left", PL[i]), ("right", PR[i])):
            if r[f"pred_{eye}"] != r[f"pred_{eye}_off"]:
                rows.append({"patient_id": r.patient_id, "kind": kind, "raised_eye": eye,
                             "true_grade": int(r[f"level_{eye}"]),
                             "other_eye_true": int(r[f"level_{'right' if eye == 'left' else 'left'}"]),
                             "grade_without_safety": int(r[f"pred_{eye}_off"]),
                             "grade_with_safety": int(r[f"pred_{eye}"]),
                             "cnn_top_grade": int(P.argmax()), "cnn_top_prob": float(P.max()),
                             "cnn_P_grade_2plus": float(P[2:].sum()),
                             "cnn_probs": " ".join(f"{x:.2f}" for x in P)})
    d = pd.DataFrame(rows).sort_values(["kind", "cnn_P_grade_2plus"], ascending=[True, False])
    d.to_csv(rdir / f"safety_error_analysis_{a.crit}.csv", index=False)

    L = [f"Safety rule error analysis, run {a.tag}: lambda={a.lam:g} {'flat' if a.flat else 'graded'}, "
         f"beta={a.beta:g}, tau={a.tau:g}; only the safety rule is switched off.",
         f"Patients whose referral changed because of the safety rule: {d.patient_id.nunique()}", ""]
    for kind in ("rescued", "false alarm"):
        k = d[d.kind == kind]
        if k.empty:
            continue
        tg = k.true_grade.value_counts().sort_index()
        L += [f"## {kind}: {k.patient_id.nunique()} patients ({len(k)} raised eyes)", "",
              "True grade of the raised eye: " + ", ".join(f"grade {g}: {n}" for g, n in tg.items()),
              f"CNN P(grade >= 2) of the raised eye: median {k.cnn_P_grade_2plus.median():.2f}, "
              f"range {k.cnn_P_grade_2plus.min():.2f} to {k.cnn_P_grade_2plus.max():.2f}",
              f"CNN top grade was already >= 2 for {int((k.cnn_top_grade >= 2).sum())} of {len(k)} raised eyes", ""]
    fa = d[d.kind == "false alarm"]
    if len(fa):
        n1 = int((fa.true_grade == 1).sum())
        L += [f"Of the false alarms, {n1} of {len(fa)} raised eyes are true grade 1 (one grade below the "
              f"referral line) and {len(fa) - n1} are true grade 0.", ""]
    L += ["## First 10 false alarms (highest CNN P(grade >= 2) first)", "",
          "| Patient | Raised eye | True grade (other eye) | Without safety -> with | CNN probs p0..p4 | P(>=2) |",
          "|---|---|---|---|---|---|"]
    for r in fa.head(10).itertuples():
        L.append(f"| {r.patient_id} | {r.raised_eye} | {r.true_grade} ({r.other_eye_true}) | "
                 f"{r.grade_without_safety} -> {r.grade_with_safety} | {r.cnn_probs} | {r.cnn_P_grade_2plus:.2f} |")
    txt = "\n".join(L) + "\n"
    (rdir / f"safety_error_analysis_{a.crit}.md").write_text(txt)
    print(txt)

    if a.copy_images:
        out = rdir / "safety_false_alarm_images"
        out.mkdir(exist_ok=True)
        for r in fa.head(a.copy_images).itertuples():
            src = f"{a.img_dir}/{r.patient_id}_{r.raised_eye}.jpg"
            try:
                shutil.copy(src, out / f"{r.patient_id}_{r.raised_eye}_true{r.true_grade}.jpg")
            except FileNotFoundError:
                print(f"  image not found: {src}")
        print(f"copied photos to {out}/ (for your own visual check only; do not put Kaggle images in slides)")


if __name__ == "__main__":
    main()
