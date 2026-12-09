"""Evaluate the combined referral score (teammate's rule) against the max-eye score.

    max score       r = max(P_L(grade>=2), P_R(grade>=2))
    combined score  r = 1 - (1 - P_L(grade>=2)) * (1 - P_R(grade>=2))

The threshold is chosen on VALIDATION (F1, and the Exeter rule: recall >= 0.80, then best
specificity), then applied once to the test set. Eye grades are the CNN argmax in both cases.

Example:
    python -m src.eval_combined_score --tag b3_ens
"""
from __future__ import annotations

import argparse

import numpy as np

from .common import OUTPUTS, RESULTS
from .metrics import referral_metrics
from .run_conditions import load_patients, probs


def scores(pt):
    a, b = probs(pt, "left")[:, 2:].sum(1), probs(pt, "right")[:, 2:].sum(1)
    return {"max of the two eyes": np.maximum(a, b), "combined (1 - (1-a)(1-b))": 1 - (1 - a) * (1 - b)}


def pick(y, s, crit):
    rows = []
    for t in np.round(np.arange(0.02, 0.99, 0.01), 2):
        m = referral_metrics(y, (s > t).astype(int))
        rows.append((t, m))
    if crit == "f1":
        return max(rows, key=lambda r: r[1]["f1"])[0]
    ok = [r for r in rows if r[1]["recall"] >= 0.80]
    return max(ok, key=lambda r: r[1]["specificity"])[0] if ok else max(rows, key=lambda r: r[1]["recall"])[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="b3_ens")
    a = ap.parse_args()
    val = load_patients(OUTPUTS / f"probs_{a.tag}_val.csv")
    test = load_patients(OUTPUTS / f"probs_{a.tag}_test.csv")
    sv, st = scores(val), scores(test)
    L = [f"Run {a.tag}: referral threshold chosen on validation, scored once on test ({len(test)} patients).", "",
         "| Score | Criterion | Threshold | Recall | FNR | Specificity | F1 |", "|---|---|---|---|---|---|---|"]
    for name in sv:
        for crit in ("f1", "exeter"):
            t = pick(val.true_ref.to_numpy(), sv[name], crit)
            m = referral_metrics(test.true_ref.to_numpy(), (st[name] > t).astype(int))
            L.append(f"| {name} | {crit} | {t:.2f} | {m['recall']:.3f} | {1 - m['recall']:.3f} | "
                     f"{m['specificity']:.3f} | {m['f1']:.3f} |")
    txt = "\n".join(L) + "\n"
    (RESULTS / f"combined_score_{a.tag}.md").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
