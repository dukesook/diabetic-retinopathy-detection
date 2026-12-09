"""Rule experiments (after the Dec 1 feedback: improve and extend the rules, justify them).

No retraining: everything uses the saved CNN probabilities. All settings are chosen on
VALIDATION; the test set is used once per rule set, for the final numbers.

Part 1. Evidence for the rules from TRAINING labels only (rule_evidence.md)
    How often the two eyes of one patient differ by 0..4 grades, overall and by how severe
    the worse eye is. This is the data behind the bilateral rule (asymmetry beyond one grade
    is the exception, Dogru et al. 1998) and behind the severity-aware variant.

Part 2. Leave-one-rule-out ablation of the full rule set (rules_<crit>.md)
    FULL     graded bilateral penalty + referral bonus + safety rule   (A5 in v2)
    FULL - bilateral     lambda = 0
    FULL - graded        flat penalty instead of graded
    FULL - safety        no safety rule
    FULL - bonus         beta = 0
    Each row is re-tuned on validation without that rule.

Part 3. New rules (rules_<crit>.md)
    R1 severity-aware bilateral   no penalty when either eye is grade 3 or 4 (asymmetry is
                                  more common in advanced disease)
    R2 data-driven bilateral      penalty for a gap d = -log P(d) + log P(0), from TRAINING
                                  labels; lambda scales it (the rule strength comes from data,
                                  not from a hand-picked step)
    R3 trust rule                 an eye whose top CNN probability is >= c keeps the CNN grade,
                                  so the rules only change uncertain eyes (Leibig et al. 2017)
    Each new rule is tested on top of the safety rule, since v2 showed it is needed.

Part 4. What each rule does inside the FULL model (rule_effects.md)
    Switch one rule off with all other settings fixed, and count the test patients whose
    decision changes, and whether the referral became right or wrong.

Example:
    python -m src.experiments_v3 --tag b3_ens --workers 32
Writes results/v3_<tag>/ and outputs/v3_<tag>/
"""
from __future__ import annotations

import argparse
import json
from functools import partial
from itertools import product
from multiprocessing import Pool, cpu_count

import numpy as np
import pandas as pd

from .common import DATA, OUTPUTS, RESULTS, ensure_dirs
from .evaluate import boot_metrics, ci, mcnemar, point_metrics
from .experiments_v2 import choose, split_metrics
from .run_conditions import frame, load_patients, probs
from .symbolic_cpsat import solve_patient

LAMS = [0.25, 0.5, 1.0, 2.0, 4.0]
BETAS = [0.0, 0.25, 0.5, 1.0]
TAUS = [0.3, 0.4, 0.5]
CONFS = [0.6, 0.7, 0.8, 0.9]

POOL: Pool | None = None
TABLES: dict = {}


# ------------------------------------------------------------------ configurations
# cfg = (lam, beta, graded, tau, table, trust); table names a pair table scaled by lam
def cfg_of(lam=0.0, beta=0.0, graded=False, tau=None, table=None, trust=None):
    return (float(lam), float(beta), bool(graded), tau, table, trust)


def describe(cfg) -> str:
    lam, beta, graded, tau, table, trust = cfg
    s = [f"lambda={lam:g}" + (" graded" if graded and not table else "") + (f" [{table}]" if table else ""),
         f"beta={beta:g}"]
    if tau is not None:
        s.append(f"tau={tau:g}")
    if trust is not None:
        s.append(f"trust>={trust:g}")
    return ", ".join(s)


def _init(tables):
    global TABLES
    TABLES = tables


def _solve(pair, cfg):
    lam, beta, graded, tau, table, trust = cfg
    if table:
        d = solve_patient(pair[0], pair[1], lam=0.0, beta=beta, W=TABLES[table], mu=lam,
                          safety_tau=tau, trust_conf=trust)
    else:
        d = solve_patient(pair[0], pair[1], lam=lam, beta=beta, graded=graded,
                          safety_tau=tau, trust_conf=trust)
    return d.left_level, d.right_level, d.referable_dr


def run_cfg(PL, PR, cfg) -> np.ndarray:
    pairs = list(zip(PL.tolist(), PR.tolist()))
    return np.array(POOL.map(partial(_solve, cfg=cfg), pairs, chunksize=64))


# ------------------------------------------------------------------ rule evidence (train only)
def train_pairs():
    s = pd.read_csv(DATA / "splits.csv", dtype={"patient_id": str})
    t = s[s.split == "train"].pivot(index="patient_id", columns="eye", values="level").dropna()
    return t["left"].astype(int).to_numpy(), t["right"].astype(int).to_numpy()


def rule_evidence(L, R) -> tuple[str, list[float]]:
    d, worst = np.abs(L - R), np.maximum(L, R)
    n = len(d)
    pd_ = [(np.sum(d == k) + 1) / (n + 5) for k in range(5)]          # add-one smoothing
    lines = [f"Training patients: {n} (labels only, no images, no test data).", "",
             "| Gap between the two eyes | Patients | Share |", "|---|---|---|"]
    for k in range(5):
        lines.append(f"| {k} | {int(np.sum(d == k))} | {np.mean(d == k):.1%} |")
    lines += ["", f"Eyes differ by 2 or more grades in {np.mean(d >= 2):.1%} of training patients.", "",
              "| Worse eye grade | Patients | Gap 0 | Gap 1 | Gap 2 or more |", "|---|---|---|---|---|"]
    for g in range(5):
        k = worst == g
        if k.sum():
            lines.append(f"| {g} | {int(k.sum())} | {np.mean(d[k] == 0):.1%} | {np.mean(d[k] == 1):.1%} | "
                         f"{np.mean(d[k] >= 2):.1%} |")
    cost = [-np.log(p) + np.log(pd_[0]) for p in pd_]
    lines += ["", "Data-driven penalty for a gap d, -log P(d) + log P(0) (used by rule R2, scaled by lambda):",
              "", "| Gap | Penalty |", "|---|---|"] + [f"| {k} | {cost[k]:.2f} |" for k in range(5)]
    return "\n".join(lines) + "\n", cost


# ------------------------------------------------------------------ main
def main():
    global POOL
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--workers", type=int, default=max(1, cpu_count() - 1))
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=None, help="limit patients (smoke test)")
    a = ap.parse_args()
    ensure_dirs()
    tag = a.tag
    rdir, odir = RESULTS / f"v3_{tag}", OUTPUTS / f"v3_{tag}"
    rdir.mkdir(parents=True, exist_ok=True)
    odir.mkdir(parents=True, exist_ok=True)

    # ---- Part 1: evidence + pair tables from training labels ----------------------------
    trL, trR = train_pairs()
    ev, gap_cost = rule_evidence(trL, trR)
    (rdir / "rule_evidence.md").write_text(ev)
    print(ev)
    tables = {
        "severity-aware": [[max(0, abs(x - y) - 1) if max(x, y) <= 2 else 0 for y in range(5)] for x in range(5)],
        "severity-aware+flat": [[int(abs(x - y) >= 2) if max(x, y) <= 2 else 0 for y in range(5)] for x in range(5)],
        "data-driven": [[gap_cost[abs(x - y)] for y in range(5)] for x in range(5)],
    }
    POOL = Pool(a.workers, initializer=_init, initargs=(tables,))

    val = load_patients(OUTPUTS / f"probs_{tag}_val.csv")
    test = load_patients(OUTPUTS / f"probs_{tag}_test.csv")
    if a.limit:
        val, test = val.head(a.limit).reset_index(drop=True), test.head(a.limit).reset_index(drop=True)
    PLv, PRv, PLt, PRt = probs(val, "left"), probs(val, "right"), probs(test, "left"), probs(test, "right")
    print(f"{tag}: val {len(val)} patients, test {len(test)} patients")

    LB, LBT = list(product(LAMS, BETAS)), list(product(LAMS, BETAS, TAUS))
    families = {
        "FULL": [cfg_of(l, b, True, t) for l, b, t in LBT],
        "FULL - bilateral": [cfg_of(0, b, False, t) for b, t in product(BETAS, TAUS)],
        "FULL - graded": [cfg_of(l, b, False, t) for l, b, t in LBT],
        "FULL - safety": [cfg_of(l, b, True) for l, b in LB],
        "FULL - bonus": [cfg_of(l, 0, True, t) for l, t in product(LAMS, TAUS)],
        "R1 severity-aware (graded) + safety": [cfg_of(l, b, tau=t, table="severity-aware") for l, b, t in LBT],
        "R1 severity-aware (flat) + safety": [cfg_of(l, b, tau=t, table="severity-aware+flat") for l, b, t in LBT],
        "R2 data-driven penalty + safety": [cfg_of(l, b, tau=t, table="data-driven") for l, b, t in LBT],
        "R3 FULL + trust rule": [cfg_of(l, b, True, t, trust=c) for (l, b, t), c in product(LBT, CONFS)],
    }
    all_cfgs = list(dict.fromkeys(c for f in families.values() for c in f))
    vrow, val_rows = {}, []
    for i, cfg in enumerate(all_cfgs, 1):
        r = run_cfg(PLv, PRv, cfg)
        row = {"cfg": cfg, "setting": describe(cfg), **split_metrics(val, r[:, 0], r[:, 1], r[:, 2])}
        vrow[cfg] = row
        val_rows.append(row)
        if i % 50 == 0:
            print(f"  validation configs {i}/{len(all_cfgs)}", flush=True)
    pd.DataFrame([{k: v for k, v in r.items() if k != "cfg"} for r in val_rows]).to_csv(
        rdir / "val_grid_all.csv", index=False)

    test_cache = {}

    def test_run(cfg):
        if cfg not in test_cache:
            test_cache[cfg] = run_cfg(PLt, PRt, cfg)
        return test_cache[cfg]

    Lt, Rt = PLt.argmax(1), PRt.argmax(1)
    cnn = frame(test, Lt, Rt, (np.maximum(Lt, Rt) >= 2).astype(int))
    rng = np.random.default_rng(42)
    n = len(test)
    idx_sets = [rng.integers(0, n, n) for _ in range(a.n_boot)]
    b_cnn = boot_metrics(cnn, idx_sets)
    show = ["eye_qwk", "patient_qwk", "ref_f1", "ref_recall", "ref_fnr", "ref_specificity"]
    summary = {"tag": tag, "test_patients": n, "chosen": {}}

    def diff(df, bdf, base, bb, m):
        v = point_metrics(df)[m] - point_metrics(base)[m]
        lo, hi = ci(bdf[m] - bb[m])
        star = "*" if (lo > 0 or hi < 0) else ""
        return f"{v:+.3f} [{lo:+.3f}, {hi:+.3f}]{star}"

    full_cfg = {}
    for crit in ("f1", "exeter"):
        dec = {"CNN alone": (cnn, "-")}
        for fam, cfgs in families.items():
            best = choose([vrow[c] for c in cfgs], crit)
            r = test_run(best["cfg"])
            dec[fam] = (frame(test, r[:, 0], r[:, 1], r[:, 2]), best["setting"])
            summary["chosen"][f"{crit}|{fam}"] = best["setting"]
            if fam == "FULL":
                full_cfg[crit] = best["cfg"]
        full_df = dec["FULL"][0]
        b_full = boot_metrics(full_df, idx_sets)
        crit_txt = ("settings chosen by referral F1 on validation" if crit == "f1" else
                    "settings chosen on validation: recall >= 0.80 (Exeter standard), then best eye kappa")
        lines = [f"Run {tag}, test set {n} patients; {crit_txt}.",
                 f"Differences are paired bootstrap ({a.n_boot} samples), 95% CI; * = CI excludes 0.", "",
                 "| Rule set | Setting | Eye kappa | Patient kappa | F1 | Recall | FNR | Specificity | "
                 "Eye kappa vs CNN | Recall vs CNN | Eye kappa vs FULL | Recall vs FULL | McNemar p vs CNN |",
                 "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        rows = []
        for fam, (df, setting) in dec.items():
            slug = fam.split()[0] + ("_" + fam.split()[2] if fam.startswith("FULL -") else "")
            df.to_csv(odir / f"decisions_{slug}_{crit}.csv", index=False)
            pm, bd = point_metrics(df), boot_metrics(df, idx_sets)
            p = mcnemar((df.pred_ref == df.true_ref).to_numpy(), (cnn.pred_ref == cnn.true_ref).to_numpy())["mcnemar_p"]
            vs_full = (["-", "-"] if fam == "FULL" else
                       [diff(df, bd, full_df, b_full, m) for m in ("eye_qwk", "ref_recall")])
            lines.append(f"| {fam} | {setting} | " + " | ".join(f"{pm[m]:.3f}" for m in show) + " | " +
                         " | ".join([diff(df, bd, cnn, b_cnn, m) for m in ("eye_qwk", "ref_recall")] + vs_full) +
                         f" | {p:.3g} |")
            rows.append({"rule_set": fam, "setting": setting, **{m: pm[m] for m in show}, "mcnemar_p_vs_cnn": p})
        pd.DataFrame(rows).to_csv(rdir / f"rules_{crit}.csv", index=False)
        (rdir / f"rules_{crit}.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines) + "\n")

    # ---- Part 4: what each rule does inside FULL (F1 choice), all else fixed ---------------
    lam, beta, graded, tau, _, _ = full_cfg["f1"]
    ref_full = test_run(full_cfg["f1"])
    offs = {"bilateral penalty": cfg_of(0, beta, False, tau),
            "graded (vs flat)": cfg_of(lam, beta, False, tau),
            "safety rule": cfg_of(lam, beta, True, None),
            "referral bonus": cfg_of(lam, 0, True, tau)}
    truth = test.true_ref.to_numpy()
    eL, eR = test.level_left.to_numpy(), test.level_right.to_numpy()
    lines = [f"FULL model chosen by F1 on validation: {describe(full_cfg['f1'])}. Test set {n} patients.",
             "Each row switches ONE rule off and keeps every other setting. 'Changed' counts patients whose",
             "grades or referral differ between FULL and FULL without the rule.", "",
             "| Rule | Patients changed | Referral changed | Referral fixed by the rule | Referral broken by the rule | "
             "Eye grades closer to truth | Eye grades further from truth |", "|---|---|---|---|---|---|---|"]
    for name, cfg in offs.items():
        off = test_run(cfg)
        changed = (off[:, 0] != ref_full[:, 0]) | (off[:, 1] != ref_full[:, 1]) | (off[:, 2] != ref_full[:, 2])
        rc = off[:, 2] != ref_full[:, 2]
        fixed = int(np.sum(rc & (ref_full[:, 2] == truth)))
        broke = int(np.sum(rc & (off[:, 2] == truth)))
        err_on = np.abs(ref_full[:, 0] - eL) + np.abs(ref_full[:, 1] - eR)
        err_off = np.abs(off[:, 0] - eL) + np.abs(off[:, 1] - eR)
        lines.append(f"| {name} | {int(changed.sum())} | {int(rc.sum())} | {fixed} | {broke} | "
                     f"{int(np.sum(err_on < err_off))} | {int(np.sum(err_on > err_off))} |")
    (rdir / "rule_effects.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\n")

    (rdir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    POOL.close()
    print(f"saved to {rdir}/")


if __name__ == "__main__":
    main()
