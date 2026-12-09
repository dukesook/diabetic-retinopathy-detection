"""Symbolic component: patient-level decision encoded in OR-Tools CP-SAT.

Variables
    x_L[g], x_R[g]  Boolean one-hot grade per eye, g in 0..4
    left_level, right_level, patient_level  in 0..4
    referable_dr    Boolean
    mismatch        Boolean, true iff |left_level - right_level| >= 2

Hard constraints (Oct 1 slide 6)
    exactly one grade per eye
    patient_level = max(left_level, right_level)
    referable_dr = 1  iff  patient_level >= 2

Objective (minimize, integer weights = round(SCALE * value))
    sum_g  -log p_L[g] * x_L[g]  +  sum_g -log p_R[g] * x_R[g]     (CNN evidence)
    + lam  * mismatch                                             (bilateral consistency, soft)
    - beta * referable_dr                                         (referral cost term, Oct 1)
    + mu   * sum_{a,b} W[a][b] * y[a][b]                          (learned pair compatibility, soft)

y[a][b] is a Boolean that is true iff left = a and right = b (linked by hard channeling
constraints). W[a][b] = -log( P(a,b) / (P(a) P(b)) ) is estimated from TRAINING labels.
With mu = 1 this is the Bayes rule for combining two per-eye posteriors under the
assumption that the two images are independent given the two grades:
    P(a, b | imgL, imgR)  is proportional to  p(a | imgL) p(b | imgR) P(a,b) / (P(a) P(b)).

With lam = 0 the two eyes are independent, so the optimum is per-eye argmax + max
(the learned-only rule) unless beta pushes a borderline patient to "refer".
The lam term is what couples the two eyes.

Rule options added after Progress Presentation II (defaults keep the original model):
    gap         mismatch threshold: penalty when |left - right| >= gap (default 2)
    graded      if True, the penalty grows with the gap: lam * max(0, |left - right| - (gap - 1))
                instead of a flat lam (asymmetry beyond one grade is the exception,
                Dogru et al. 1998; larger gaps are rarer still)
    safety_tau  if set, a HARD safety rule: an eye whose CNN probability of grade >= 2 is at
                least safety_tau may not be given a grade below 2, so the bilateral rule can
                never remove a likely referable finding (screening prioritizes sensitivity,
                Exeter standard >= 80%, Scanlon 2019)
    trust_conf  if set, a HARD trust rule: an eye whose top CNN probability is at least
                trust_conf keeps the CNN grade, so the bilateral rule only acts on uncertain
                eyes (uncertain cases are the ones worth a second look, Leibig et al. 2017).
                The safety rule wins if the two rules disagree.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

from ortools.sat.python import cp_model

SCALE = 10_000
G = range(5)
REF_T = 2
MISMATCH_GAP = 2


@dataclass(frozen=True)
class Decision:
    left_level: int
    right_level: int
    patient_level: int
    referable_dr: int
    mismatch: int
    objective: int          # integer objective that CP-SAT minimized
    status: str
    solve_ms: float


def int_costs(probs) -> list[int]:
    return [int(round(SCALE * -math.log(max(float(p), 1e-12)))) for p in probs]


def int_weight(x: float) -> int:
    return int(round(SCALE * x))


def pair_weights(W, mu: float) -> list[list[int]] | None:
    if W is None or mu == 0:
        return None
    return [[int_weight(mu * float(W[a][b])) for b in G] for a in G]


def pair_matrix_from_labels(left_levels, right_levels, alpha: float = 1.0):
    """W[a][b] = -log(P(a,b) / (P(a)P(b))) from training patients, add-alpha smoothing."""
    import numpy as np

    C = np.full((5, 5), alpha, dtype=float)
    np.add.at(C, (np.asarray(left_levels, int), np.asarray(right_levels, int)), 1)
    J = C / C.sum()
    m = (J.sum(0) + J.sum(1)) / 2          # pooled per-eye marginal
    return (-np.log(J / np.outer(m, m))).tolist()


def mismatch_units(l: int, r: int, gap: int = MISMATCH_GAP, graded: bool = False) -> int:
    """How many times lam is charged for this pair."""
    d = abs(l - r)
    return max(0, d - (gap - 1)) if graded else int(d >= gap)


def safety_floor(probs, safety_tau) -> int:
    """Lowest grade allowed for an eye under the safety rule (0 = no restriction)."""
    if safety_tau is None:
        return 0
    return REF_T if float(sum(probs[REF_T:])) >= safety_tau else 0


def allowed_grades(probs, safety_tau=None, trust_conf=None) -> list[int]:
    """Grades an eye may take under the hard safety and trust rules."""
    lo = safety_floor(probs, safety_tau)
    if trust_conf is not None:
        p = [float(x) for x in probs]
        top = max(range(5), key=lambda g: p[g])
        if p[top] >= trust_conf and top >= lo:
            return [top]
    return list(range(lo, 5))


def objective_of(l: int, r: int, cl: list[int], cr: list[int], lam: float, beta: float,
                 pw: list[list[int]] | None = None, gap: int = MISMATCH_GAP,
                 graded: bool = False) -> int:
    """Same integer objective, evaluated for one (left, right) assignment."""
    pat = max(l, r)
    return (cl[l] + cr[r] + int_weight(lam) * mismatch_units(l, r, gap, graded)
            - int_weight(beta) * int(pat >= REF_T) + (pw[l][r] if pw else 0))


def solve_patient(left_probs, right_probs, lam: float = 0.0, beta: float = 0.0,
                  W=None, mu: float = 0.0, gap: int = MISMATCH_GAP, graded: bool = False,
                  safety_tau: float | None = None, trust_conf: float | None = None) -> Decision:
    if len(left_probs) != 5 or len(right_probs) != 5:
        raise ValueError("need 5 class probabilities per eye")
    cl, cr = int_costs(left_probs), int_costs(right_probs)
    pw = pair_weights(W, mu)

    m = cp_model.CpModel()
    xL = [m.NewBoolVar(f"xL{g}") for g in G]
    xR = [m.NewBoolVar(f"xR{g}") for g in G]
    m.AddExactlyOne(xL)
    m.AddExactlyOne(xR)

    left = m.NewIntVar(0, 4, "left_level")
    right = m.NewIntVar(0, 4, "right_level")
    pat = m.NewIntVar(0, 4, "patient_level")
    m.Add(left == sum(g * xL[g] for g in G))
    m.Add(right == sum(g * xR[g] for g in G))
    m.AddMaxEquality(pat, [left, right])

    ref = m.NewBoolVar("referable_dr")
    m.Add(pat >= REF_T).OnlyEnforceIf(ref)
    m.Add(pat <= REF_T - 1).OnlyEnforceIf(ref.Not())

    diff = m.NewIntVar(-4, 4, "diff")
    absdiff = m.NewIntVar(0, 4, "absdiff")
    m.Add(diff == left - right)
    m.AddAbsEquality(absdiff, diff)
    mis = m.NewBoolVar("mismatch")
    m.Add(absdiff >= gap).OnlyEnforceIf(mis)
    m.Add(absdiff <= gap - 1).OnlyEnforceIf(mis.Not())

    # graded penalty: excess = max(0, absdiff - (gap - 1)), charged lam per unit
    if graded:
        shifted = m.NewIntVar(-4, 4, "shifted")
        m.Add(shifted == absdiff - (gap - 1))
        excess = m.NewIntVar(0, 4, "excess")
        m.AddMaxEquality(excess, [shifted, m.NewConstant(0)])
        lam_term = int_weight(lam) * excess
    else:
        lam_term = int_weight(lam) * mis

    # hard safety rule (a likely-referable eye keeps a referable grade) and
    # hard trust rule (a confident eye keeps the CNN grade)
    for x, pr in ((xL, left_probs), (xR, right_probs)):
        ok = allowed_grades(pr, safety_tau, trust_conf)
        for g in G:
            if g not in ok:
                m.Add(x[g] == 0)

    pair_term = 0
    if pw is not None:
        # y[a][b] <-> (left = a AND right = b), via channeling with the one-hot rows/columns
        y = [[m.NewBoolVar(f"y{a}{b}") for b in G] for a in G]
        for a in G:
            m.Add(sum(y[a][b] for b in G) == xL[a])
        for b in G:
            m.Add(sum(y[a][b] for a in G) == xR[b])
        pair_term = sum(pw[a][b] * y[a][b] for a in G for b in G)

    m.Minimize(sum(cl[g] * xL[g] for g in G) + sum(cr[g] * xR[g] for g in G)
               + lam_term - int_weight(beta) * ref + pair_term)

    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 1          # tiny model; one worker is fastest and deterministic
    solver.parameters.max_time_in_seconds = 10.0
    t0 = time.perf_counter()
    st = solver.Solve(m)
    ms = (time.perf_counter() - t0) * 1000
    name = solver.StatusName(st)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"CP-SAT status {name}")
    return Decision(
        left_level=int(solver.Value(left)), right_level=int(solver.Value(right)),
        patient_level=int(solver.Value(pat)), referable_dr=int(solver.Value(ref)),
        mismatch=int(solver.Value(mis)), objective=int(round(solver.ObjectiveValue())),
        status=name, solve_ms=ms,
    )


def solve_bruteforce(left_probs, right_probs, lam: float = 0.0, beta: float = 0.0,
                     W=None, mu: float = 0.0, gap: int = MISMATCH_GAP, graded: bool = False,
                     safety_tau: float | None = None, trust_conf: float | None = None) -> Decision:
    """Reference: enumerate all 25 (left, right) pairs with the identical integer objective.
    Used only in tests to check that the CP-SAT encoding is correct."""
    cl, cr = int_costs(left_probs), int_costs(right_probs)
    pw = pair_weights(W, mu)
    okl = allowed_grades(left_probs, safety_tau, trust_conf)
    okr = allowed_grades(right_probs, safety_tau, trust_conf)
    best = min(((objective_of(l, r, cl, cr, lam, beta, pw, gap, graded), l, r)
                for l in okl for r in okr))
    obj, l, r = best
    pat = max(l, r)
    return Decision(l, r, pat, int(pat >= REF_T), int(abs(l - r) >= gap), obj,
                    "BRUTEFORCE", 0.0)
