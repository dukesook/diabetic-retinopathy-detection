"""Correctness checks for the CP-SAT symbolic component.  Run:  pytest -q"""
import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.symbolic_cpsat import int_costs, objective_of, solve_bruteforce, solve_patient  # noqa: E402
from src.symbolic_decision import solve_patient_decision  # original Oct 1 helper  # noqa: E402

N = 1000


def rand_probs(rng):
    # mix of confident and uncertain vectors
    alpha = rng.choice([0.2, 1.0, 5.0])
    return list(rng.dirichlet([alpha] * 5))


@pytest.fixture(scope="module")
def cases():
    rng = np.random.default_rng(0)
    return [(rand_probs(rng), rand_probs(rng)) for _ in range(N)]


def test_lam0_beta0_equals_argmax_max(cases):
    """(a) Without the coupling term, the optimizer reduces to the learned-only rule."""
    for pl, pr in cases:
        d = solve_patient(pl, pr, lam=0, beta=0)
        cl, cr = int_costs(pl), int_costs(pr)
        al, ar = int(np.argmax(pl)), int(np.argmax(pr))
        # compare objective (rounding can create exact ties between grades)
        assert d.objective == cl[al] + cr[ar]
        assert d.patient_level == max(d.left_level, d.right_level)


def test_matches_original_oct1_helper(cases):
    """Same answer as the original symbolic_decision.py (float objective, up to rounding)."""
    for pl, pr in cases:
        for beta in (0.0, 0.5, 1.0):
            ref = solve_patient_decision(pl, pr, referral_bonus=beta)
            d = solve_patient(pl, pr, lam=0, beta=beta)
            cl, cr = int_costs(pl), int_costs(pr)
            ours_float = objective_of(d.left_level, d.right_level, cl, cr, 0, beta) / 10_000
            assert abs(ours_float - ref.objective_cost) < 1e-3


@pytest.mark.parametrize("lam,beta", [(0.5, 0.0), (1.0, 0.5), (2.0, 1.0), (4.0, 0.0)])
def test_cpsat_equals_bruteforce(cases, lam, beta):
    """(b) CP-SAT optimum equals exhaustive search with the identical objective."""
    for pl, pr in cases[:300]:
        d = solve_patient(pl, pr, lam=lam, beta=beta)
        b = solve_bruteforce(pl, pr, lam=lam, beta=beta)
        assert d.objective == b.objective
        assert d.status == "OPTIMAL"


def test_constraints_hold(cases):
    """(c) Hard constraints always satisfied."""
    for pl, pr in cases[:300]:
        d = solve_patient(pl, pr, lam=1.0, beta=0.5)
        assert d.patient_level == max(d.left_level, d.right_level)
        assert d.referable_dr == int(d.patient_level >= 2)
        assert d.mismatch == int(abs(d.left_level - d.right_level) >= 2)


def test_coupling_changes_a_known_case():
    """Hand example: left eye clearly grade 0, right eye torn between 0 and 3.
    Argmax picks right=3 (mismatch); with lam the solver prefers right=0."""
    left = [0.96, 0.01, 0.01, 0.01, 0.01]
    right = [0.40, 0.05, 0.05, 0.45, 0.05]
    assert solve_patient(left, right, lam=0).right_level == 3
    assert solve_patient(left, right, lam=1.0).right_level == 0


# ---- learned pair compatibility (C7) -------------------------------------------------
from src.symbolic_cpsat import pair_matrix_from_labels  # noqa: E402


@pytest.fixture(scope="module")
def W():
    rng = np.random.default_rng(1)
    base = rng.choice(5, 3000, p=[.7, .08, .15, .04, .03])
    left = np.clip(base + rng.choice([-1, 0, 0, 0, 1], 3000), 0, 4)
    right = np.clip(base + rng.choice([-1, 0, 0, 0, 1], 3000), 0, 4)
    return pair_matrix_from_labels(left, right)


@pytest.mark.parametrize("mu,lam,beta", [(1.0, 0, 0), (0.5, 0, 0.5), (1.5, 1.0, 0.0)])
def test_pair_term_cpsat_equals_bruteforce(cases, W, mu, lam, beta):
    for pl, pr in cases[:300]:
        d = solve_patient(pl, pr, lam=lam, beta=beta, W=W, mu=mu)
        b = solve_bruteforce(pl, pr, lam=lam, beta=beta, W=W, mu=mu)
        assert d.objective == b.objective
        assert d.status == "OPTIMAL"


def test_pair_term_is_bayes_rule(cases, W):
    """mu = 1: the solver picks argmax of p(a|L) p(b|R) P(a,b) / (P(a)P(b))."""
    Wn = np.array(W)
    for pl, pr in cases[:300]:
        d = solve_patient(pl, pr, W=W, mu=1.0)
        score = np.log(np.maximum(np.outer(pl, pr), 1e-12)) - Wn
        a, b = np.unravel_index(score.argmax(), score.shape)
        cl, cr = int_costs(pl), int_costs(pr)
        from src.symbolic_cpsat import objective_of, pair_weights
        pw = pair_weights(W, 1.0)
        assert objective_of(d.left_level, d.right_level, cl, cr, 0, 0, pw) <= \
            objective_of(int(a), int(b), cl, cr, 0, 0, pw)


# ---- rule extensions after Progress II: gap, graded penalty, safety rule ---------------
@pytest.mark.parametrize("gap", [1, 2, 3])
@pytest.mark.parametrize("graded", [False, True])
def test_gap_and_graded_cpsat_equals_bruteforce(cases, gap, graded):
    for pl, pr in cases[:200]:
        d = solve_patient(pl, pr, lam=1.0, beta=0.25, gap=gap, graded=graded)
        b = solve_bruteforce(pl, pr, lam=1.0, beta=0.25, gap=gap, graded=graded)
        assert d.objective == b.objective
        assert d.status == "OPTIMAL"


@pytest.mark.parametrize("tau", [0.3, 0.5])
def test_safety_rule_cpsat_equals_bruteforce_and_holds(cases, tau):
    for pl, pr in cases[:300]:
        d = solve_patient(pl, pr, lam=2.0, beta=0.0, safety_tau=tau)
        b = solve_bruteforce(pl, pr, lam=2.0, beta=0.0, safety_tau=tau)
        assert d.objective == b.objective
        if sum(pl[2:]) >= tau:
            assert d.left_level >= 2
        if sum(pr[2:]) >= tau:
            assert d.right_level >= 2


def test_defaults_unchanged(cases):
    """New options at their defaults reproduce the original model exactly."""
    for pl, pr in cases[:200]:
        a = solve_patient(pl, pr, lam=1.0, beta=0.25)
        b = solve_patient(pl, pr, lam=1.0, beta=0.25, gap=2, graded=False, safety_tau=None)
        assert (a.left_level, a.right_level, a.objective) == (b.left_level, b.right_level, b.objective)


def test_safety_rule_fixes_known_case():
    """Worked example: right eye P(grade>=2) = 0.55. The bilateral rule alone pulls it to 0;
    with the safety rule (tau = 0.5) it must keep a referable grade, so the patient is referred."""
    left = [0.96, 0.01, 0.01, 0.01, 0.01]
    right = [0.40, 0.05, 0.05, 0.45, 0.05]
    assert solve_patient(left, right, lam=1.0).right_level == 0
    d = solve_patient(left, right, lam=1.0, safety_tau=0.5)
    assert d.right_level == 3 and d.referable_dr == 1


@pytest.mark.parametrize("conf", [0.6, 0.8])
def test_trust_rule_cpsat_equals_bruteforce_and_holds(cases, conf):
    for pl, pr in cases[:300]:
        d = solve_patient(pl, pr, lam=2.0, beta=0.25, graded=True, safety_tau=0.4, trust_conf=conf)
        b = solve_bruteforce(pl, pr, lam=2.0, beta=0.25, graded=True, safety_tau=0.4, trust_conf=conf)
        assert d.objective == b.objective
        for probs, lvl in ((pl, d.left_level), (pr, d.right_level)):
            top = max(range(5), key=lambda g: probs[g])
            if probs[top] >= conf and not (sum(probs[2:]) >= 0.4 and top < 2):
                assert lvl == top


def test_pair_table_rules_cpsat_equals_bruteforce(cases):
    """Severity-aware and data-driven penalties are passed as pair tables (W, mu)."""
    sev = [[max(0, abs(a - b) - 1) if max(a, b) <= 2 else 0 for b in range(5)] for a in range(5)]
    emp = [[[0.0, 0.4, 2.5, 4.0, 5.0][abs(a - b)] for b in range(5)] for a in range(5)]
    for W in (sev, emp):
        for pl, pr in cases[:200]:
            d = solve_patient(pl, pr, beta=0.25, W=W, mu=1.0, safety_tau=0.5)
            b = solve_bruteforce(pl, pr, beta=0.25, W=W, mu=1.0, safety_tau=0.5)
            assert d.objective == b.objective
