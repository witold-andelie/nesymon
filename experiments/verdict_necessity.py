"""The confidence of a verdict as a degree of necessity (docs/theory.md, section 2b, Proposition 0a): test by listing all readings.

Run from the repository root: python -m experiments.verdict_necessity   (stored probabilities and labels, no model)

At a step with a judged proposition the letter with the hard label has possibility 1 and the letter with the other label 1 - c_t;
all other letters have possibility 0. A sequence of letters has the smallest degree of its letters, a set of sequences the
largest degree of its members, and the necessity of a set is 1 minus the possibility of its complement.
Claims, for the set A of the sequences with the hard verdict:
 (A) Nec(A) = min(1, kappa), with kappa from the min-max recursion;
 (B) for tau < 1 the monitor returns the hard verdict if and only if Nec(A) > tau;
 (C) for p_t != 1/2 the two degrees are the optimal transformation of (p_t, 1 - p_t) of Dubois and Prade (doi 10.1002/int.21782,
     eq. 7): every outcome gets the sum of the probabilities that are not larger than its own.
The readings are listed one by one and the recursion is not used for the necessity, so (A) compares two separate computations.
At the gate 1 the necessity does not decide: kappa = 1 and kappa = inf both give Nec(A) = 1, but the monitor abstains only in the
first case. These cases are counted.
All probabilities are turned into fractions, so the comparisons are exact; with floating-point numbers 1 - 0.02 and 0.98 can differ
in the last bit, and a gate between the two would look like a difference.
"""
import math
import random
from collections import Counter
from fractions import Fraction
from itertools import product

from experiments.verdict_confidence import kappa, random_case
from nesymon.core import ABSTAIN, COMPLIANT, VIOLATION, monitor

HALF, STEP = Fraction(1, 2), Fraction(1, 10**6)


def exact(traj):
    return [({a: None if p is None else Fraction(p) for a, p in probs.items()}, truth) for probs, truth in traj]


def step_degrees(dfa, probs):
    """[(letter, possibility)] with a degree above 0 or an overturned letter, from the probabilities of one step."""
    hard = tuple(0 if probs[a] is None else int(probs[a] >= HALF) for a in dfa.props)
    out = [(hard, Fraction(1))]
    for i, a in enumerate(dfa.props):
        if probs[a] is not None and a not in dfa.structured:
            other = tuple(b ^ (i == k) for k, b in enumerate(hard))
            out.append((other, min(probs[a], 1 - probs[a])))
    return out


def necessity(dfa, traj, hard_verdict):
    opposite = Fraction(0)
    for reading in product(*(step_degrees(dfa, probs) for probs, _ in traj)):
        q = dfa.init
        for letter, _ in reading:
            q = dfa.delta[(q, letter)]
        if (COMPLIANT if q in dfa.accepting else VIOLATION) != hard_verdict:
            opposite = max(opposite, min((d for _, d in reading), default=Fraction(1)))
    return 1 - opposite


def check(dfa, traj, st):
    traj = exact(traj)
    v0, k, _ = kappa(dfa, traj)
    nec = necessity(dfa, traj, v0)
    st["trajectories"] += 1
    st["kappa = 1"] += k == 1
    st["kappa infinite"] += k == math.inf
    st["(A) failures"] += nec != min(1, k)
    conf = {max(p, 1 - p) for probs, _ in traj for a, p in probs.items() if p is not None and a not in dfa.structured}
    for tau in sorted({Fraction(0), HALF, *(c for c in conf if c < 1), *(c + (1 - c) * STEP for c in conf if c < 1), *(c - STEP for c in conf)}):
        definite = monitor(len(traj), lambda t, a: traj[t][0][a], dfa, tau)[0] != ABSTAIN
        st["gates"] += 1
        st["(B) failures"] += definite != (nec > tau)
    at_one = monitor(len(traj), lambda t, a: traj[t][0][a], dfa, Fraction(1))[0] != ABSTAIN
    st["gate 1: necessity 1 and abstention"] += nec == 1 and not at_one
    st["gate 1: necessity 1 and verdict"] += nec == 1 and at_one
    for probs, _ in traj:
        for a, p in probs.items():
            if p is not None and a not in dfa.structured and p != HALF:
                two = (max(p, 1 - p), min(p, 1 - p))
                optimal = [sum(x for x in two if x <= y) for y in two]
                mine = [d for _, d in step_degrees(dfa, probs)]
                st["judgements"] += 1
                st["(C) failures"] += optimal != mine


def main(n=20000, longest=12):
    rng, st = random.Random(11), Counter()
    for _ in range(n):
        check(*random_case(rng), st)
    print("random automata:", dict(st))
    from experiments.e0_pilot import build_tasks, pilot_tasks
    from nesymon.labeler import ProbCache
    from nesymon.pipeline import load_labels
    from rules.dfas import RULES
    labels = load_labels("data/labels_eval_annotator2.csv")
    for name, f in (("4B", "mlx-community__Qwen3.5-4B-4bit"), ("2B", "mlx-community__Qwen3.5-2B-4bit"), ("GLM", "glm-5.3")):
        cache, st, left_out = ProbCache(f"data/probs/{f}.jsonl"), Counter(), 0
        for r, (dfa, _) in RULES.items():
            if dfa.structured == set(dfa.props):
                continue
            for task in build_tasks(dfa, cache, labels, r, exclude=pilot_tasks()).values():
                for traj in task:
                    if sum(p is not None and a not in dfa.structured for probs, _ in traj for a, p in probs.items()) > longest:
                        left_out += 1
                        continue
                    check(dfa, traj, st)
        print(f"tau-bench {name}: {dict(st)}, left out (more than {longest} judgements): {left_out}")


if __name__ == "__main__":
    main()
