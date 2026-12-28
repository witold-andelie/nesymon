"""Test of the statements on the confidence of a verdict (docs/theory.md, section 2b), and the recursion itself.

Run from the repository root: python -m experiments.verdict_confidence   (stored probabilities and labels, no model)

r_0(q0) = 0, r_0(q) = inf otherwise; r_t(q') = min over delta(q, s) = q' of max(r_{t-1}(q), w_t(s)), where w_t(s) = 0 for the
letter with the hard label, c_t (confidence) for the letter with the flipped judged proposition, inf for every other letter.
Claims:
 (A) S_t(tau) = {q : r_t(q) <= tau} for every tau in [0, 1] and every t;
 (B) v(tau) = v(0) for tau < kappa, abstain for tau >= kappa, kappa = max(min_{F} r_T, min_{not F} r_T); one of the two minima is 0;
 (C) if v(0) is wrong: kappa <= kappa_sr <= kappa_cov <= 1, where kappa_cov (kappa_sr) = largest confidence of a wrong judgement
     (of a wrong judgement that is relevant at the true state);
 (D) loss_ver(tau) = [v(0) wrong][tau < kappa], loss_cov(tau) = [tau < kappa_cov], loss_sr(tau) = [tau < kappa_sr];
 (E) the CRC threshold over [0, 1] is 0 or one of the kappa of the pairs with a wrong hard verdict; it is not above the grid threshold.
Reference: nesymon.core (set propagation with early stopping), an independent implementation of the same definitions.
Negative controls: sum instead of max; min(p, 1 - p) instead of the confidence; strict comparison in the cut.
"""
import math, random
from collections import Counter
from nesymon.core import ABSTAIN, COMPLIANT, DFA, VIOLATION, confidence_grid, crc_threshold, loss_cover, loss_verdict, monitor, prop_set, true_verdict
INF = math.inf

def weights(dfa, probs, mode="ok"):
    """{letter: level at which the letter becomes possible}, for one step."""
    hard, conf, judged = [], 0.0, None
    for i, a in enumerate(dfa.props):
        p = probs[a]
        if p is None: hard.append(0)
        else:
            hard.append(int(p >= .5))
            if a not in dfa.structured: judged, conf = i, (min(p, 1 - p) if mode == "minp" else max(p, 1 - p))
    out = {tuple(hard): 0.0}
    if judged is not None:
        f = tuple(b ^ (i == judged) for i, b in enumerate(hard)); out[f] = conf
    return {s: w for s, w in out.items() if s in dfa.alphabet}

def levels(dfa, traj, mode="ok"):
    r, hist = {dfa.init: 0.0}, []
    for probs, _ in traj:
        w, n = weights(dfa, probs, mode), {}
        for q, rq in r.items():
            for s, ws in w.items():
                q2 = dfa.delta[(q, s)]; v = rq + ws if mode == "sum" else max(rq, ws)
                n[q2] = min(n.get(q2, INF), v)
        r = n; hist.append(r)
    return r, hist

def kappa(dfa, traj, mode="ok"):
    r, hist = levels(dfa, traj, mode)
    acc = min((v for q, v in r.items() if q in dfa.accepting), default=INF); rej = min((v for q, v in r.items() if q not in dfa.accepting), default=INF)
    assert min(acc, rej) == 0
    return (COMPLIANT if acc == 0 else VIOLATION), max(acc, rej), hist

def sets_ref(dfa, traj, tau):
    from itertools import product
    S, out = {dfa.init}, []
    for probs, _ in traj:
        L = [b for b in product(*(prop_set(dfa, a, probs[a], tau) for a in dfa.props)) if b in dfa.alphabet]
        S = {dfa.delta[(q, b)] for q in S for b in L}; out.append(S)
    return out

def cover_levels(dfa, traj):
    q, cov, sr = dfa.init, -INF, -INF
    for probs, truth in traj:
        rel = dfa.relevant(q)
        for a in dfa.props:
            p = probs[a]
            if p is None or a in dfa.structured: continue
            if int(p >= .5) != truth[a]:
                c = max(p, 1 - p); cov = max(cov, c)
                if a in rel: sr = max(sr, c)
        q = dfa.step(q, tuple(truth[a] for a in dfa.props))
    return sr, cov

def check(dfa, traj, stats, mode="ok", strict=False):
    v0, k, hist = kappa(dfa, traj, mode); truth = true_verdict(traj, dfa); sr, cov = cover_levels(dfa, traj)
    conf = sorted({max(p, 1 - p) for probs, _ in traj for a, p in probs.items() if p is not None and a not in dfa.structured})
    taus = sorted({0.0, .3, .5, 1.0, *conf, *[c - 1e-9 for c in conf], *[min(1, c + 1e-9) for c in conf]})
    bad = 0
    for tau in taus:
        ref = monitor(len(traj), lambda t, a: traj[t][0][a], dfa, tau)[0]
        mine = v0 if (tau <= k if strict else tau < k) else ABSTAIN
        bad += ref != mine
        bad += any({q for q, v in h.items() if v <= tau} != S for h, S in zip(hist, sets_ref(dfa, traj, tau)))
        bad += loss_verdict(traj, dfa, tau) != float(v0 != truth and tau < k)
        bad += loss_cover(traj, dfa, tau) != float(tau < cov); bad += loss_cover(traj, dfa, tau, True) != float(tau < sr)
    if v0 != truth: bad += not (k <= sr <= cov <= 1); stats["hard verdict wrong"] += 1; stats["kappa < kappa_sr"] += k < sr; stats["kappa_sr < kappa_cov"] += sr < cov
    stats["kappa infinite"] += k == INF; stats["pairs"] += 1; stats["gates"] += len(taus); stats["empty trace"] += not traj; stats["probability 0.5"] += any(c == .5 for c in conf); stats["confidence 1"] += any(c == 1 for c in conf)
    return bad

def random_case(rng):
    """Random automaton over 1 structured and 1-2 judged propositions with separate sites, so that Assumption S holds."""
    nj = rng.choice((1, 2)); props = ["s"] + [f"j{i}" for i in range(nj)]
    letters = [(0,) * (nj + 1), (1,) + (0,) * nj] + [tuple(int(i == j + 1) for i in range(nj + 1)) for j in range(nj)]
    Q = [f"q{i}" for i in range(rng.randint(1, 5))]
    delta = {(q, s): rng.choice(Q) for q in Q for s in letters}
    F = frozenset(q for q in Q if rng.random() < .5); dfa = DFA(tuple(props), delta, Q[0], F, frozenset({"s"}), frozenset(letters))
    traj = []
    for _ in range(rng.randint(0, 8)):
        site = rng.randint(-1, nj - 1); s = int(rng.random() < .3) if site < 0 else 0
        probs = {"s": float(s), **{f"j{i}": None for i in range(nj)}}; truth = {"s": s, **{f"j{i}": 0 for i in range(nj)}}
        if site >= 0:
            truth[f"j{site}"] = int(rng.random() < .5); probs[f"j{site}"] = rng.choice((0.0, 1.0, .5, .5, rng.random(), rng.random(), rng.random(), round(rng.random(), 1)))
        traj.append((probs, truth))
    return dfa, traj

def crc_exact(kap, alpha):
    """Smallest threshold in [0, 1] for tasks given as lists of (wrong, kappa)."""
    n = len(kap); cand = sorted({0.0, *[k for t in kap for w, k in t if w]})
    risk = lambda tau: sum(sum(w and tau < k for w, k in t) / len(t) for t in kap) / n
    return next(c for c in cand if n / (n + 1) * risk(c) + 1 / (n + 1) <= alpha)

def main():
    rng, st = random.Random(7), Counter(); bad = 0; N = 20000
    for _ in range(N): bad += check(*random_case(rng), st)
    print("random automata: failures", bad, dict(st))
    for name, kw in (("sum instead of max", {"mode": "sum"}), ("min(p,1-p) as level", {"mode": "minp"}), ("cut with strict inequality", {"strict": True})):
        rng2, s2 = random.Random(7), Counter(); print("  control,", name, ": cases that fail", sum(check(*random_case(rng2), s2, **kw) > 0 for _ in range(3000)), "of 3000")
    from experiments.e0_pilot import build_tasks, pilot_tasks
    from nesymon.labeler import ProbCache
    from nesymon.pipeline import load_labels
    from rules.dfas import RULES
    grid = confidence_grid()
    for m, f in (("4B", "mlx-community__Qwen3.5-4B-4bit"), ("2B", "mlx-community__Qwen3.5-2B-4bit"), ("GLM", "glm-5.3")):
        c, L, st, bad, below, ncal = ProbCache(f"data/probs/{f}.jsonl"), load_labels("data/labels_eval_annotator2.csv"), Counter(), 0, 0, 0
        for r, (d, _) in RULES.items():
            if d.structured == set(d.props): continue
            T = list(build_tasks(d, c, L, r, exclude=pilot_tasks()).values()); kap = []
            for t in T:
                row = []
                for tr in t:
                    bad += check(d, tr, st); v0, k, _ = kappa(d, tr); row.append((v0 != true_verdict(tr, d), k))
                kap.append(row)
            rng = random.Random(1)
            for _ in range(20):
                idx = rng.sample(range(len(T)), round(.4 * len(T)))
                for al in (.05, .1, .2):
                    if al < 1 / (len(idx) + 1): continue
                    e = crc_exact([kap[i] for i in idx], al); g = crc_threshold([T[i] for i in idx], lambda tr, tau: loss_verdict(tr, d, tau), al, grid)
                    bad += e > g; ncal += 1; below += e < g
        print("tau-bench", m, ": failures", bad, dict(st), "| exact threshold <= grid threshold in all", ncal, "calibrations, smaller in", below)

def temper(p, T):
    """Temperature scaling of a probability; keeps the hard label."""
    c = max(p, 1 - p)
    if c in (.5, 1): return p
    c2 = 1 / (1 + ((1 - c) / c) ** (1 / T)); return c2 if p >= .5 else 1 - c2

def invariance(alphas=(.05, .1, .2), temps=(.3, .7, 2, 5), splits=50):
    """The same strictly increasing transformation of all confidences changes no verdict of the calibrated monitor.
    Confidences are rounded to 13 decimals, because 1 - 0.02 and 0.98 are equal but can differ in the last bit.
    Control: a temperature that depends on the step."""
    from experiments.e0_pilot import build_tasks, pilot_tasks
    from nesymon.labeler import ProbCache
    from nesymon.pipeline import load_labels
    from rules.dfas import RULES
    L, same, tot, ctrl = load_labels("data/labels_eval_annotator2.csv"), 0, 0, 0
    def pairs(tasks, d, f):
        out = []
        for t in tasks:
            row = []
            for tr in t:
                tr2 = [({a: (p if p is None or a in d.structured else f(p, i)) for a, p in pr.items()}, y) for i, (pr, y) in enumerate(tr)]
                v0, k, _ = kappa(d, tr2); row.append((v0 != true_verdict(tr, d), k if k == INF else round(k, 13), v0))
            out.append(row)
        return out
    for f in ("mlx-community__Qwen3.5-4B-4bit", "mlx-community__Qwen3.5-2B-4bit", "glm-5.3"):
        c = ProbCache(f"data/probs/{f}.jsonl")
        for r, (d, _) in RULES.items():
            if d.structured == set(d.props): continue
            T = list(build_tasks(d, c, L, r, exclude=pilot_tasks()).values()); base = pairs(T, d, lambda p, i: p)
            alts = [pairs(T, d, lambda p, i, q=q: temper(p, q)) for q in temps]; bad = pairs(T, d, lambda p, i: temper(p, .3 if i % 4 < 2 else 5))
            rng = random.Random(3)
            for _ in range(splits):
                idx = rng.sample(range(len(T)), round(.4 * len(T)))
                for al in alphas:
                    if al < 1 / (len(idx) + 1): continue
                    def verdicts(P):
                        g = crc_exact([[(w, k) for w, k, _ in P[i]] for i in idx], al)
                        return [[v if g < k else ABSTAIN for _, k, v in t] for t in P]
                    b = verdicts(base); tot += len(alts); same += sum(verdicts(A) == b for A in alts); ctrl += verdicts(bad) != b
    print("temperature scaling: identical verdicts in", same, "of", tot, "calibrations | control changes verdicts in", ctrl, "of", tot // len(temps))

if __name__ == "__main__":
    main()
    invariance()
