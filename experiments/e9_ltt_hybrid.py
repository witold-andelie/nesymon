"""E9: a high-probability guarantee (Learn-then-Test) and a hybrid of automaton and LLM judge.

Conformal risk control (CRC) bounds the expected rate of confident wrong verdicts over calibration draws, so a single
calibration exceeds alpha in a sizeable share of draws. Learn-then-Test (LTT) with fixed-sequence testing and
Hoeffding-Bentkus p-values certifies P(true risk <= alpha) >= 1 - delta instead.

Methods, all on the same task splits (40 percent calibration) and the same verdict-level loss:
  Monitor_CRC, Monitor_LTT  the automaton with the per-turn labeler, tau by CRC or by LTT
  Judge_CRC, Judge_LTT      the whole-conversation LLM judge, abstaining when its confidence is at most tau
  Cascade_LTT               the automaton's verdict when it commits; otherwise the judge is asked, and its verdict is
                            used when its confidence exceeds its own gate. The two gates are chosen jointly by LTT
                            over one fixed sequence per automaton gate (five gates, Bonferroni over sequences),
                            minimising calibration abstention. The cascade's loss is not monotone in the automaton
                            gate, so CRC does not apply but LTT does.
  Router_LTT                per rule, either the automaton or the judge: one fixed sequence for each (delta / 2 each),
                            and the certified option with the lower calibration abstention is used.

Each repetition calibrates every method on the same calibration tasks and scores it on the same resampled test tasks,
so the intervals of paired differences cover split and test-sampling variability (as in experiments/significance.py).
"share_above_alpha" is the share of repetitions whose test risk exceeds alpha; test-set noise inflates it, so it is an
upper estimate of how often the true risk exceeds alpha.

Run from the repository root:
  python -m experiments.e9_ltt_hybrid --probs data/probs/<model>.jsonl --judge data/judge/glm-5.3.jsonl \
      --labels data/labels_eval.csv --out results/ltt_hybrid/<name>.csv
"""
import argparse
import csv
import json
import math
import os
import random
import statistics as st

from experiments.e0_pilot import build_tasks, pilot_tasks
from experiments.e1_judge import GRID as JUDGE_GRID
from experiments.e1_judge import judge_tasks
from experiments.e1_main import GRID
from experiments.run_all import linguistic_rules
from nesymon.core import (ABSTAIN, COMPLIANT, VIOLATION, crc_threshold, ltt_fixed_sequence, ltt_min_tasks,
                          ltt_threshold, monitor, task_risk, true_verdict)
from nesymon.labeler import ProbCache
from nesymon.pipeline import load_labels
from rules.dfas import RULES

M = len(GRID)
HYBRID_MON = sorted({round(i * (M - 1) / 4) for i in range(5)})   # automaton gates tried by the cascade
HYBRID_JUD = [0.5 + k / 50 for k in range(26)]                    # judge gates tried by the cascade (1.0 = never)


def precompute(mon_tasks, jud_tasks, dfa):
    """Per trajectory: (automaton verdict at every GRID index, judge P(violation), true verdict)."""
    out = []
    for key in mon_tasks:
        items = []
        for tr, (p, violated) in zip(mon_tasks[key], jud_tasks[key]):
            truth = true_verdict(tr, dfa)
            assert (truth == VIOLATION) == violated
            verdicts = tuple(monitor(len(tr), lambda t, a: tr[t][0][a], dfa, tau)[0] for tau in GRID)
            items.append((verdicts, p, truth))
        out.append(items)
    return out


def judge_verdict(p, gate):
    if max(p, 1 - p) <= gate:
        return ABSTAIN
    return VIOLATION if p > 0.5 else COMPLIANT


def outcome(item, method, param):
    """(verdict, judge called) of one trajectory under a method and its parameter."""
    verdicts, p, _ = item
    if method == "monitor":
        return verdicts[min(param, M - 1)], False
    if method == "judge":
        return judge_verdict(p, param), True
    if method == "router":
        return outcome(item, *param)
    gm, gj = param
    v = verdicts[gm]
    return (v, False) if v != ABSTAIN else (judge_verdict(p, gj), True)


def make_loss(method):
    def loss(item, param):
        v, _ = outcome(item, method, param)
        return float(v != ABSTAIN and v != item[2])
    return loss


def metrics(tasks, method, param):
    keys = ("joint_error", "abstain", "judge_calls")
    per = {k: [] for k in keys}
    for task in tasks:
        res = [outcome(it, method, param) for it in task]
        per["joint_error"].append(st.mean(float(v != ABSTAIN and v != it[2]) for (v, _), it in zip(res, task)))
        per["abstain"].append(st.mean(float(v == ABSTAIN) for v, _ in res))
        per["judge_calls"].append(st.mean(float(c) for _, c in res))
    return {k: st.mean(v) for k, v in per.items()}


def cascade_ltt(cal, alpha, delta):
    """Certified (gm, gj) with the lowest calibration abstention, then fewest judge calls; None if nothing certified."""
    loss = make_loss("cascade")
    seqs = [[(gm, gj) for gj in sorted(HYBRID_JUD, reverse=True)] for gm in HYBRID_MON]
    # for a fixed automaton gate, abstention falls as the judge gate falls, so only the last certified one can win
    certified = [c[-1] for c in (ltt_fixed_sequence(cal, loss, alpha, delta / len(seqs), seq) for seq in seqs) if c]
    if not certified:
        return None
    score = lambda lam: (lambda m: (m["abstain"], m["judge_calls"]))(metrics(cal, "cascade", lam))
    return min(certified, key=score)


def router_ltt(cal, alpha, delta):
    """The automaton or the judge, whichever certified option abstains less on the calibration tasks."""
    mon = ltt_fixed_sequence(cal, make_loss("monitor"), alpha, delta / 2, list(range(M - 1, -1, -1)))
    jud = ltt_fixed_sequence(cal, make_loss("judge"), alpha, delta / 2, sorted(JUDGE_GRID, reverse=True))
    options = ([("monitor", mon[-1])] if mon else []) + ([("judge", jud[-1])] if jud else [])
    if not options:
        return "monitor", M - 1
    return min(options, key=lambda o: metrics(cal, *o)["abstain"])


def calibrate_all(cal, alpha, delta):
    mon_loss, jud_loss = make_loss("monitor"), make_loss("judge")
    idx = list(range(M))
    to_idx = lambda g: M - 1 if math.isinf(g) else g
    out = {"Monitor_CRC": ("monitor", to_idx(crc_threshold(cal, mon_loss, alpha, idx))),
           "Monitor_LTT": ("monitor", to_idx(ltt_threshold(cal, mon_loss, alpha, delta, idx))),
           "Judge_CRC": ("judge", min(crc_threshold(cal, jud_loss, alpha, JUDGE_GRID), 1.0)),
           "Judge_LTT": ("judge", min(ltt_threshold(cal, jud_loss, alpha, delta, JUDGE_GRID), 1.0))}
    lam = cascade_ltt(cal, alpha, delta)
    out["Cascade_LTT"] = ("cascade", lam if lam is not None else (M - 1, 1.0))
    out["Router_LTT"] = ("router", router_ltt(cal, alpha, delta))
    return out


def ci(xs):
    xs = sorted(xs)
    return round(st.mean(xs), 4), round(xs[int(0.025 * len(xs))], 4), round(xs[int(0.975 * len(xs)) - 1], 4)


def run_rule(tasks, alpha, delta, reps, seed=0, frac_cal=0.4):
    rng = random.Random(seed)
    rec = {}
    for _ in range(reps):
        idx = list(range(len(tasks)))
        rng.shuffle(idx)
        n_cal = round(frac_cal * len(tasks))
        cal, test = [tasks[i] for i in idx[:n_cal]], idx[n_cal:]
        boot = [tasks[i] for i in rng.choices(test, k=len(test))]
        for name, (method, param) in calibrate_all(cal, alpha, delta).items():
            m = metrics(boot, method, param)
            r = rec.setdefault(name, {"joint_error": [], "abstain": [], "judge_calls": []})
            for k in ("joint_error", "abstain", "judge_calls"):
                r[k].append(m[k])
            if method == "router":
                r.setdefault("routed_to_judge", []).append(float(param[0] == "judge"))
    rows = []
    for name, r in rec.items():
        row = {"method": name,
               "routed_to_judge": round(st.mean(r["routed_to_judge"]), 3) if "routed_to_judge" in r else "", "joint_error": round(st.mean(r["joint_error"]), 4),
               "abstain": round(st.mean(r["abstain"]), 4), "judge_calls": round(st.mean(r["judge_calls"]), 4),
               "share_above_alpha": round(sum(e > alpha for e in r["joint_error"]) / reps, 3)}
        for ref in ("Monitor_LTT", "Judge_LTT"):
            if name in ("Cascade_LTT", "Router_LTT"):
                row[f"abstain_diff_vs_{ref}"] = ci([a - b for a, b in zip(r["abstain"], rec[ref]["abstain"])])
                row[f"joint_error_diff_vs_{ref}"] = ci([a - b for a, b in zip(r["joint_error"],
                                                                               rec[ref]["joint_error"])])
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", required=True)
    ap.add_argument("--judge", default="data/judge/glm-5.3.jsonl")
    ap.add_argument("--labels", default="data/labels_eval.csv")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--reps", type=int, default=400)
    ap.add_argument("--rules", default="", help="comma-separated rule prefixes (default: all linguistic rules)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    judge = {}
    for r in map(json.loads, open(args.judge)):
        judge[(r["traj_id"], r["rule"])] = 0.5 if r["p_violation"] is None else r["p_violation"]
    cache, labels = ProbCache(args.probs), load_labels(args.labels)
    wanted = [p for p in args.rules.split(",") if p]
    rows = []
    for rule_id in linguistic_rules():
        if wanted and not any(rule_id.startswith(p + "_") for p in wanted):
            continue
        dfa, _ = RULES[rule_id]
        mon = build_tasks(dfa, cache, labels, rule_id, exclude=pilot_tasks())
        jud = judge_tasks(rule_id, judge, cache, labels, pilot_tasks())
        if list(mon) != list(jud) or any(len(mon[k]) != len(jud[k]) for k in mon):
            raise SystemExit(f"{rule_id}: monitor and judge task lists are not aligned")
        tasks = precompute(mon, jud, dfa)
        n_cal = round(0.4 * len(tasks))
        for row in run_rule(tasks, args.alpha, args.delta, args.reps):
            row = {"rule": rule_id, "alpha": args.alpha, "delta": args.delta, "reps": args.reps, "tasks": len(tasks),
                   "n_cal": n_cal, "ltt_min_tasks": ltt_min_tasks(args.alpha, args.delta), **row}
            rows.append(row)
            print(rule_id[:3], {k: v for k, v in row.items() if k not in ("rule", "alpha", "delta", "reps")},
                  flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
