"""Paired intervals for the automaton against the LLM judge under Learn-then-Test.

`e9_ltt_hybrid` stores only means for Monitor_LTT and Judge_LTT. This script adds the paired differences.

Design, fixed before any result of this script was seen (28 December 2026):
- alpha = delta = 0.10, 400 repetitions, seed 0, 40 percent calibration: the settings of E9. The random numbers are drawn
  in the same order as there, so the splits and the resampled test tasks are the same, and the means of the two methods
  have to equal the stored ones (checked with --check).
- Difference = automaton minus judge, for the abstentions and the wrong verdicts, with the central 95 percent of the
  repetitions, as in `significance_judge`.
- All rules with enough calibration tasks for a certificate (22 at these levels), which leaves out R9.
- Main comparison: GLM-5.3 as labeler, the same model as the judge. The two Qwen labelers are reported as well.

Run from the repository root:
  python -m experiments.significance_ltt --probs data/probs/<model>.jsonl --labels data/labels_eval_annotator2.csv \
      --check results/ltt_hybrid/<name>.csv --out results/real_judge_annotator2/significance_ltt_vs_<name>.csv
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
from experiments.e9_ltt_hybrid import M, ci, make_loss, metrics, precompute
from experiments.run_all import linguistic_rules
from nesymon.core import ltt_min_tasks, ltt_threshold
from nesymon.labeler import ProbCache
from nesymon.pipeline import load_labels
from rules.dfas import RULES


def paired(tasks, alpha, delta, reps, seed=0, frac_cal=0.4):
    rng = random.Random(seed)
    rec = {m: {"joint_error": [], "abstain": []} for m in ("monitor", "judge")}
    grids = {"monitor": list(range(M)), "judge": JUDGE_GRID}
    top = {"monitor": M - 1, "judge": 1.0}
    nothing_certified = {"monitor": 0, "judge": 0}
    for _ in range(reps):
        idx = list(range(len(tasks)))
        rng.shuffle(idx)
        n_cal = round(frac_cal * len(tasks))
        cal, test = [tasks[i] for i in idx[:n_cal]], idx[n_cal:]
        boot = [tasks[i] for i in rng.choices(test, k=len(test))]
        for method in rec:
            gate = ltt_threshold(cal, make_loss(method), alpha, delta, grids[method])
            if math.isinf(gate):
                nothing_certified[method] += 1
                gate = top[method]
            m = metrics(boot, method, gate)
            for k in rec[method]:
                rec[method][k].append(m[k])
    row = {}
    for k in ("abstain", "joint_error"):
        diff = [a - b for a, b in zip(rec["monitor"][k], rec["judge"][k])]
        row[f"{k}_diff_monitor_minus_judge"] = ci(diff)
        row[f"share_{k}_monitor_lower"] = round(sum(d < 0 for d in diff) / reps, 3)
        row[f"share_{k}_equal"] = round(sum(d == 0 for d in diff) / reps, 3)
        for method in rec:
            row[f"{method}_{k}"] = round(st.mean(rec[method][k]), 4)
    for method in rec:
        row[f"{method}_share_above_alpha"] = round(sum(e > alpha for e in rec[method]["joint_error"]) / reps, 3)
        row[f"{method}_nothing_certified"] = round(nothing_certified[method] / reps, 3)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", required=True)
    ap.add_argument("--judge", default="data/judge/glm-5.3.jsonl")
    ap.add_argument("--labels", default="data/labels_eval_annotator2.csv")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--reps", type=int, default=400)
    ap.add_argument("--check", default="", help="stored result of e9_ltt_hybrid with the same settings")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    judge = {}
    for r in map(json.loads, open(args.judge)):
        judge[(r["traj_id"], r["rule"])] = 0.5 if r["p_violation"] is None else r["p_violation"]
    cache, labels = ProbCache(args.probs), load_labels(args.labels)
    stored = {}
    if args.check:
        for r in csv.DictReader(open(args.check)):
            stored[(r["rule"], r["method"])] = r
    rows, compared = [], 0
    for rule_id in linguistic_rules():
        dfa, _ = RULES[rule_id]
        mon = build_tasks(dfa, cache, labels, rule_id, exclude=pilot_tasks())
        jud = judge_tasks(rule_id, judge, cache, labels, pilot_tasks())
        if list(mon) != list(jud) or any(len(mon[k]) != len(jud[k]) for k in mon):
            raise SystemExit(f"{rule_id}: monitor and judge task lists are not aligned")
        n_cal = round(0.4 * len(mon))
        if n_cal < ltt_min_tasks(args.alpha, args.delta):
            print(f"{rule_id}: {n_cal} calibration tasks, no certificate possible, left out")
            continue
        res = paired(precompute(mon, jud, dfa), args.alpha, args.delta, args.reps)
        for method, name in (("monitor", "Monitor_LTT"), ("judge", "Judge_LTT")):
            old = stored.get((rule_id, name))
            if old is None:
                continue
            for k in ("joint_error", "abstain"):
                compared += 1
                if float(old[k]) != res[f"{method}_{k}"]:
                    raise SystemExit(f"{rule_id} {name} {k}: stored {old[k]}, here {res[f'{method}_{k}']}")
        rows.append({"rule": rule_id, "alpha": args.alpha, "delta": args.delta, "reps": args.reps, "tasks": len(mon), **res})
        print(rule_id, res, flush=True)
    if args.check:
        print(f"{compared} means equal the stored ones")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
