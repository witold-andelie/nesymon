"""E10: control of the miss rate among true violations (Proposition 1 of docs/theory.md).

The joint bound is also met by a monitor that always answers "compliant" when violations are rarer than alpha.
Proposition 1 excludes that monitor: it bounds the share of true violations that are declared compliant.

Design, fixed before any result of this script was seen (28 December 2026):
- 200 random task splits, 40 percent calibration, seed 0, as in E2.
- The threshold is calibrated on the calibration tasks that contain a true violation, at the miss level
  alpha_miss in 0.05, 0.10, 0.15, 0.20, 0.30.
- Scope: R1, R2 and R4 alone, and all rules pooled with one threshold. R9 (4 tasks with a violation) and R3 (none
  with the human labels) are too sparse to be calibrated alone; they only enter the pool.
- If a split has too few such tasks for alpha_miss (alpha_miss < 1 / (n + 1)), the threshold is 1: the monitor then
  abstains wherever a judgement matters, and the bound still holds. `certifiable` is the share of splits without
  this fallback.
- Compared with: hard labels, the joint bound alone at 0.05 and 0.10, and both bounds together (the larger of the
  two thresholds, which keeps both guarantees because each loss is non-increasing in the threshold).
- Rates are averaged within a task, then over tasks, then over splits.

Run from the repository root:
  python -m experiments.miss_control --probs data/probs/<model>.jsonl --labels data/labels_eval_annotator2.csv \
      --out results/real_4B_annotator2/e10_miss_control.csv
"""
import argparse
import csv
import os
import random
import statistics as st

from experiments.e0_pilot import build_tasks, pilot_tasks
from nesymon.core import ABSTAIN, COMPLIANT, VIOLATION, confidence_grid, crc_threshold, monitor, true_verdict
from nesymon.evaluate import alpha_floor, class_conditional_threshold
from nesymon.labeler import ProbCache
from nesymon.pipeline import load_labels
from rules.dfas import RULES

GRID = confidence_grid()
MISS_LEVELS = (0.05, 0.10, 0.15, 0.20, 0.30)
JOINT_LEVELS = (0.05, 0.10)
SINGLE = ("R1", "R2", "R4")
FRAC_CAL = 0.4


def verdict_table(by_task, rule_id, dfa):
    """{task: [(rule, truth, {tau: verdict}), ...]} for one rule."""
    return {key: [(rule_id, true_verdict(tr, dfa),
                   {tau: monitor(len(tr), lambda t, a: tr[t][0][a], dfa, tau)[0] for tau in GRID}) for tr in trajs]
            for key, trajs in by_task.items()}


def wrong(pair, tau):
    return float(pair[2][tau] not in (ABSTAIN, pair[1]))


def of_class(units, cls):
    """Pairs with true verdict `cls`; tasks without any are dropped."""
    kept = ([p for p in pairs if p[1] == cls] for pairs in units)
    return [pairs for pairs in kept if pairs]


def threshold(units, alpha):
    """(tau, certifiable). Threshold 1 when there are too few units for this level."""
    if not units or alpha < alpha_floor(len(units)):
        return 1.0, False
    return crc_threshold(units, wrong, alpha, GRID), True


def share(units, test):
    """Mean over tasks of the within-task share of pairs that pass `test`; None without tasks."""
    return st.mean(sum(map(test, pairs)) / len(pairs) for pairs in units) if units else None


def measure(units, tau):
    bad, good = of_class(units, VIOLATION), of_class(units, COMPLIANT)
    return {
        "miss_rate": share(bad, lambda p: p[2][tau] == COMPLIANT),
        "violations_flagged": share(bad, lambda p: p[2][tau] == VIOLATION),
        "violations_abstained": share(bad, lambda p: p[2][tau] == ABSTAIN),
        "false_alarm_rate": share(good, lambda p: p[2][tau] == VIOLATION),
        "joint_error": share(units, lambda p: wrong(p, tau)),
        "abstain": share(units, lambda p: p[2][tau] == ABSTAIN),
    }


def run(units, reps, seed=0):
    """units: list over tasks of pairs. Returns {(method, joint level, miss level): summary}."""
    rng, runs = random.Random(seed), {}
    n_cal = round(FRAC_CAL * len(units))
    for _ in range(reps):
        order = list(range(len(units)))
        rng.shuffle(order)
        cal, test = [units[i] for i in order[:n_cal]], [units[i] for i in order[n_cal:]]
        cal_bad = of_class(cal, VIOLATION)
        joint = {a: threshold(cal, a) for a in JOINT_LEVELS}
        chosen = {("hard_labels", "", ""): (0.0, True)}
        chosen.update({("joint_bound", a, ""): t for a, t in joint.items()})
        for m in MISS_LEVELS:
            tau, ok = threshold(cal_bad, m)
            chosen[("miss_bound", "", m)] = (tau, ok)
            for a, (tau_joint, ok_joint) in joint.items():
                chosen[("both_bounds", a, m)] = (max(tau, tau_joint), ok and ok_joint)
        for key, (tau, ok) in chosen.items():
            runs.setdefault(key, []).append({**measure(test, tau), "tau": tau, "certifiable": float(ok),
                                             "calibration_tasks_with_violation": len(cal_bad)})
    out = {}
    for key, rows in runs.items():
        out[key] = {}
        for name in rows[0]:
            values = [r[name] for r in rows if r[name] is not None]
            out[key][name] = round(st.mean(values), 4) if values else ""
        level = key[2] or None
        misses = [r["miss_rate"] for r in rows if r["miss_rate"] is not None]
        out[key]["share_of_splits_above_miss_level"] = (
            round(st.mean(x > level for x in misses), 4) if level and misses else "")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", required=True)
    ap.add_argument("--labels", default="data/labels_eval_annotator2.csv")
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cache, labels, exclude = ProbCache(args.probs), load_labels(args.labels), pilot_tasks()

    tables, raw = {}, {}
    for rule_id, (dfa, _) in RULES.items():
        if dfa.structured != set(dfa.props):
            raw[rule_id] = (dfa, build_tasks(dfa, cache, labels, rule_id, exclude=exclude))
            tables[rule_id] = verdict_table(raw[rule_id][1], rule_id, dfa)

    # The table look-up must give the threshold of the library function used in the unit tests.
    for rule_id in tables:
        units = of_class(tables[rule_id].values(), VIOLATION)
        if units and alpha_floor(len(units)) <= 0.2:
            assert threshold(units, 0.2)[0] == class_conditional_threshold([raw[rule_id]], VIOLATION, 0.2, GRID)

    scopes = {r: list(t.values()) for r, t in tables.items() if r.split("_")[0] in SINGLE}
    pooled = {}
    for table in tables.values():
        for key, pairs in table.items():
            pooled.setdefault(key, []).extend(pairs)
    scopes["pooled"] = list(pooled.values())

    rows = []
    for scope, units in scopes.items():
        for (method, joint, miss), res in run(units, args.reps).items():
            rows.append({"scope": scope, "method": method, "alpha_joint": joint, "alpha_miss": miss,
                         "tasks": len(units), "tasks_with_violation": len(of_class(units, VIOLATION)), **res})
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out}: {len(rows)} rows")


if __name__ == "__main__":
    main()
