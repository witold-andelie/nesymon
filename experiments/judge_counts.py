"""Wrong verdicts without calibration, counted in trajectories: the automaton with each labeler and the two forms of the judge.

An answer of the judge without a verdict counts as P = 0.5, that is, as compliant without calibration (as in e1_judge).
Uses stored probabilities, answers and labels only.

Run from the repository root:
  python -m experiments.judge_counts --labels data/labels_eval_annotator2.csv --out results/judge_definitions_annotator2/counts.csv
"""
import argparse
import csv
import json

from experiments.e0_pilot import pilot_tasks
from experiments.make_annotation_sheet import RAW
from experiments.run_all import linguistic_rules
from nesymon.core import COMPLIANT, monitor
from nesymon.data import TRANSFER_TOOL, WRITE_TOOLS, load_all
from nesymon.labeler import ProbCache
from nesymon.pipeline import assemble, load_labels
from rules.dfas import RULES, applies

PROBS = {"automaton_glm53": "glm-5.3", "automaton_4B": "mlx-community__Qwen3.5-4B-4bit", "automaton_2B": "mlx-community__Qwen3.5-2B-4bit"}
JUDGES = {"judge_without_definitions": "glm-5.3", "judge_with_definitions": "glm-5.3_definitions"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/labels_eval_annotator2.csv")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    labels, exclude = load_labels(args.labels), pilot_tasks()
    ids = {k[0] for k in labels}
    caches = {k: ProbCache(f"data/probs/{f}.jsonl") for k, f in PROBS.items()}
    judges = {}
    for k, f in JUDGES.items():
        with open(f"data/judge/{f}.jsonl", encoding="utf8") as fh:
            judges[k] = {(r["traj_id"], r["rule"]): r["p_violation"] for r in map(json.loads, fh)}
    everything, rows = load_all(RAW), []
    for rule_id in linguistic_rules():
        dfa = RULES[rule_id][0]
        trajs = {t.traj_id: t for t in everything
                 if t.traj_id in ids and applies(rule_id, t.domain) and (t.domain, t.task_id) not in exclude}
        said, truth = {k: {} for k in (*PROBS, *JUDGES)}, {}
        for i, t in trajs.items():
            for k, cache in caches.items():
                data = assemble(t, dfa, cache, labels)
                truth[i] = dfa.run([tuple(y[a] for a in dfa.props) for _, y in data]) in dfa.accepting
                said[k][i] = monitor(len(data), lambda s, a: data[s][0][a], dfa, 0.0)[0] == COMPLIANT
            for k, answers in judges.items():
                p = answers[(i, rule_id)]
                said[k][i] = p is None or p <= 0.5
        wrong = {k: {i for i in trajs if v[i] != truth[i]} for k, v in said.items()}
        for k, w in wrong.items():
            # conversations without the call that the rule is about: a false alarm there comes from a wider reading
            alarms = [trajs[i] for i in w if truth[i]]
            tools = {"R2": lambda d: WRITE_TOOLS[d], "R4": lambda d: {TRANSFER_TOOL}}.get(rule_id[:2])
            idle = "" if tools is None else sum(not any(s.role == "assistant" and s.tool in tools(t.domain) for s in t.steps) for t in alarms)
            rows.append({"rule": rule_id, "monitor": k, "trajectories": len(trajs), "wrong": len(w), "missed": len(w) - len(alarms),
                         "false_alarms": len(alarms), "false_alarms_without_the_call": idle,
                         "also_wrong_in_judge_with_definitions": len(w & wrong["judge_with_definitions"]),
                         "no_answer": sum(judges[k][(i, rule_id)] is None for i in trajs) if k in judges else ""})
    if args.out:
        with open(args.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    for k in (*PROBS, *JUDGES):
        r = [x for x in rows if x["monitor"] == k]
        print(f"{k:<27}", [f'{x["wrong"]} ({x["missed"]})' for x in r], "all", sum(x["wrong"] for x in r),
              "shared with judge with definitions", sum(x["also_wrong_in_judge_with_definitions"] for x in r))


if __name__ == "__main__":
    main()
