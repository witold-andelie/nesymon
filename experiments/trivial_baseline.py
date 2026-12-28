"""B0, the monitor that always answers "compliant", next to the verdict-level method.

B0 never abstains and is wrong exactly on the true violations, so its wrong-verdict rate is the violation rate of the
labels and needs no labeler. A risk level alpha at or above that rate is met by B0 as well, so the joint bound says
something about a monitor only for alpha below it. The table joins the violation rate with the stored results of
E1 (hard-label error) and E2 (verdict-level calibration); no experiment is run again.

missed_share_ours is the mean miss rate of E2 divided by the violation rate: approximately the share of true
violations that the monitor declares compliant (B0: 1), capped at 1 because both numbers are estimates.

Run from the repository root:  python -m experiments.trivial_baseline
"""
import collections
import csv
import os
import statistics as st

from experiments.e0_pilot import RAW, pilot_tasks
from nesymon.core import VIOLATION, true_verdict
from nesymon.data import load_all
from nesymon.pipeline import assemble, load_labels
from rules.dfas import RULES, applies

OUT = "results/trivial_baseline.csv"
LABELS = {"reviewer": ("data/labels_eval.csv", ""), "annotator2": ("data/labels_eval_annotator2.csv", "_annotator2")}
LABELERS = ("4B", "2B", "glm53")


class NoLabeler:
    """Stands in for the probability cache: only the truth of each trajectory is used here."""

    def get(self, *_):
        return 0.5


def violation_rates(trajs, labels, exclude):
    """{rule: (tasks, violating trajectories, violation rate averaged within tasks, then over tasks)}."""
    labelled, out = {k[0] for k in labels}, {}
    for rule_id, (dfa, _) in RULES.items():
        if dfa.structured == set(dfa.props):
            continue
        tasks = collections.defaultdict(list)
        for t in trajs:
            if t.traj_id in labelled and applies(rule_id, t.domain) and (t.domain, t.task_id) not in exclude:
                tasks[(t.domain, t.task_id)].append(
                    true_verdict(assemble(t, dfa, NoLabeler(), labels), dfa) == VIOLATION)
        out[rule_id] = (len(tasks), sum(map(sum, tasks.values())), st.mean(st.mean(map(float, v)) for v in tasks.values()))
    return out


def read(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def main():
    trajs, exclude, rows = load_all(RAW), pilot_tasks(), []
    for label_set, (path, suffix) in LABELS.items():
        rates = violation_rates(trajs, load_labels(path), exclude)
        for labeler in LABELERS:
            folder = f"results/real_{labeler}{suffix}"
            hard = {r["rule"]: float(r["joint_error_mean"]) for r in read(os.path.join(folder, "e1_main.csv"))
                    if r["method"] == "B2_hard"}
            for r in read(os.path.join(folder, "e2_alpha.csv")):
                n_tasks, n_viol, rate = rates[r["rule"]]
                alpha = float(r["alpha"])
                rows.append({
                    "labels": label_set, "labeler": labeler, "rule": r["rule"], "alpha": alpha, "tasks": n_tasks,
                    "violating_trajectories": n_viol, "joint_error_always_compliant": round(rate, 4),
                    "always_compliant_meets_alpha": int(rate <= alpha),
                    "joint_error_hard_labels": hard[r["rule"]], "hard_labels_meet_alpha": int(hard[r["rule"]] <= alpha),
                    "joint_error_ours": float(r["joint_error"]), "abstain_ours": float(r["abstain"]),
                    "missed_share_ours": round(min(1.0, float(r["miss"]) / rate), 2) if rate else "",
                })
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT}: {len(rows)} rows")


if __name__ == "__main__":
    main()
