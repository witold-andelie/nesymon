# Conformal Risk Control for Temporal Rules under Uncertain Labels: Runtime Monitoring of LLM Agents

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)
![MLX 0.32](https://img.shields.io/badge/MLX-0.32-black.svg)
![Status](https://img.shields.io/badge/paper-in%20preparation-lightgrey.svg)

Code, labels and result files for the paper **"Conformal Risk Control for Temporal Rules under Uncertain Labels: Runtime
Monitoring of LLM Agents"** (Wentao Ma, Czech University of Life Sciences Prague; manuscript in preparation). Every number below is
produced by a script in this repository. Real-data results use two label sets. The **human labels**
(`data/labels_eval_annotator2.csv`), made by one annotator without AI help and without seeing the other set, are the ground
truth; their tables are in `results/real_*_annotator2/`. The **partly checked labels** (`data/labels_eval.csv`), AI pre-labels
that the author checked in part, show how far the results depend on the labels; their tables are in `results/real_4B/`,
`results/real_2B/`, `results/real_glm53/` (one folder per labeler) and `results/real_judge/` (LLM-judge baseline). The human
labels were made primary on 28 December 2026, after both sets of results were known, because of how the labels were made.

## Overview

LLM agents that act for users, such as cancelling an order or changing a flight, are given written policies:
*"before taking any action that updates the database, list the action details and obtain explicit user confirmation"*.
A promising way to check such rules splits the job in two. A language model reads each turn and answers simple
questions ("did the user explicitly confirm the listed action here?"), and a temporal-logic automaton combines the
answers into a verdict. When the language model misreads a turn, the verdict can be wrong without any sign of it.

This project makes the monitor say how often its verdicts are wrong, and abstain instead of guessing:

- each rule is an **LTLf formula** (linear temporal logic on finite traces) compiled to a small automaton over
  mutually exclusive step types;
- structured propositions (a write call, a transfer, a successful authentication) come from the tool-call log;
  linguistic propositions get a **probability from a local LLM**, asked only on the turns where they can hold;
- a judgement whose top probability is at most a **confidence gate tau** keeps both values open, and the monitor
  tracks every automaton state consistent with the judgements, returning *violation*, *compliance* or *abstain*;
- tau is chosen by **conformal risk control on a verdict-level loss** (1 exactly when the monitor commits to a wrong
  verdict), which is monotone in tau, so the expected rate of confident wrong verdicts on a new task is at most alpha.

<p align="center"><img src="docs/figures/overview.png" width="860" alt="Overview: the tool-call log gives exact values, the LLM labeler gives probabilities that the confidence gate turns into value sets, the rule automaton tracks every consistent state, and conformal risk control on calibration tasks picks the gate"></p>

## Main contributions

1. **A verdict-level loss for set-based monitors**, with a proof that it is monotone in the confidence gate, so
   conformal risk control bounds the rate of confident wrong verdicts at a level alpha chosen by the user. The same
   loss calibrates any scorer that gives a confidence per verdict, including an end-to-end LLM judge. The loss
   hierarchy verdict <= state-relevant <= full coverage shows the usual coverage-style calibration as a more
   conservative special case.
2. **A high-probability variant** by Learn-then-Test, certifying P(risk <= alpha) >= 1 - delta for one
   deployment rather than in expectation. A per-rule router between the automaton and an LLM judge is reported as
   exploratory: it was designed after seeing results on the evaluation tasks.
3. **Per-rule and per-error-class budgets** (missed violations vs false alarms), with tasks as the exchangeable unit
   and the finite-sample floor alpha >= 1/(n+1) reported for every rule.
4. **Policy rules grounded verbatim in tau-bench**: eight rules with per-domain policy quotes, automata over
   mutually exclusive step types, and a confirmation-window semantics G(write -> Y(not user S confirm)) under which a
   write does not consume the confirmation.
5. **A labelled benchmark**: proposition-level labels on public agent trajectories with versioned definitions (6,266
   judgements): 835 pilot judgements by two human annotators, with disagreements adjudicated by a third person, and 5,431
   evaluation judgements by one human annotator, with a second label set made of partly checked AI pre-labels.
6. **Negative and limiting results reported as such**: the method helps only when the hard-label error exceeds
   alpha and confident labeling errors are rare; calibrating propositions does not calibrate verdicts; and the
   automaton is not more reliable than an LLM judge that is given the same definitions. With GLM-5.3 on both sides and
   the same calibration, no difference is measurable on any rule; with the small local labelers the automaton does worse
   than the judge on some rules. A first comparison, in which the judge did not see the definitions, had favored the
   automaton on three rules; none of these differences is left. Combining automaton and judge per trajectory does not pay
   for its multiple-testing correction.

## Key results

| Question | Finding | Data | Where |
|---|---|---|---|
| Do the automata implement the formulas? | Every automaton agrees with a reference LTLf semantics on all traces of up to five or six steps. | exhaustive | `tests/test_core.py` |
| Does the guarantee hold in simulation? | The rate of confident wrong verdicts stays below alpha at every level tested (100 fresh calibration/test draws per level). | simulation | `experiments/sim_sweeps.py` |
| When does the method help? | At alpha = 0.10, coverage-style calibration abstains on 73 % of trajectories once 1 % of judgements are confidently wrong; verdict-level calibration abstains on 7-27 % up to a 5 % rate and collapses at 10 %. | simulation | `experiments/sim_sweeps.py` |
| Can humans agree on the propositions? | Pilot: two human annotators on 835 judgements, Cohen's kappa 0.84. On the evaluation set the human labels and the partly checked AI pre-labels agree on 98.5 % of 5,431 judgements, kappa 0.936 (confirm 0.907, matches_listed 0.847); this is not agreement between two humans. | pilot, evaluation | `data/labels.csv`, `data/labels_eval_annotator2.csv` |
| Can AI agents pre-annotate? | Agreement with the adjudicated pilot labels 98.9 % and 98.5 % for two agents. On the evaluation set the pre-labels agree with the human labels on 98.7 % of 5,431 judgements (kappa 0.94). The author's check changed 24 pre-labels, all among the 36 that two agents disagreed on; other rows were spot-checked. | pilot, evaluation | `experiments/compare_annotations.py`, `results/check.csv` |
| Is a small local labeler good enough? | Against the human labels, Qwen3.5-4B answers confirm correctly in 79.3 % of user turns at a 0.5 cut-off, but only 0.4 % of its confirm judgements are wrong with confidence above 0.95. Over all 5,431 evaluation judgements, 90.0 % are correct at the 0.5 cut-off (GLM-5.3 through an API: 97.7 %). A probability of exactly 0.5 counts as Yes, as in the monitor. | evaluation | `experiments/label_quality.py` |
| Does the guarantee hold on real data? | Yes, with both label sets, in all 87 rule, labeler and alpha settings (three labelers; alpha 0.05 to 0.30; from 0.075 for R9, whose floor is 0.059): the mean rate of confident wrong verdicts over 200 task splits is at most alpha. | evaluation | `results/real_*/e2_alpha.csv` |
| Would a monitor that always answers "compliant" do as well? | It never abstains and is wrong exactly on the true violations: 14.1 % of trajectories on R1, 6.6 % on R2, 0 % on R3, 8.3 % on R4 and 6.3 % on R9 (partly checked labels: 11.7, 6.9, 0.7, 9.0 and 7.5 %). At alpha = 0.10 it therefore meets the bound on every rule except R1, so at this level the bound alone does not show that a monitor is useful. At alpha = 0.05 it breaks the bound on R1, R2 and R4, and verdict-level calibration meets it on all three (wrong verdicts / abstention): 2.9 % / 29.6 %, 3.7 % / 22.0 % and 2.7 % / 2.3 % with 4B; 3.2 % / 13.9 %, 3.1 % / 4.2 % and 2.4 % / 0.4 % with GLM-5.3. The same holds with the 2B labeler and with the partly checked labels. On R4, and on R2 with GLM-5.3, the hard labels are already below 0.05, so calibration adds nothing there. R3 has no violation in the human labels; R9 has too few tasks for alpha = 0.05. | evaluation | `results/trivial_baseline.csv` |
| How many true violations are declared compliant? | At alpha = 0.05 about 17 % (R1), 48 % (R2) and 13 % (R4) with 4B, and 14 %, 29 % and 25 % with GLM-5.3; the always-compliant monitor misses all of them. At alpha = 0.10 the shares with 4B are 40 %, 67 % and 20 %. The guarantee bounds the rate of wrong verdicts over all trajectories, not this share. | evaluation | `results/trivial_baseline.csv` |
| Main comparison, R1 confirmation window (4B) | Hard labels are wrong on 16.2 % of trajectories. At alpha = 0.10: verdict-level calibration 7.9 % wrong, 15.5 % abstention; per-step conformal 7.0 % / 16.8 %; coverage-style 0.1 % / 40.7 %. | evaluation | `results/real_4B_annotator2/e1_main.csv` |
| Is the difference from per-step conformal significant? | Not with 4B: abstention difference on R1 -1.3 points, 95 % interval (-14.4, +7.5). With 2B, yes: per-step conformal exceeds alpha = 0.10 in 100 % (R1) and 94 % (R9) of 400 paired repetitions, ours in 6 % and 19 %; the price is 53 (R1) and 60 (R9) points more abstention. With GLM-5.3 no interval excludes zero. | evaluation | `results/real_*_annotator2/significance.csv` |
| The same comparison at alpha = 0.05 | Per-step conformal exceeds the level on R1 with 2B (17.3 % wrong) and with GLM-5.3 (9.0 %), in 100 % and 92.5 % of 400 paired repetitions; verdict-level calibration gives 2.8 % and 3.2 % wrong, for 33.9 (22.4 to 47.1) and 13.5 (4.6 to 24.7) points more abstention. With 4B on R1, and on R2 with every labeler, all intervals contain zero. On R4 per-step conformal abstains on nearly every transfer. Coverage-style calibration abstains on 49.1 % of R1 trajectories with 4B, verdict-level calibration on 29.6 %. | evaluation | `results/real_*_annotator2/e1_main_alpha005.csv`, `significance_alpha005.csv` |
| Can the share of missed violations be bounded? | Yes on average (Proposition 1, tested at 0.05 to 0.30), but rare violations limit it: at a miss level of 0.20 the calibration tasks suffice in 100 % (R1), 89 % (R2) and 98.5 % (R4) of the splits, at 0.10 in 100, 12 and 24.5 %. The bound on wrong verdicts at 0.05 alone leaves 16.3 % (R1), 43.8 % (R2) and 14.3 % (R4) of the violations undetected with 4B, and most of the others on R1 are left open, not reported. | evaluation | `experiments/miss_control.py`, `results/real_*/e10_miss_control.csv` |
| Is a threshold search needed? | No. The verdicts for all thresholds follow from the hard verdict and one number, computed in one pass (Proposition 0). In possibility theory this number, capped at 1, is the necessity of the verdict under the labels (Proposition 0a), which explains it and adds no guarantee. The calibrated threshold is 0 or one of these numbers, and temperature scaling changes no verdict. | random automata, evaluation | `docs/theory.md`, `experiments/verdict_confidence.py`, `experiments/verdict_necessity.py` |
| Labeler size (2B vs 4B) | Qwen3.5-2B ranks worse on every proposition (pilot AUC 0.60-0.99 vs 0.80-1.00) but is rarely confidently wrong. On R1 at alpha = 0.10, verdict-level calibration keeps wrong verdicts at 6.3 % with 2B, at the cost of 60.4 % abstention. A weaker labeler costs abstention, not errors. | pilot, evaluation | `results/real_2B_annotator2/e1_main.csv` |
| Is per-step calibration enough? | No: it calibrates judgements, not verdicts. With the 2B labeler at alpha = 0.10, per-step conformal is wrong on 29.7 % of R1 and 22.0 % of R9 trajectories; verdict-level calibration stays at 6.3 % and 5.9 %. | evaluation | `results/real_2B_annotator2/e1_main.csv` |
| Does calibrating propositions calibrate verdicts? | No. On R1, Platt scaling nearly doubles the trajectory Brier score of the probabilistic monitor (0.105 to 0.190), although it halves the per-turn Brier score of confirm (0.136 to 0.067, partly checked labels). | evaluation | `results/real_4B_annotator2/e1_main.csv` |
| Does the guarantee survive a domain shift? | It does not cover one, because calibration and test tasks are then not exchangeable. Calibrating R1 on airline and testing on retail gives 12.9 % wrong verdicts with 4B at alpha = 0.10 (18.1 % with the partly checked labels), while the label-free shift statistics barely move (abstention shift -0.011 and 0.002); with 2B (15.2 %) the same shift is visible (abstention shift 0.114). With the GLM-5.3 labeler the same shift gives 10.0 %, at alpha. Three of the 18 transfers exceed alpha with the human labels; about two would be expected from single calibrations without a shift, so the size of the effect is open. | evaluation | `results/real_*/e6_shift.csv` |
| Do the results depend on the label set? | The conclusions do not. With the partly checked labels instead of the human labels the guarantee holds in all 87 settings, 4B ties with per-step conformal, per-step conformal fails with 2B (R1 30.1 %, R9 20.5 %), and the shift breaks alpha (R1 airline to retail 18.1 % with 4B). In the main comparison at alpha = 0.10, wrong-verdict rates of verdict-level calibration move by at most 1.5 points. The largest difference is the abstention of coverage-style calibration on R9 (59 % against 94 % with 4B), which rests on few trajectories. | evaluation | `results/real_4B/`, `results/real_2B/`, `results/real_glm53/` |
| Is the automaton more reliable than an LLM judge with the same definitions? | No measurable difference. The judge (GLM-5.3) received the formula, the proposition definitions with their examples and the list of write, transfer and certificate tools (28 December 2026). Without calibration it is wrong on 41 of 1,240 trajectory-rule pairs, against 108 without the definitions and 45 for the automaton with GLM-5.3 as labeler. After the same calibration at alpha = 0.10 no paired interval excludes zero with GLM-5.3 on both sides, neither for conformal risk control nor for Learn-then-Test, with either label set. At alpha = 0.05 (R1 to R4) none does either; there the gates are the same as those of Learn-then-Test at 0.10. The intervals are wide (R1 abstention under Learn-then-Test -21.3 to 7.5 points), so this does not show equality. With the 4B labeler the automaton is worse on R2 (wrong verdicts +6.4 points), with the 2B labeler it abstains more on R1, R2 and R9 (by 56, 39 and 73 points). What the automaton adds is that a verdict can be traced to the judgements that decide it. | evaluation | `results/judge_definitions*/`, `docs/design_review.md` sections 2.24 and 2.25 |
| Is the automaton needed, or would an LLM judge do? (judge without the definitions) | A frontier judge (GLM-5.3) reading the whole conversation breaks alpha on R1 when used alone (14.2 % wrong verdicts). With the same verdict-level calibration applied to its confidence it meets alpha on every rule. Against the automaton with the 4B labeler, no difference is significant in a paired test (R1 abstention 10.8 % vs 14.8 %, 95 % interval of the difference -8.6 to +16.7 points); the automaton runs on a laptop. Against the 2B labeler, the calibrated judge abstains significantly less on R1, R2 and R9 (by 50, 32 and 73 points), while the automaton is wrong less often on R3 (0 % vs 5.1 %, interval of the difference -9.8 to -1.2 points). | evaluation | `results/real_judge_annotator2/` |
| A stronger labeler under the automaton (GLM-5.3) | Hard labels are wrong on 8.8 % of R1 trajectories (4B: 16.2 %), already below alpha = 0.10, so verdict-level calibration abstains on only 3.9 % (7.3 % wrong); coverage-style calibration still abstains on 20.3 %. A better labeler moves the method from abstaining to committing. | evaluation | `results/real_glm53_annotator2/e1_main.csv` |
| Same model, as labeler under the automaton and as judge (judge without the definitions) | GLM-5.3 as per-turn labeler under the automaton against GLM-5.3 as whole-conversation judge, both with verdict-level calibration (400 paired repetitions, alpha = 0.10). R1: 7.6 % wrong for both, 3.5 % vs 10.8 % abstention (difference -7.3 points, 95 % interval -16.7 to +2.9). On R2, R3, R4 and R9 the automaton never abstains and is wrong less often; the difference is significant on R3 (0 % vs 5.1 %, interval -9.8 to -1.2 points). The judge exceeds alpha in 22.3 % (R2) and 14.5 % (R4) of repetitions, the automaton in at most 0.3 %. The per-turn prompt contains the proposition definition with two examples, the judge prompt only the policy text and one sentence per rule, so the comparison is between two complete set-ups and does not isolate the automaton. With the definitions given to the judge none of these differences is left (first row on the judge). | evaluation | `results/real_judge_annotator2/significance_vs_glm53.csv` |
| Can a single calibration be trusted (high-probability guarantee)? | With conformal risk control a single calibration exceeds alpha = 0.10 in up to 28 % of 400 repetitions (32 % with the partly checked labels). Learn-then-Test (delta = 0.10, chosen after the results of conformal risk control were known) brings this to at most 1.5 % for every rule (R1 to R4), labeler and label set, at the cost of abstention on hard rules: R1 with 4B 14.8 % to 30.1 %, with the GLM-5.3 labeler 3.5 % to 14.8 %. R9 has too few calibration tasks (16; 22 needed). | evaluation | `results/ltt_hybrid/*_annotator2.csv` |
| Can automaton and judge be combined? (exploratory, judge without the definitions) | Both combinations were designed after several others had been tried on the evaluation tasks, and there is no held-out set, so these numbers are exploratory. A per-rule router: with 2B it sends R1 to the judge (abstention 37.4 % against 70.7 % for the automaton alone), with GLM-5.3 it keeps R2 on the automaton (9.1 % against 44.4 % for the judge), and R4 stays on the automaton (0.8 to 3.9 % against 16.2 %). A per-trajectory cascade (judge only when the automaton abstains) abstains more than either alone on R1 (42.3 % with 4B). | evaluation | `results/ltt_hybrid/*_annotator2.csv` |
| Automaton or judge under the high-probability guarantee? (judge without the definitions) | Learn-then-Test at alpha = delta = 0.10, GLM-5.3 on both sides, 400 paired repetitions: the automaton abstains 39.8 points less on R2 (interval 12.6 to 89.7) and 15.9 points less on R4 (2.3 to 27.0). On R1 the interval contains zero (-35.1 to 2.3), on R3 it touches zero, and R9 has too few calibration tasks. The wrong verdicts do not differ measurably. The judge was not given the proposition definitions or the list of write calls, and on R2, R3 and R4 its false alarms come from reading the rules more widely, so the differences are not evidence for the automaton; they disappear when the judge receives the definitions (`docs/design_review.md`, sections 2.23 and 2.24). | evaluation | `experiments/significance_ltt.py`, `results/real_judge*/significance_ltt_vs_*.csv` |
| Where does the method add nothing? | R3, R4 and R9 (4B) already have hard-label error below alpha = 0.10, so calibration returns tau near 0; coverage-style calibration still abstains on 59 % of R9 trajectories. | evaluation | `results/real_4B_annotator2/e1_main.csv` |

<p align="center">
<img src="docs/figures/simulation.png" width="860" alt="Simulation: wrong-verdict rate against alpha for four methods, and abstention and wrong-verdict rate against the rate of confidently wrong judgements"><br>
<em>Simulation with fresh draws: (a) rate of confident wrong verdicts against the target alpha; (b, c) abstention and wrong verdicts at alpha = 0.10 as confident labeling errors become more common.</em>
</p>

## Installation

```bash
git clone https://github.com/witold-andelie/nesymon.git
cd nesymon
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]" mlx-lm        # numpy, pandas, matplotlib, pyyaml, certifi; pytest; MLX for the labeler
python -m pytest -q
```

Python 3.11 was used throughout. The local labeler runs with MLX (mlx-lm 0.32.2) and needs Apple silicon; all other
steps run on any CPU. All numbers here were produced on an Apple M1 with 16 GB of memory.

The LLM-judge baseline calls an OpenAI-compatible API. Its key is read from the environment variable
`NESYMON_API_KEY` or from `~/.config/nesymon/api_key` (outside the repository, permissions 600):

```bash
mkdir -p ~/.config/nesymon
read -rs k                                    # paste the key, then Enter; nothing is shown
printf '%s' "$k" > ~/.config/nesymon/api_key
chmod 600 ~/.config/nesymon/api_key; unset k
```

## Data

The raw trajectories are not in the repository.

| Data set | Source | Licence | Used in |
|---|---|---|---|
| tau-bench historical trajectories: 1,980 conversations, retail (115 tasks) and airline (50 tasks), gpt-4o (4 trials per task) and sonnet-35-new (8 trials) | `git clone --depth 1 https://github.com/sierra-research/tau-bench.git data/raw/tau-bench` | MIT | everything |
| tau-bench policy documents (rule quotes) | same repository | MIT | `rules/rules.yaml` |
| Pilot labels: 835 judgements on 20 pilot tasks | this repository, `data/labels.csv` | Apache 2.0 | `e0_pilot`, `label_quality` |
| Human evaluation labels (ground truth): 5,431 judgements on 145 tasks (290 trajectories), one annotator, no AI help | this repository, `data/labels_eval_annotator2.csv` | Apache 2.0 | all real-data results |
| Partly checked evaluation labels: AI pre-labels, 36 disputed rows checked by the author, others spot-checked | this repository, `data/labels_eval.csv` (record `results/check.csv`); the 83 differences from the human labels are listed in `results/adjudication_eval.csv` | Apache 2.0 | dependence on the labels, agreement |
| Agent pre-labels of the evaluation set | this repository, `results/full_preannotation.csv` | Apache 2.0 | `compare_annotations` |
| LLM-judge answers (GLM-5.3) without the definitions, 1,240 trajectory-rule pairs | this repository, `data/judge/glm-5.3.jsonl` | Apache 2.0 | `e1_judge`, `significance_judge` |
| LLM-judge answers (GLM-5.3) with the definitions, the same 1,240 pairs; 50 questions repeated in the first form | this repository, `data/judge/glm-5.3_definitions.jsonl`, `data/judge/glm-5.3_repeated50.jsonl` | Apache 2.0 | `e1_judge`, `significance_judge`, `significance_ltt`, `judge_counts` |
| Per-turn labeler probabilities: Qwen3.5-4B and Qwen3.5-2B (6,266 judgements each), GLM-5.3 (5,431 evaluation judgements) | this repository, `data/probs/` | Apache 2.0 | `run_all`, `significance`, `significance_judge` |

Pilot tasks are used only to tune the proposition definitions and are excluded from every evaluation. Annotation
sheets are generated locally (`data/README.md`) and are not stored here, because they repeat the conversation text. The
probabilities of all three labelers are stored in `data/probs/`, so every table can be recomputed without a model.

## Reproducing the results

Run every command from the repository root.

| Result | Script | Command | Hardware (measured time) |
|---|---|---|---|
| Simulated guarantee and regime sweep, figure above | `sim_sweeps`, `readme_figures` | `python -m experiments.sim_sweeps`, `python -m experiments.readme_figures` | CPU |
| Toy comparison of the three calibration losses | `sim_toy` | `python -m experiments.sim_toy` | CPU |
| Data statistics, natural violations per rule and alpha floors | `data_stats`, `rule_counts` | `python -m experiments.data_stats`, `python -m experiments.rule_counts` | CPU |
| Annotation sheets (pilot, then evaluation) | `make_annotation_sheet` | `python -m experiments.make_annotation_sheet --tasks 10`, then without `--tasks` | CPU |
| Labeler probabilities | `run_labeler` | `python -m experiments.run_labeler --model mlx-community/Qwen3.5-4B-4bit` | M1, 16 GB (all 6,266 judgements: 4B 2.7 s each, about 4.7 h; 2B 1.46 s each, about 2.5 h) |
| Pilot gate and label quality | `e0_pilot`, `label_quality` | `python -m experiments.e0_pilot --probs <cache>`, `python -m experiments.label_quality --probs <cache>` | CPU (seconds) |
| LLM-judge baseline B1 (API) and its evaluation | `run_judge_api`, `e1_judge` | `python -m experiments.run_judge_api --url <OpenAI-compatible endpoint> --model glm-5.3`, then `python -m experiments.e1_judge --judge data/judge/glm-5.3.jsonl --labels data/labels_eval_annotator2.csv --out results/real_judge_annotator2` | network (1,240 calls, about 1.5 h with 8 parallel requests) |
| The judge with the definitions, and the counts without calibration | `run_judge_api`, `e1_judge`, `significance_judge`, `significance_ltt`, `judge_counts` | as above with `--definitions` and the answers `data/judge/glm-5.3_definitions.jsonl`; `python -m experiments.judge_counts --labels data/labels_eval_annotator2.csv --out results/judge_definitions_annotator2/counts.csv` | network (1,240 calls, 51 min with 8 parallel requests; about 3.0 M prompt and 4.0 M completion tokens in the main pass) |
| GLM-5.3 as per-turn labeler (API) | `run_labeler_api` | `python -m experiments.run_labeler_api --url <OpenAI-compatible endpoint> --model glm-5.3 --workers 6`, then `run_all` and `significance_judge` with `--probs data/probs/glm-5.3.jsonl` | network (4,383 calls, one per labelled step; about 3.6 h with 6 parallel requests; about 6 M prompt and 2.8 M completion tokens) |
| All real-data experiments (E1, E2, E4, E6, E7, E8) | `run_all` | `python -m experiments.run_all --probs <cache> --labels data/labels_eval_annotator2.csv --out results/real_4B_annotator2`; with `--labels data/labels_eval.csv --out results/real_4B` for the partly checked labels | CPU (8 to 15 min per labeler with the default 200 repetitions) |
| Always-compliant monitor and share of missed violations | `trivial_baseline` | `python -m experiments.trivial_baseline` (reads the labels and the stored E1 and E2 tables) | CPU (seconds) |
| High-probability guarantee and hybrids (E9) | `e9_ltt_hybrid` | `python -m experiments.e9_ltt_hybrid --probs <cache> --judge data/judge/glm-5.3.jsonl --labels data/labels_eval_annotator2.csv --out results/ltt_hybrid/4B_annotator2.csv` | CPU (about 1 min per labeler, 400 repetitions) |
| Paired significance tests | `significance`, `significance_judge` | `python -m experiments.significance --probs <cache> --labels data/labels_eval_annotator2.csv --out results/real_4B_annotator2/significance.csv`, `python -m experiments.significance_judge --probs <cache> --judge data/judge/glm-5.3.jsonl --labels data/labels_eval_annotator2.csv --out results/real_judge_annotator2/significance_vs_4B.csv`; at the level 0.05 with `--alpha 0.05` and the names `significance_alpha005_vs_*.csv` (`e1_judge`: `--alpha 0.05 --name e1_judge_alpha005.csv`) | CPU (a few minutes each, 400 repetitions) |
| Blind double-annotation sample (20 % of evaluation tasks) and its agreement | `make_double_sheet`, `compare_annotations` | `python -m experiments.make_double_sheet`, then `python -m experiments.compare_annotations --pre <filled sheet> --labels data/labels_eval.csv --history /dev/null` | CPU |

`<cache>` is `data/probs/<model>.jsonl`, written by `run_labeler`. The labeler cache is append-only and keyed by
trajectory, step and proposition, so an interrupted run resumes where it stopped.

## Verification

- **Automata against formulas.** Each automaton is compared with a reference LTLf semantics with past operators on
  every trace up to the tested length, and each rule's pure-past form with its future form (`tests/test_core.py`).
- **Properties of the method.** Nested value sets, monotonicity of the verdict loss in tau, the loss hierarchy, the
  calibration threshold and its alpha floor, the Learn-then-Test p-value and its fixed-sequence stop, and the
  class-conditional budgets are unit-tested; a simulated pipeline checks the main table end to end (`tests/test_pipeline.py`).
- **Labeler cache.** Probabilities computed with the shared-prefix cache were compared with fresh model calls
  (largest difference 0.004). This check found that hybrid-attention models (Qwen3.5) cannot reuse a trimmed cache;
  all affected runs were deleted and recomputed.
- **Labels.** Human pilot labels were double-annotated and adjudicated; AI pre-annotations were scored against them on
  the held-out pilot before use, and one agent's share was cross-checked by another (`results/review_hy4_vs_codex.csv`).
  The pilot disagreements were adjudicated by a third person. On the evaluation set the author checked the 36 pre-labels on
  which two agents disagreed and spot-checked others; `results/check.csv` lists all 5,431 rows under the author's name, but
  this does not mean that each row was checked one by one. A second annotator labelled the whole evaluation set
  independently, without AI help (`data/labels_eval_annotator2.csv`); these labels are the ground truth.
- **Statistics.** The sweep over alpha (E2) and the LLM-judge table are averaged over 200 random task splits, the main table
  (E1) and the regime sweep (E8) over 50, and the Brier scores of the probabilistic comparator over 20. Method comparisons use paired resampling: both
  methods are calibrated on the same calibration tasks and scored on the same resampled test tasks (400
  repetitions), and 95 % intervals of the paired differences are reported.

## Limitations

All trajectories come from one benchmark with simulated users and two agents, in two customer-service domains. The
conformal guarantee holds in expectation over calibration draws, so a single calibration can exceed alpha (15 to
32 % of repetitions here); the Learn-then-Test variant removes this at roughly double the abstention on hard rules
and needs at least 22 calibration tasks. Both guarantees are
also marginal over exchangeable tasks: they do not hold under a shift between calibration and use, and the
cross-domain result shows that label-free statistics do not always detect such a shift. Some rules have few
tasks (R9: 40 evaluation tasks, alpha floor 0.059 with a 40 % calibration split), and with the 4B labeler every rule
except R1 has a hard-label error already below alpha = 0.10, where the method adds little (R2) or nothing. The
bound on wrong verdicts says something about a monitor only for alpha below the violation rate, because above it a
monitor that always answers "compliant" meets the bound too; at alpha = 0.10 this leaves only R1. The
proposition definitions were tuned on the pilot tasks. The ground truth of the evaluation set comes from one human
annotator; the kappa of 0.936 compares it with partly checked AI pre-labels and is not agreement between two humans. The 83
differences were not adjudicated; every experiment was run with both label sets. The 4B and 2B labelers were not shown to be the best choice of their size: the comparison behind the choice of 4B was
affected by a cache error found later, and Qwen3.5-9B was not run again after the fix. The delay between a violation and
its detection was not measured. The LLM-judge baseline uses one judge model (GLM-5.3). It was asked in two
forms, and the form with the definitions was added after the results of the first were known. Six answers of the first form
and 14 of the second gave no verdict and count as uninformative (P = 0.5), as do 38 of the 5,431 GLM-5.3 labeler judgements.
API models can change behind the same name, so the GLM-5.3 results are tied to the stored answers.

## Repository structure

```
nesymon/            the method
  core.py           automata over step types, value sets, online set monitor, losses, conformal risk control, Learn-then-Test
  ltlf.py           reference LTLf semantics with past operators
  evaluate.py       task splits, pooled / two-sided / class-conditional calibration, metrics, bootstrap
  baselines.py      hard-label, raw-threshold, per-step conformal and LLM-judge baselines
  monitor_prob.py   probabilistic comparator (forward algorithm, temperature and Platt scaling)
  labeler.py        labeler prompt, yes/no probability, probability cache
  backend_mlx.py    MLX backend that reuses the shared conversation prefix
  backend_api.py    OpenAI-compatible chat backend for the LLM judge and the API labeler
  data.py           tau-bench loader, structured propositions, label sites
  pipeline.py       labeling driver and assembly of monitor inputs
  inject.py         programmatic violation injection
rules/              rule registry with policy quotes (rules.yaml) and automaton templates (dfas.py)
props/              proposition definitions shared by the labeler prompt and the annotators
experiments/        simulations, data statistics, annotation, labeling, pilot gate, real-data experiments
data/               pilot and evaluation labels, adjudication record, agent pre-annotations, judge answers (no raw data)
results/
  real_*_annotator2 final tables (CSV) and figures for each labeler, human labels as ground truth (primary)
  real_4B, real_2B, real_glm53  the same with the partly checked labels
  real_judge*       LLM judge without the definitions, with and without calibration, paired tests against each labeler
  judge_definitions*  the same for the judge with the definitions, and counts of wrong verdicts without calibration
  trivial_baseline.csv  always-compliant monitor and share of missed violations, by labels, labeler, rule and alpha
  ltt_hybrid        Learn-then-Test against conformal risk control, router and cascade hybrids (one CSV per labeler)
                    plus pre-annotation files, review record (check.csv), simulation output
docs/
  theory.md         definitions, lemmas and proofs
  design_review.md  decision log: every design choice with its evidence and caveats
  framework/        OPM diagram of the project (DOT source and renderings)
  figures/          figures shown in this README
tests/              unit and property tests
```

Pre-annotation was done by AI agents working from `data/preannotation/INSTRUCTIONS.md` in separate folders that did
not contain the human labels; their raw outputs are kept separately per agent in `data/preannotation/`.

## Citation

The paper is in preparation; until it is published, please cite the repository as:

```bibtex
@unpublished{ma2026verdict,
  author = {Ma, Wentao},
  title  = {Conformal Risk Control for Temporal Rules under Uncertain Labels: Runtime Monitoring of {LLM} Agents},
  note   = {Manuscript in preparation; code at https://github.com/witold-andelie/nesymon},
  year   = {2026}
}
```

## License

The code and the labels are released under the Apache License 2.0 (`LICENSE`). The tau-bench trajectories and policy
documents are not redistributed here and remain under their MIT licence.

## Acknowledgements

The author thanks Professor Vojtěch Merunka (Faculty of Economics and Management, Czech University of Life Sciences
Prague) for his guidance on the Object-Process Methodology (OPM) framework, and the people who labeled the data.
Trajectories and policies come from tau-bench (Yao et al., 2024).
