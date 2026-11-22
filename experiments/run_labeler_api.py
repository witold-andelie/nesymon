"""Proposition labeler through an OpenAI-compatible API (for example GLM-5.3), for the evaluation trajectories.

Same information as the local labeler (nesymon/labeler.py): the conversation up to and including turn t, rendered
by `render_history`, and each proposition's definition with one positive and one negative example. The propositions
judged at the same step (for example confirm and asks_compensation on an airline user turn) are asked in one call.
The model answers each with a verdict and a confidence from 50 to 100, converted to P(proposition holds).

Probabilities go to data/probs/<model>.jsonl in the ProbCache format, so every experiment script reads them like the
local labeler's; raw answers go to data/probs/<model>_answers.jsonl. Both are append-only, so a run resumes.

Run from the repository root:
  python -m experiments.run_labeler_api --url https://opencode.ai/inference/go/openai/v1/chat/completions \
      --model glm-5.3 [--limit N] [--workers 16]
"""
import argparse
import collections
import csv
import json
import os
import re
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed

from experiments.make_annotation_sheet import RAW
from nesymon.backend_api import ChatBackend
from nesymon.data import load_all
from nesymon.labeler import PROMPT_PREFIX, ProbCache
from nesymon.pipeline import label_sites, load_prop_defs, render_history

QUESTION = """
Judge ONLY whether each of the following propositions holds at turn {t}, the last turn shown.
{blocks}
Think briefly. Then end your answer with exactly one line per proposition, in this form:
{format}
Yes means the proposition holds at turn {t}; confidence is how likely your answer is correct, from 50 to 100."""

BLOCK = """
Proposition {name}: {definition}
Positive example: {pos}
Negative example: {neg}"""


def build(history, t, props, defs):
    blocks = "".join(BLOCK.format(name=a, definition=defs[a]["definition"], pos=defs[a]["positive"][0],
                                  neg=defs[a]["negative"][0]) for a in props)
    fmt = "\n".join(f"{a}: Yes or No, confidence N" for a in props)
    return PROMPT_PREFIX.format(history=history) + QUESTION.format(t=t, blocks=blocks, format=fmt)


def parse(text, props):
    """{prop: P(holds)} from the last line '<prop>: Yes|No ... confidence N' per proposition; missing props left out."""
    out = {}
    for a in props:
        found = re.findall(rf"^\W*{re.escape(a)}\W{{0,6}}(yes|no)\b([^\n]*)$", text, flags=re.I | re.M)
        if found:
            verdict, rest = found[-1]
            conf = re.findall(r"(\d{2,3}(?:\.\d+)?)", rest)
            c = min(max(float(conf[-1]) / 100, 0.5), 1.0) if conf else 1.0
            out[a] = c if verdict.lower() == "yes" else 1 - c
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--labels", default="data/labels_eval.csv", help="sites are taken from this label file")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    defs = load_prop_defs()
    wanted = collections.defaultdict(set)
    for r in csv.DictReader(open(args.labels)):
        wanted[(r["traj_id"], int(r["step"]))].add(r["prop"])
    trajs = {t.traj_id: t for t in load_all(RAW) if any(k[0] == t.traj_id for k in wanted)}
    os.makedirs("data/probs", exist_ok=True)
    stem = os.path.join("data/probs", args.model.replace("/", "__"))
    cache = ProbCache(stem + ".jsonl")
    jobs = []
    for tid, t in sorted(trajs.items()):
        by_step = collections.defaultdict(list)
        for step, a in label_sites(t, defs):
            if a in wanted.get((tid, step), ()) and cache.get(tid, step, a) is None:
                by_step[step].append(a)
        jobs += [(t, step, props) for step, props in sorted(by_step.items())]
    if args.limit:
        jobs = jobs[:args.limit]
    print(f"{len(cache.data)} judgements cached, {len(jobs)} calls to run -> {stem}.jsonl", flush=True)
    backend = ChatBackend(args.url, args.model)
    lock, tokens, failed = threading.Lock(), collections.Counter(), 0

    def run(job):
        t, step, props = job
        prompt = build(render_history(t.steps[:step + 1]), step + 1, props, defs)
        session = str(uuid.uuid5(uuid.NAMESPACE_URL, "nesymon-labeler/" + t.traj_id))
        got, text, usage = {}, "", {}
        for _ in range(3):                                    # retry empty or incomplete answers
            resp = backend.chat([{"role": "user", "content": prompt}], session=session, temperature=0,
                                max_tokens=8000)
            text = resp["choices"][0]["message"].get("content") or ""
            usage = resp.get("usage", {})
            got = parse(text, props)
            if len(got) == len(props):
                break
        return t, step, props, got, text, usage

    with open(stem + "_answers.jsonl", "a") as raw, ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run, j) for j in jobs]
        for n, fut in enumerate(as_completed(futures), start=1):
            try:
                t, step, props, got, text, usage = fut.result()
            except Exception as e:                            # the job is retried on the next run
                failed += 1
                print("failed:", str(e)[:200], flush=True)
                continue
            with lock:
                for a in props:
                    cache.put(t.traj_id, step, a, got.get(a, 0.5))   # no answer = no information
                raw.write(json.dumps({"traj_id": t.traj_id, "step": step, "props": props, "parsed": got,
                                      "answer": text}) + "\n")
                raw.flush()
                tokens["prompt"] += usage.get("prompt_tokens", 0)
                tokens["completion"] += usage.get("completion_tokens", 0)
                tokens["unparsed"] += len(props) - len(got)
            if n % 100 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} calls, {dict(tokens)}, failed {failed}", flush=True)
    print(f"finished: {len(jobs) - failed} calls written, {failed} failed, {dict(tokens)}", flush=True)


if __name__ == "__main__":
    main()
