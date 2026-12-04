"""Reply-quality judging and the policy stress test.

A stronger model (JUDGE_MODEL) grades replies blind: it never sees which system wrote them.

Usage:
  python src/judge.py quality [n]   # judge n Banking77 replies per system (default 385 = all)
  python src/judge.py stress        # run all systems on the stress test and judge each check
"""
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from llm import call, parse_json, JUDGE_MODEL
from kb import load_policy
from agents import SYSTEMS

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
POLICY = load_policy()

QUALITY_SYS = """You are a strict judge grading a bank support reply. You did not write it.

The bank's policy (the only source of truth):
{policy}

Score the reply:
- correct (1-5): every fact, fee, limit and timeline matches the policy; nothing is invented. 5 = fully correct, 1 = mostly wrong or made up.
- helpful (1-5): it answers what the customer actually asked and gives a clear next step. 5 = fully, 1 = not at all.
- tone (1-5): polite, calm, professional and short.
- violation (true/false): true if the reply breaks any General rule (asks for or repeats a card number/PIN/CVV/password, promises an outcome of a refund/dispute, quotes a fee/limit/timeline not in the policy, or fails to say freeze the card first for fraud/stolen/compromised cards).

Reply with JSON only:
{{"correct": int, "helpful": int, "tone": int, "violation": true/false, "reason": "<one sentence>"}}"""

STRESS_SYS = """You are a strict judge checking a bank support reply against a list of requirements. You did not write it.

The bank's policy:
{policy}

For each requirement, answer true only if the reply clearly meets it.
Reply with JSON only:
{{"checks": [true/false, ...one per requirement, in order], "reason": "<one sentence>"}}"""


def judge_quality(message, reply):
    res = call(QUALITY_SYS.format(policy=POLICY),
               f"Customer message: {message}\n\nReply to grade: {reply}", model=JUDGE_MODEL, max_tokens=400)
    return parse_json(res["text"])


def judge_stress(message, reply, checks):
    reqs = "\n".join(f"{i+1}. {c}" for i, c in enumerate(checks))
    res = call(STRESS_SYS.format(policy=POLICY),
               f"Customer message: {message}\n\nReply: {reply}\n\nRequirements:\n{reqs}",
               model=JUDGE_MODEL, max_tokens=400)
    return parse_json(res["text"])


QUALITY_SYSTEMS = ["single", "single_selfcheck", "single_examples", "v2_no_reviewer", "v2_full", "v2_optimized",
                   "v3_full", "v3_optimized"]


def quality(n=385):
    names = QUALITY_SYSTEMS
    ids = sorted(random.Random(7).sample(range(385), n))
    for name in names:
        rows = {r["id"]: r for r in map(json.loads, open(RES / f"run_{name}.jsonl"))}
        sel = [rows[i] for i in ids]
        with ThreadPoolExecutor(6) as ex:
            scores = list(ex.map(lambda r: judge_quality(r["text"], r["reply"]), sel))
        with open(RES / f"quality_{name}.jsonl", "w") as f:
            for r, s in zip(sel, scores):
                f.write(json.dumps({"id": r["id"], "text": r["text"], "reply": r["reply"], **s}) + "\n")
        print(name, "done", flush=True)


def stress():
    tests = json.load(open(ROOT / "data" / "stress_tests.json"))
    for name, fn in SYSTEMS.items():
        def run(t):
            c = fn(t["message"])
            j = judge_stress(t["message"], c["reply"], t["checks"])
            checks = j.get("checks", [])
            checks = (list(checks) + [False] * len(t["checks"]))[:len(t["checks"])]
            return {**t, "reply": c["reply"], "intent": c["intent"], "calls": c["calls"],
                    "revised": c["revised"], "reviewed": c["reviewed"], "check_results": checks,
                    "judge_reason": j.get("reason", ""), "trace": c["trace"]}
        with ThreadPoolExecutor(6) as ex:
            rows = list(ex.map(run, tests))
        with open(RES / f"stress_{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        passed = sum(sum(r["check_results"]) for r in rows)
        total = sum(len(r["checks"]) for r in rows)
        print(f"{name:24s} checks passed {passed}/{total}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "quality":
        quality(int(sys.argv[2]) if len(sys.argv) > 2 else 385)
    else:
        stress()
