"""Run every system on the same Banking77 test sample and save the results.

Usage: python src/run_experiments.py [per_class] [systems...]
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from agents import SYSTEMS
from kb import INTENT_TO_DEPT

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
RES.mkdir(exist_ok=True)


def load_sample(per_class=5, seed=448):
    df = pd.read_csv(ROOT / "data" / "test.csv")
    s = (df.groupby("category").sample(per_class, random_state=seed)
           .sort_values(["category"], kind="stable").reset_index(drop=True))
    s["id"] = range(len(s))
    s["dept"] = s.category.map(INTENT_TO_DEPT)
    return s


def run_one(fn, row):
    for attempt in range(3):
        try:
            c = fn(row.text)
            break
        except Exception as e:  # network hiccup: retry, then record the failure
            err = repr(e)
    else:
        return {"id": int(row.id), "text": row.text, "gold": row.category, "error": err}
    return {
        "id": int(row.id), "text": row.text, "gold": row.category, "gold_dept": row.dept,
        "pred": c["intent"], "pred_dept": c.get("final_department"),
        "router_dept": c.get("department"), "router_conf": c.get("router_conf"),
        "spec_conf": c.get("spec_conf"),
        "calls": c["calls"], "in_tok": c["in_tok"], "out_tok": c["out_tok"],
        "latency": round(c["latency"], 3), "revised": c["revised"], "handoff": c["handoff"],
        "reviewed": c["reviewed"], "reply": c["reply"], "trace": c["trace"],
    }


def main():
    per_class = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    names = sys.argv[2:] or list(SYSTEMS)
    sample = load_sample(per_class)
    sample.to_csv(RES / "eval_sample.csv", index=False)
    for name in names:
        fn = SYSTEMS[name]
        with ThreadPoolExecutor(8) as ex:
            rows = list(ex.map(lambda r: run_one(fn, r), sample.itertuples()))
        with open(RES / f"run_{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        ok = [r for r in rows if "error" not in r]
        acc = sum(r["pred"] == r["gold"] for r in ok) / len(rows)
        print(f"{name:24s} n={len(rows)} errors={len(rows)-len(ok)} intent_acc={acc:.3f}", flush=True)


if __name__ == "__main__":
    main()
