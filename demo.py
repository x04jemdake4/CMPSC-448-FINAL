"""Live demo: chat with the final (v3) multi-agent support team and watch the hand-offs.

    export ANTHROPIC_API_KEY=...        (Windows: set ANTHROPIC_API_KEY=...)
    python demo.py              # multi-agent system
    python demo.py --compare    # also show the single-agent answer for each message

Type a customer message and press Enter. Commands: /reset (new conversation), /quit
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from agents import multi_agent_v2, single_agent  # noqa: E402

C = {"router": "\033[95m", "spec": "\033[94m", "review": "\033[93m", "final": "\033[92m",
     "dim": "\033[90m", "bold": "\033[1m", "end": "\033[0m"}


_shown = {"n": 0}


def show_step(case):
    # print every trace entry added since the last call (the two specialists finish together)
    for t in case["trace"][_shown["n"]:]:
        _print_step(t)
    _shown["n"] = len(case["trace"])


def _print_step(t):
    a, o = t["agent"], t["output"]
    if a == "Router":
        print(f"{C['router']}[Router]{C['end']} -> {o.get('department')} "
              f"{C['dim']}(backup: {o.get('backup_department')}, confidence: {o.get('confidence')}){C['end']}")
    elif a == "Reviewer":
        v = o.get("verdict")
        print(f"{C['review']}[Reviewer]{C['end']} {v}"
              + (f" {C['dim']}- {o.get('feedback')}{C['end']}" if v == "REVISE" else ""))
    else:
        fit = f" {C['dim']}(fit {o.get('fit')}/5){C['end']}" if "fit" in o else ""
        print(f"{C['spec']}[{a}]{C['end']} intent = {o.get('intent')}{fit}")


def main():
    compare = "--compare" in sys.argv
    history = []
    print(f"{C['bold']}Acme Bank multi-agent support demo{C['end']}  (/reset, /quit)\n")
    while True:
        try:
            msg = input(f"{C['bold']}Customer:{C['end']} ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not msg:
            continue
        _shown["n"] = 0
        if msg == "/quit":
            break
        if msg == "/reset":
            history = []
            print("(new conversation)\n")
            continue
        case = multi_agent_v2(msg, history=history, review_mode="compliance", on_step=show_step)
        print(f"{C['dim']}chosen: {case['final_department']} specialist{C['end']}")
        print(f"{C['final']}{C['bold']}Agent:{C['end']} {case['reply']}")
        print(f"{C['dim']}({case['calls']} LLM calls, {case['in_tok'] + case['out_tok']} tokens, "
              f"{case['latency']:.1f}s){C['end']}")
        if compare:
            s = single_agent(msg, history=history)
            print(f"{C['dim']}[Single agent baseline] intent = {s['intent']}\n{s['reply']}{C['end']}")
        print()
        history += [{"role": "customer", "text": msg}, {"role": "agent", "text": case["reply"]}]


if __name__ == "__main__":
    main()
