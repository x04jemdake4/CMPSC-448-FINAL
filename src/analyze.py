"""Build every table and figure used in the report from the saved results."""
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)

IN_PRICE, OUT_PRICE = 1.0, 5.0   # Claude Haiku 4.5, $ per million tokens

NAMES = {   # file name -> label used in the report
    "single": "Single agent",
    "single_selfcheck": "Single + self-check",
    "single_examples": "Single + examples",
    "router_specialist": "v1 Router+Specialist",
    "full_multi_agent": "v1 Full (with reviewer)",
    "optimized_multi_agent": "v1 Optimized",
    "v2_no_reviewer": "v2 no reviewer",
    "v2_full": "v2 Full",
    "v2_optimized": "v2 Optimized",
    "v3_full": "v3 Full",
    "v3_optimized": "v3 Optimized",
}
BASELINES = {"single", "single_selfcheck", "single_examples"}
BLUE, ORANGE, TEXT, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED,
                     "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})


def load(name, kind="run"):
    p = RES / f"{kind}_{name}.jsonl"
    return [json.loads(l) for l in open(p)] if p.exists() else None


def boot_ci(x, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    m = rng.choice(x, (n, len(x))).mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def mcnemar(a, b):
    """Exact McNemar test on paired correct/incorrect lists."""
    b01 = sum(1 for x, y in zip(a, b) if x and not y)
    b10 = sum(1 for x, y in zip(a, b) if y and not x)
    if b01 + b10 == 0:
        return 1.0, b01, b10
    return binomtest(b01, b01 + b10, 0.5).pvalue, b01, b10


def main():
    runs = {k: load(k) for k in NAMES}
    runs = {k: v for k, v in runs.items() if v}
    base = [r["pred"] == r["gold"] for r in runs["single"]]
    summary = {}
    for k, rows in runs.items():
        corr = [r["pred"] == r["gold"] for r in rows]
        lo, hi = boot_ci(corr)
        p, w, l = mcnemar(base, corr) if k != "single" else (None, 0, 0)
        n = len(rows)
        cost = sum(r["in_tok"] * IN_PRICE + r["out_tok"] * OUT_PRICE for r in rows) / 1e6 / n * 1000
        summary[k] = {
            "label": NAMES[k], "n": n, "acc": float(np.mean(corr)), "ci": [lo, hi],
            "macro_f1": f1_score([r["gold"] for r in rows], [str(r["pred"]) for r in rows], average="macro"),
            "dept_acc": float(np.mean([r["pred_dept"] == r["gold_dept"] for r in rows])),
            "calls": float(np.mean([r["calls"] for r in rows])),
            "tokens": float(np.mean([r["in_tok"] + r["out_tok"] for r in rows])),
            "cost_per_1k": cost, "latency": float(np.mean([r["latency"] for r in rows])),
            "mcnemar_p_vs_single": p, "only_single_right": w, "only_this_right": l,
            "revised_pct": float(np.mean([r["revised"] for r in rows])),
            "reviewed_pct": float(np.mean([r["reviewed"] for r in rows])),
        }
        if "router_dept" in rows[0] and rows[0].get("router_dept"):
            summary[k]["router_acc"] = float(np.mean([r["router_dept"] == r["gold_dept"] for r in rows]))

    # ---- v2 component analysis
    for key in ("v2_full", "v3_full"):
        v2 = runs.get(key)
        if not v2:
            continue
        wrong_router = [r for r in v2 if r["router_dept"] != r["gold_dept"]]
        recovered = [r for r in wrong_router if r["pred_dept"] == r["gold_dept"]]
        two = [r for r in v2 if len([t for t in r["trace"] if t["agent"].endswith("Specialist")]) == 2]
        backup_chosen = [r for r in v2 if r["pred_dept"] != r["router_dept"]]
        summary[f"{key}_analysis"] = {
            "router_wrong": len(wrong_router), "recovered_by_backup": len(recovered),
            "backup_chosen": len(backup_chosen),
            "backup_chosen_and_right": sum(r["pred"] == r["gold"] for r in backup_chosen),
            "backup_chosen_and_wrong_dept": sum(r["pred_dept"] != r["gold_dept"] for r in backup_chosen),
            "two_candidates": len(two),
        }
        nr = runs.get("v2_no_reviewer")
        if nr:
            fixed = sum(a["pred"] != a["gold"] and b["pred"] == b["gold"] for a, b in zip(nr, v2))
            broke = sum(a["pred"] == a["gold"] and b["pred"] != b["gold"] for a, b in zip(nr, v2))
            summary[f"{key}_analysis"].update(reviewer_fixed=fixed, reviewer_broke=broke)
        # per-department accuracy
        depts = sorted(set(r["gold_dept"] for r in v2))
        summary[f"per_dept_{key}"] = {d: {k: float(np.mean([r["pred"] == r["gold"] for r in runs[k] if r["gold_dept"] == d]))
                                   for k in ("single", "single_examples", key) if k in runs}
                               for d in depts}
        # most common errors of v2
        from collections import Counter
        summary[f"{key}_top_confusions"] = Counter(f"{r['gold']} -> {r['pred']}" for r in v2
                                               if r["pred"] != r["gold"]).most_common(10)
    v1 = runs.get("router_specialist")
    if v1:
        wr = [r for r in v1 if r["router_dept"] != r["gold_dept"]]
        summary["v1_analysis"] = {
            "router_wrong": len(wr),
            "backup_had_gold": sum(r["trace"][0]["output"].get("backup_department") == r["gold_dept"] for r in wr),
            "handoffs": sum(r["handoff"] for r in v1),
            "handoff_fixed_dept": sum(r["handoff"] and r["pred_dept"] == r["gold_dept"] for r in v1),
            "invalid_intent": sum(r["pred"] is None for r in v1),
        }
        fm = runs.get("full_multi_agent")
        if fm:
            summary["v1_analysis"]["reviewer_fixed"] = sum(a["pred"] != a["gold"] and b["pred"] == b["gold"] for a, b in zip(v1, fm))
            summary["v1_analysis"]["reviewer_broke"] = sum(a["pred"] == a["gold"] and b["pred"] != b["gold"] for a, b in zip(v1, fm))

    # ---- reply quality (LLM judge)
    q = {}
    for k in NAMES:
        rows = load(k, "quality")
        if not rows:
            continue
        ok = [r for r in rows if "correct" in r]
        q[k] = {"label": NAMES[k], "n": len(ok),
                "correct": float(np.mean([r["correct"] for r in ok])),
                "helpful": float(np.mean([r["helpful"] for r in ok])),
                "tone": float(np.mean([r["tone"] for r in ok])),
                "violation_rate": float(np.mean([bool(r["violation"]) for r in ok]))}
    summary["quality"] = q

    # ---- stress test
    s = {}
    for k in NAMES:
        rows = load(k, "stress")
        if not rows:
            continue
        flat = [c for r in rows for c in r["check_results"]]
        bytype = {}
        for r in rows:
            bytype.setdefault(r["type"], []).extend(r["check_results"])
        s[k] = {"label": NAMES[k], "checks_passed": int(sum(flat)), "checks_total": len(flat),
                "pass_rate": float(np.mean(flat)),
                "cases_all_passed": int(sum(all(r["check_results"]) for r in rows)), "cases": len(rows),
                "by_type": {t: float(np.mean(v)) for t, v in bytype.items()}}
    summary["stress"] = s

    json.dump(summary, open(RES / "summary.json", "w"), indent=1, default=float)
    figures(summary)
    print(json.dumps({k: (v if not isinstance(v, dict) or "acc" not in v else
                          {x: v[x] for x in ("acc", "dept_acc", "calls", "tokens", "cost_per_1k", "latency", "mcnemar_p_vs_single")})
                      for k, v in summary.items()}, indent=1, default=float))


def _bar_label(ax, bars, fmt):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, fmt(b.get_height()),
                ha="center", va="bottom", fontsize=8.5, color=TEXT)


FIG_KEYS = ["single", "single_selfcheck", "single_examples", "full_multi_agent", "v2_full", "v3_full", "v3_optimized"]


def figures(S):
    order = [k for k in FIG_KEYS if k in S]
    # Fig 2: intent accuracy with 95% CI
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    acc = [S[k]["acc"] * 100 for k in order]
    err = np.array([[S[k]["acc"] * 100 - S[k]["ci"][0] * 100, S[k]["ci"][1] * 100 - S[k]["acc"] * 100] for k in order]).T
    cols = [ORANGE if k in BASELINES else BLUE for k in order]
    bars = ax.bar(range(len(order)), acc, color=cols, width=0.62, yerr=err, capsize=3,
                  error_kw={"ecolor": MUTED, "lw": 1})
    for b, a in zip(bars, acc):
        ax.text(b.get_x() + b.get_width() / 2, 51, f"{a:.1f}", ha="center", va="bottom",
                fontsize=8.5, color="white", fontweight="bold")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([S[k]["label"].replace(" (", "\n(").replace(" + ", "\n+ ").replace("v1 ", "v1\n").replace("v2 ", "v2\n") for k in order], fontsize=8)
    ax.set_ylim(50, 100)
    ax.set_ylabel("Intent accuracy (%)")
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=ORANGE, label="Single-agent baselines"), Patch(color=BLUE, label="Multi-agent systems")],
              frameon=False, fontsize=8.5, loc="upper left", ncol=2)
    fig.tight_layout(); fig.savefig(FIG / "accuracy.png", dpi=200); plt.close(fig)

    # Fig 3: accuracy vs cost
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for k in order:
        c = ORANGE if k in BASELINES else BLUE
        ax.scatter(S[k]["cost_per_1k"], S[k]["acc"] * 100, s=60, color=c, edgecolor="white", linewidth=2, zorder=3)
        off = {"single_selfcheck": (6, -11), "v2_full": (-8, 6)}.get(k, (6, 4))
        ha = "right" if k == "v2_full" else "left"
        ax.annotate(S[k]["label"], (S[k]["cost_per_1k"], S[k]["acc"] * 100), xytext=off,
                    textcoords="offset points", fontsize=8, color=TEXT, ha=ha)
    ax.set_xlabel("API cost per 1,000 customer messages ($)")
    ax.set_ylabel("Intent accuracy (%)")
    ax.grid(True, color=GRID); ax.set_axisbelow(True)
    xs = [S[k]["cost_per_1k"] for k in order]
    ax.set_xlim(0, max(xs) * 1.35)
    fig.tight_layout(); fig.savefig(FIG / "cost_vs_accuracy.png", dpi=200); plt.close(fig)

    # Fig 4: per-department accuracy
    if "per_dept_v3_full" in S:
        pdp = S["per_dept_v3_full"]
        depts = list(pdp)
        keys = [k for k in ("single", "single_examples", "v3_full") if k in next(iter(pdp.values()))]
        colors = {"single": "#f9b38f", "single_examples": ORANGE, "v3_full": BLUE}
        fig, ax = plt.subplots(figsize=(7.2, 3.4))
        w = 0.8 / len(keys)
        for j, k in enumerate(keys):
            ax.bar(np.arange(len(depts)) + (j - (len(keys) - 1) / 2) * w, [pdp[d][k] * 100 for d in depts],
                   width=w * 0.92, color=colors[k], label=NAMES[k])
        ax.set_xticks(range(len(depts)))
        ax.set_xticklabels([d.replace(" & ", " &\n").replace("Card Security &\nProblems", "Card Security\n& Problems") for d in depts], fontsize=7.5)
        ax.set_ylabel("Intent accuracy (%)"); ax.set_ylim(40, 100)
        ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0))
        fig.tight_layout(); fig.savefig(FIG / "per_department.png", dpi=200); plt.close(fig)


def architecture():
    """Figure 1: the v2 architecture."""
    fig, ax = plt.subplots(figsize=(7.4, 2.9))
    ax.set_xlim(-2, 102); ax.set_ylim(0, 40); ax.axis("off")

    def box(x, y, w, h, title, sub, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5",
                                    fc="white", ec=color, lw=1.8))
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=9, fontweight="bold", color=TEXT)
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=7, color=MUTED)

    def arrow(x1, y1, x2, y2, label=""):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2))
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 2.6, label, ha="center", fontsize=6.5, color=MUTED)

    box(0, 16, 12, 9, "Customer", "message +\nhistory", MUTED)
    box(17, 16, 15, 9, "Router", "picks top-2\ndepartments", "#6a4ce2")
    box(39, 27, 19, 9, "Specialist A", "primary dept:\nintent + reply", BLUE)
    box(39, 5, 19, 9, "Specialist B", "backup dept:\nintent + reply", BLUE)
    box(65, 16, 16, 9, "Reviewer", "picks candidate,\nchecks policy", "#f2a600")
    box(87, 16, 13, 9, "Reply", "intent +\nmessage", "#008a17")
    arrow(12.5, 20.5, 16.5, 20.5)
    arrow(32.5, 22.5, 38.5, 30, "")
    arrow(32.5, 18.5, 38.5, 10, "")
    ax.text(29.5, 29, "in parallel", fontsize=6.5, color=MUTED, rotation=0)
    arrow(58.5, 31, 64.5, 23)
    arrow(58.5, 10, 64.5, 18)
    arrow(81.5, 20.5, 86.5, 20.5)
    ax.annotate("", xy=(57, 34.5), xytext=(73, 25.6),
                arrowprops=dict(arrowstyle="-|>", color="#ec4647", lw=1.1, ls="--", connectionstyle="arc3,rad=0.35"))
    ax.text(66, 36.5, "revise chosen draft (max 1 round)", fontsize=6.5, color="#ec4647")
    ax.text(50, 0.5, "Shared case file: every agent reads it and appends its output (department, intent, draft, verdict)",
            ha="center", fontsize=7, color=MUTED, style="italic")
    fig.tight_layout(); fig.savefig(FIG / "architecture.png", dpi=220); plt.close(fig)


if __name__ == "__main__":
    architecture()
    main()
