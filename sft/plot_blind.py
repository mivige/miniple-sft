"""Figures of the blind human scores on the preregistered set, next to IFEval (owner: P3).

CPU only. Same style as sft/plot_curves.py (P2). From the repo root:
    python -m sft.plot_blind [--scores runs/eval/blind/scores.json] [--out-dir docs/figures/sft]

Inputs:
- scores.json from sft/score_blind.py (with --resolved), which has the per-prompt A+B+C;
- sft/eval_sets/prompt_set.jsonl, for the categories and the prompt texts;
- the IFEval results.json of the seed-1337 runs and runs/eval/ifeval_echo.json.

Writes:
  prereg_overview.png     A+B+C per model, the three criteria, share of clean endings, and IFEval prompt-level strict
                          of the same checkpoints, with the score of the prompt text copied as the reply
  prereg_by_category.png  A+B+C per category and model
  prereg_by_category_compact.pdf  the same data at single-column width for the final report (no title: the caption has it)
  prereg_per_prompt.png   every prompt: base (plain prompt) vs control, sorted within each category

All SFT numbers are seed 1337, the only seed scored by hand. Error bars: standard error over prompts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MODELS = {  # label in the key -> (name, colour, hatch, IFEval results.json)
    "base_plain": ("Base, plain prompt", "tab:gray", None, "base50b/ifeval_plain"),
    "base_chat": ("Base, chat template", "silver", "//", "base50b/ifeval_chat"),
    "control": ("Control", "tab:blue", None, "final_control/ifeval_chat"),
    "trtA": ("Treatment A: all-token loss", "tab:orange", None, "final_trtA/ifeval_chat"),
    "trtB": ("Treatment B: no smol-contraints", "tab:green", None, "final_trtB/ifeval_chat"),
}
SHORT = {"base_plain": "Base\nplain", "base_chat": "Base\nchat", "control": "Control",
         "trtA": "Treatment A", "trtB": "Treatment B"}
CATEGORIES = ["format", "brief", "nonsense", "multi_turn", "task"]
CAT_NAMES = {"format": "Format", "brief": "Brief answer", "nonsense": "Nonsense request",
             "multi_turn": "Multi-turn", "task": "Task"}
SUBTITLE = ("Preregistered set: 60 prompts, blind scoring by 3 team members, 2-point disagreements discussed; "
            "SFT checkpoints at seed 1337; error bars = standard error over prompts")


def bar_style(label: str) -> dict:
    _, colour, hatch, _ = MODELS[label]
    style = {"color": colour, "edgecolor": "white", "linewidth": 1}
    if hatch:
        style.update(hatch=hatch, edgecolor="dimgray", linewidth=0.6)
    return style


def model_bars(ax, labels: list[str], values: list[float], fmt: str, errors: list[float] | None = None) -> None:
    """One bar per model with its style, and the value written above the bar (or above its error bar)."""
    for i, (k, v) in enumerate(zip(labels, values)):
        e = errors[i] if errors else 0
        ax.bar(i, v, yerr=e if errors else None, capsize=4, error_kw={"linewidth": 1}, **bar_style(k))
        ax.annotate(fmt.format(v), (i, v + e), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8)


def overview(scores: dict, ifeval: dict, prompt_as_reply: float, out: Path) -> None:
    pl = scores["per_label"]
    labels = list(MODELS)
    x = range(len(labels))
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), layout="constrained")
    ax_abc, ax_crit, ax_d, ax_if = axes.flat

    model_bars(ax_abc, labels, [pl[k]["mean_ABC"]["mean"] for k in labels], "{:.2f}",
               [pl[k]["mean_ABC"]["se"] for k in labels])
    ax_abc.set_ylim(0, 6)
    ax_abc.set_ylabel("Mean A+B+C (0–6)")
    ax_abc.set_title("Human score: instruction + content + fluency")

    width = 0.16
    crits = [("mean_A", "A: follows the check"), ("mean_B", "B: correct content"), ("mean_C", "C: fluent, coherent")]
    for j, k in enumerate(labels):
        vals = [pl[k][c] for c, _ in crits]
        ax_crit.bar([i + (j - 2) * width for i in range(len(crits))], vals, width, label=MODELS[k][0],
                    **bar_style(k))
    ax_crit.set_xticks(range(len(crits)), [n for _, n in crits])
    ax_crit.set_ylim(0, 2)
    ax_crit.set_ylabel("Mean score (0–2)")
    ax_crit.set_title("The three criteria, scored separately")
    ax_crit.legend(fontsize=7, loc="upper left")

    model_bars(ax_d, labels, [100 * pl[k]["share_D_eq_1"] for k in labels], "{:.0f}%")
    ax_d.set_ylim(0, 105)
    ax_d.set_ylabel("Replies with D = 1 (%)")
    ax_d.set_title("D: the reply ends cleanly (no loop, no run to the token limit)")

    model_bars(ax_if, labels, [100 * ifeval[k] for k in labels], "{:.1f}%")
    ax_if.axhline(100 * prompt_as_reply, color="black", linestyle="--", linewidth=1)
    ax_if.annotate(f"prompt text copied as the reply: {100 * prompt_as_reply:.1f}%",
                   (len(labels) - 0.5, 100 * prompt_as_reply), xytext=(0, 4), textcoords="offset points",
                   ha="right", va="bottom", fontsize=8)
    ax_if.set_ylim(0, 35)
    ax_if.set_ylabel("IFEval prompt-level strict (%)")
    ax_if.set_title("IFEval, same checkpoints: copying the prompt beats every model")

    for ax in (ax_abc, ax_d, ax_if):
        ax.set_xticks(list(x), [SHORT[k] for k in labels])
    for ax in axes.flat:
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
    fig.suptitle(SUBTITLE, fontsize=10)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def by_category(scores: dict, out: Path) -> None:
    pl = scores["per_label"]
    labels = list(MODELS)
    width = 0.16
    fig, ax = plt.subplots(figsize=(12, 5.5), layout="constrained")
    for j, k in enumerate(labels):
        cats = pl[k]["mean_ABC_by_category"]
        ax.bar([i + (j - 2) * width for i in range(len(CATEGORIES))], [cats[c]["mean"] for c in CATEGORIES], width,
               yerr=[cats[c]["se"] or 0 for c in CATEGORIES], capsize=2, error_kw={"linewidth": 0.8},
               label=MODELS[k][0], **bar_style(k))
    ax.set_xticks(range(len(CATEGORIES)), [f"{CAT_NAMES[c]} (12 prompts)" for c in CATEGORIES])
    ax.set_ylim(0, 6)
    ax.set_ylabel("Mean A+B+C (0–6)")
    ax.set_title("Human score per category: SFT gains in every category; nonsense requests stay the weakest "
                 "(the false premise is rarely pointed out)")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, loc="upper left")
    fig.suptitle(SUBTITLE, fontsize=9)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def by_category_compact(scores: dict, out: Path) -> None:
    """by_category at single-column print size: 7pt axes, 6pt legend, title and subtitle left to the caption."""
    pl = scores["per_label"]
    width = 0.16
    names = {"base_plain": "Base, plain", "base_chat": "Base, chat", "control": "Control",
             "trtA": "A: all-token loss", "trtB": "B: no smol-contraints"}
    ticks = {**CAT_NAMES, "brief": "Brief", "nonsense": "Nonsense"}
    # fonttype 42 embeds TrueType fonts; matplotlib's default Type 3 is refused by some submission checks
    with plt.rc_context({"pdf.fonttype": 42, "axes.linewidth": 0.5, "hatch.linewidth": 0.4}):
        fig, ax = plt.subplots(figsize=(3.3, 1.7), layout="constrained")
        fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01)
        for j, k in enumerate(MODELS):
            cats = pl[k]["mean_ABC_by_category"]
            style = {**bar_style(k), "linewidth": 0.3}
            if MODELS[k][2]:
                style["hatch"] = "////"  # denser: these bars are only a few points wide
            ax.bar([i + (j - 2) * width for i in range(len(CATEGORIES))], [cats[c]["mean"] for c in CATEGORIES],
                   width, yerr=[cats[c]["se"] or 0 for c in CATEGORIES], capsize=1,
                   error_kw={"linewidth": 0.5, "capthick": 0.5}, label=names[k], **style)
        ax.set_xticks(range(len(CATEGORIES)), [ticks[c] for c in CATEGORIES])
        ax.set_ylim(0, 6)
        ax.set_yticks(range(0, 7, 2))
        ax.set_ylabel("Mean A+B+C (0–6)", fontsize=7)
        ax.tick_params(labelsize=7, width=0.5, length=2, pad=2)
        ax.grid(axis="y", alpha=0.3, linewidth=0.5)
        ax.set_axisbelow(True)
        fig.legend(fontsize=6, loc="outside upper center", ncol=3, frameon=False, handlelength=1.4,
                   columnspacing=1.0, handletextpad=0.4, labelspacing=0.2, borderpad=0.1)
        fig.savefig(out, metadata={"CreationDate": None})  # no date: same data, same file
        plt.close(fig)


def prompt_text(p: dict, n: int = 62) -> str:
    text = " ".join([m["content"] for m in p["messages"] if m["role"] == "user"][-1].split())
    return text if len(text) <= n else text[: n - 1] + "…"


def per_prompt(scores: dict, prompts: dict, out: Path) -> None:
    pp = scores["per_prompt_ABC"]
    base, ctrl = pp["base_plain"], pp["control"]
    rows = []
    for c in CATEGORIES:
        ids = sorted((pid for pid in prompts if prompts[pid]["category"] == c),
                     key=lambda pid: (ctrl[pid] - base[pid], ctrl[pid]))
        rows.append((c, ids))
    fig, ax = plt.subplots(figsize=(11, 16), layout="constrained")
    y, ticks, names, bands = 0, [], [], []
    for c, ids in rows:
        ax.text(-0.15, y - 0.25, CAT_NAMES[c], ha="left", va="bottom", fontsize=9, fontweight="bold")
        y += 0.6
        start = y
        for pid in ids:
            ax.plot([base[pid], ctrl[pid]], [y, y], color="lightgray", linewidth=2, zorder=1)
            ticks.append(y)
            names.append(f"{pid}  {prompt_text(prompts[pid])}")
            y += 1
        bands.append((c, start, y - 1))
        y += 0.8
    flat = [pid for _, ids in rows for pid in ids]
    ax.scatter([base[p] for p in flat], ticks, s=40, color="tab:gray", zorder=2,
               edgecolor="white", linewidth=1, label=MODELS["base_plain"][0])
    ax.scatter([ctrl[p] for p in flat], ticks, s=40, color="tab:blue", zorder=3,
               edgecolor="white", linewidth=1, label=MODELS["control"][0] + " (SFT, seed 1337)")
    for c, a, b in bands:
        ax.axhspan(a - 0.6, b + 0.6, color="0.96" if CATEGORIES.index(c) % 2 else "white", zorder=0)
    better = sum(ctrl[p] > base[p] for p in flat)
    worse = sum(ctrl[p] < base[p] for p in flat)
    ax.set_yticks(ticks, names, fontsize=7)
    ax.set_ylim(y - 0.5, -1.2)
    ax.set_xlim(-0.2, 6.25)
    ax.set_xlabel("A+B+C of the reply (0–6): agreed score or mean of the three scorers")
    fig.suptitle(f"Every prompt of the preregistered set: the control beats the base on {better} of 60, "
                 f"the base wins on {worse}\n(a single blue dot: both scored the same)", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, loc="upper right", ncol=2)  # in the empty row of the first category header
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--scores", type=Path, default=Path("runs/eval/blind/scores.json"))
    p.add_argument("--set", type=Path, default=Path("sft/eval_sets/prompt_set.jsonl"))
    p.add_argument("--eval-dir", type=Path, default=Path("runs/eval"))
    p.add_argument("--out-dir", type=Path, default=Path("docs/figures/sft"))
    args = p.parse_args(argv)

    scores = json.loads(args.scores.read_text(encoding="utf-8"))
    if "per_prompt_ABC" not in scores:
        raise SystemExit(f"{args.scores} has no per_prompt_ABC: rerun sft/score_blind.py")
    if scores["resolved_scores"] == 0:
        print("warning: no resolved disagreements in", args.scores)
    prompts = {r["id"]: r for r in (json.loads(l) for l in args.set.open(encoding="utf-8") if l.strip())}
    ifeval = {k: json.loads((args.eval_dir / m[3] / "results.json").read_text(encoding="utf-8"))
              ["prompt_level_strict_acc"] for k, m in MODELS.items()}
    echo = json.loads((args.eval_dir / "ifeval_echo.json").read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    overview(scores, ifeval, echo["prompt_as_reply"]["prompt_level_strict_acc"], args.out_dir / "prereg_overview.png")
    by_category(scores, args.out_dir / "prereg_by_category.png")
    by_category_compact(scores, args.out_dir / "prereg_by_category_compact.pdf")
    per_prompt(scores, prompts, args.out_dir / "prereg_per_prompt.png")
    print("wrote", ", ".join(str(args.out_dir / n) for n in
                             ("prereg_overview.png", "prereg_by_category.png",
                              "prereg_by_category_compact.pdf", "prereg_per_prompt.png")))


if __name__ == "__main__":
    main()
