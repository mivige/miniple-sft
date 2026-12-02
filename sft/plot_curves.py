"""Training and dev loss curves of the SFT runs, from runs/<name>/metrics.jsonl (owner: P2).

CPU only, no GPU and no model needed. From the repo root:
    python -m sft.plot_curves [--runs-dir runs] [--out-dir runs/plots]

Writes, for the runs that exist (missing ones are listed and skipped):
  finals.png          train loss and dev assistant-token loss vs non-padding input tokens,
                      3 arms x 3 seeds + the LR 0.1x probe
  pilots_lr.png       dev loss vs input tokens of the 150k LR-grid pilots
  pilots_epochs.png   dev loss vs input tokens of the 100k epoch pilots
  dev_points.csv      every dev evaluation of every plotted run (run, step, tag, tokens, loss)

Treatment A's train loss is an all-token loss, a different quantity from the
assistant-token train loss of the other arms, so it gets its own panel. Dev loss
is the assistant-token loss for every run and shares one axis.
If a run was resumed, records of replayed updates are logged twice: the last
record per step is kept, so each step appears once.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ARMS = {  # run-name prefix -> (label, colour)
    "final_control": ("Control", "tab:blue"),
    "final_trtA_allloss": ("Treatment A: all-token loss", "tab:orange"),
    "final_trtB_nosmolc": ("Treatment B: no smol-contraints", "tab:green"),
}
SEEDS = {1337: ("", "-"), 1338: ("_seed1338", "--"), 1339: ("_seed1339", ":")}
PROBE = "final_control_lr0.1x"
LR_PILOTS = ["pilot150k_lr0.03x", "pilot150k_lr0.1x", "pilot150k_lr0.3x", "pilot150k_lr0.6x", "pilot150k_lr1x"]
EPOCH_PILOTS = ["pilot100k_ep1", "pilot100k_ep2", "pilot100k_ep1_lr0.3x", "pilot100k_ep2_lr0.3x"]
EPOCH_LABELS = {"pilot100k_ep1": "LR 0.1×, 1 epoch", "pilot100k_ep2": "LR 0.1×, 2 epochs",
                "pilot100k_ep1_lr0.3x": "LR 0.3×, 1 epoch", "pilot100k_ep2_lr0.3x": "LR 0.3×, 2 epochs"}


def load_run(run_dir: Path) -> dict | None:
    """Train and dev records of one run, one record per step (the last one if replayed)."""
    path = run_dir / "metrics.jsonl"
    if not path.exists():
        return None
    train, dev = {}, {}
    for line in path.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:  # a line being written by a running job
            continue
        if r.get("event") == "train":
            train[r["step"]] = r
        elif r.get("event") == "dev":
            dev[(r["step"], r.get("tag"))] = r
    return {"name": run_dir.name,
            "train": [train[s] for s in sorted(train)],
            "dev": sorted(dev.values(), key=lambda r: (r["step"], r["input_tokens"]))}


def full_windows(train: list[dict]) -> list[dict]:
    """Drop the last train record when its logging window is shorter than the others.

    The last update of an epoch takes the leftover conversations, so a final record
    covering only that update is a noisy single-update loss, not a 10-update mean."""
    if len(train) < 3:
        return train
    gaps = [b["step"] - a["step"] for a, b in zip(train, train[1:])]
    usual = max(set(gaps), key=gaps.count)
    return train[:-1] if gaps[-1] < usual else train


def tokens_m(records: list[dict], key: str) -> list[float]:
    return [r[key] / 1e6 for r in records]


def plot_dev(ax, run: dict, **style) -> None:
    ax.plot(tokens_m(run["dev"], "input_tokens"), [r["dev_loss"] for r in run["dev"]],
            marker=".", markersize=4, linewidth=1, **style)


def finals_figure(runs: dict, out: Path) -> bool:
    fig, (ax_tr, ax_a, ax_dev) = plt.subplots(1, 3, figsize=(18, 5), layout="constrained")
    plotted = False
    for prefix, (label, colour) in ARMS.items():
        for seed, (suffix, ls) in SEEDS.items():
            run = runs.get(prefix + suffix)
            if run is None:
                continue
            plotted = True
            name = f"{label}, seed {seed}"
            ax = ax_a if prefix == "final_trtA_allloss" else ax_tr
            tr = full_windows(run["train"])
            ax.plot(tokens_m(tr, "cum_input_tokens"), [r["train_loss"] for r in tr],
                    color=colour, linestyle=ls, linewidth=0.7, alpha=0.8, label=name)
            plot_dev(ax_dev, run, color=colour, linestyle=ls, label=name)
    probe = runs.get(PROBE)
    if probe is not None:
        plotted = True
        tr = full_windows(probe["train"])
        ax_tr.plot(tokens_m(tr, "cum_input_tokens"), [r["train_loss"] for r in tr],
                   color="tab:gray", linewidth=0.7, alpha=0.8, label="Control at LR 0.1× (probe), seed 1337")
        plot_dev(ax_dev, probe, color="tab:gray", label="Control at LR 0.1× (probe), seed 1337")
    if not plotted:
        plt.close(fig)
        return False
    ax_tr.set_title("Train loss, assistant tokens (control, B, probe)")
    ax_a.set_title("Train loss, all tokens (treatment A only: a different quantity)")
    ax_dev.set_title("Dev assistant-token loss (all 2,000 dev conversations)")
    for ax in (ax_tr, ax_a, ax_dev):
        ax.set_xlabel("Non-padding input tokens (millions)")
        ax.set_ylabel("Cross-entropy (nats)")
        ax.grid(alpha=0.3)
        if ax.lines:
            ax.legend(fontsize=7)
    fig.suptitle("Final SFT runs: LR 0.3× unless noted, 1 epoch; train loss = mean over each 10-update logging "
                 "window (last, shorter window omitted); LR decays to 0 over the last 30% of updates")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return True


def dev_figure(runs: dict, names: list[str], labels: dict, title: str, out: Path) -> bool:
    present = [n for n in names if n in runs]
    if not present:
        return False
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for name in present:
        plot_dev(ax, runs[name], label=labels.get(name, name))
    ax.set_xlabel("Non-padding input tokens (millions)")
    ax.set_ylabel("Dev assistant-token loss (nats)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return True


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--out-dir", type=Path, default=Path("runs/plots"))
    args = p.parse_args(argv)

    wanted = [prefix + suffix for prefix in ARMS for suffix, _ in SEEDS.values()]
    wanted += [PROBE] + LR_PILOTS + EPOCH_PILOTS
    runs, missing = {}, []
    for name in wanted:
        run = load_run(args.runs_dir / name)
        if run is None or not run["dev"]:
            missing.append(name)
        else:
            runs[name] = run
    if missing:
        print("skipped (no metrics.jsonl or no dev evaluation):", ", ".join(missing))
    if not runs:
        raise SystemExit(f"no run with metrics found under {args.runs_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    if finals_figure(runs, args.out_dir / "finals.png"):
        written.append("finals.png")
    lr_labels = {n: "LR " + n.split("_lr")[1].replace("x", "×") for n in LR_PILOTS}
    if dev_figure(runs, LR_PILOTS, lr_labels, "LR pilots: 150k conversations × 1 epoch, seed 1337",
                  args.out_dir / "pilots_lr.png"):
        written.append("pilots_lr.png")
    if dev_figure(runs, EPOCH_PILOTS, EPOCH_LABELS, "Epoch pilots: 100k conversations, seed 1337",
                  args.out_dir / "pilots_epochs.png"):
        written.append("pilots_epochs.png")

    with (args.out_dir / "dev_points.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "step", "tag", "input_tokens", "loss_tokens", "dev_loss", "dev_loss_tokens"])
        for name, run in runs.items():
            for r in run["dev"]:
                w.writerow([name, r["step"], r.get("tag"), r["input_tokens"], r["loss_tokens"],
                            f"{r['dev_loss']:.6f}", r["dev_loss_tokens"]])
    written.append("dev_points.csv")
    for name, run in runs.items():
        last = run["dev"][-1]
        print(f"{name}: {len(run['train'])} train records, {len(run['dev'])} dev evals, "
              f"final dev {last['dev_loss']:.5f} at {last['input_tokens']:,} input tokens")
    print("wrote", ", ".join(str(args.out_dir / n) for n in written))


if __name__ == "__main__":
    main()
