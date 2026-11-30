"""CPU check for sft/plot_curves.py (owner: P2): replayed steps counted once, files written."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sft import plot_curves  # noqa: E402


def write_run(path: Path, replay: bool) -> None:
    path.mkdir(parents=True)
    recs = [{"event": "dev", "step": 0, "tag": "start", "dev_loss": 2.0, "dev_loss_tokens": 10,
             "input_tokens": 0, "loss_tokens": 0}]
    for step in (10, 20, 30):
        recs.append({"event": "train", "step": step, "train_loss": 3.0 - step / 100,
                     "cum_input_tokens": step * 100})
    if replay:  # resumed from step 10: steps 20 and 30 logged again with new values
        recs.append({"event": "replay", "from_step": 10, "to_step": 30})
        for step in (20, 30):
            recs.append({"event": "train", "step": step, "train_loss": 1.0, "cum_input_tokens": step * 100})
    recs.append({"event": "dev", "step": 30, "tag": "epoch_end_0", "dev_loss": 1.5, "dev_loss_tokens": 10,
                 "input_tokens": 3000, "loss_tokens": 1500})
    (path / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs) + '{"event": "tr')


class PlotCurves(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.runs = Path(self.tmp.name) / "runs"

    def tearDown(self):
        self.tmp.cleanup()

    def test_replayed_steps_once_and_partial_line_ignored(self):
        write_run(self.runs / "final_control", replay=True)
        run = plot_curves.load_run(self.runs / "final_control")
        self.assertEqual([r["step"] for r in run["train"]], [10, 20, 30])
        self.assertEqual([r["train_loss"] for r in run["train"]], [2.9, 1.0, 1.0])  # last record wins
        self.assertEqual([r["tag"] for r in run["dev"]], ["start", "epoch_end_0"])

    def test_short_last_window_dropped(self):
        train = [{"step": s} for s in (10, 20, 30, 31)]
        self.assertEqual([r["step"] for r in plot_curves.full_windows(train)], [10, 20, 30])
        self.assertEqual(len(plot_curves.full_windows(train[:3])), 3)

    def test_writes_figures_and_csv(self):
        for name in ("final_control", "final_trtA_allloss_seed1338", "pilot150k_lr0.3x", "pilot100k_ep1"):
            write_run(self.runs / name, replay=False)
        out = Path(self.tmp.name) / "plots"
        plot_curves.main(["--runs-dir", str(self.runs), "--out-dir", str(out)])
        for name in ("finals.png", "pilots_lr.png", "pilots_epochs.png", "dev_points.csv"):
            self.assertTrue((out / name).stat().st_size > 0, name)
        rows = list(csv.DictReader((out / "dev_points.csv").open()))
        self.assertEqual(len(rows), 8)  # 4 runs x 2 dev evaluations
        self.assertEqual(rows[-1]["dev_loss"], "1.500000")

    def test_no_runs_fails(self):
        with self.assertRaises(SystemExit):
            plot_curves.main(["--runs-dir", str(self.runs), "--out-dir", str(Path(self.tmp.name) / "p")])


if __name__ == "__main__":
    unittest.main()
