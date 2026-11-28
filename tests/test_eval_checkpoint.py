"""CPU checks for sft/eval_checkpoint.py (no model, no GPU)."""
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sft.eval_checkpoint import main, reply_stats  # noqa: E402


class EvalCheckpointTests(unittest.TestCase):
    def test_reply_stats(self):
        rows = [{"text": "a\nb\n", "new_tokens": 10, "stop_reason": "stop_token:32763"},
                {"text": "x\n\nx\nx\n x \nx\n", "new_tokens": 30, "stop_reason": "max_new_tokens"},
                {"text": "x\nx\nx\nx\n", "new_tokens": 20, "stop_reason": "max_new_tokens"}]
        s = reply_stats(rows)
        self.assertEqual(s["stop_reasons"], {"max_new_tokens": 2, "stop_token:32763": 1})
        self.assertEqual(s["new_tokens_median"], 20)
        self.assertEqual(s["replies_with_line_repeated_5x"], 1)  # 5 x (whitespace stripped) vs only 4

    def test_wrong_sha256_stops_before_any_step(self):
        with tempfile.TemporaryDirectory() as d:
            ck = Path(d) / "fake.pt"
            ck.write_bytes(b"not a checkpoint")
            with self.assertRaises(SystemExit) as cm:
                main(["--checkpoint", str(ck), "--expected-sha256", "0" * 64, "--out-dir", str(Path(d) / "out")])
            self.assertIn("SHA256", str(cm.exception))
            self.assertFalse((Path(d) / "out").exists())


if __name__ == "__main__":
    unittest.main()
