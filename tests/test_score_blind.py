"""CPU checks for sft/blind_sheet.py and sft/score_blind.py (no model, no GPU)."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sft import blind_sheet, score_blind  # noqa: E402


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


class BlindScoringTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.d = Path(self.tmp.name)
        prompts = [{"id": f"p{i}", "category": "format" if i < 2 else "brief", "check": "c",
                    "messages": [{"role": "user", "content": f"q{i} é"}]} for i in range(4)]
        write_jsonl(d / "set.jsonl", prompts)
        for lab in ("m1", "m2"):
            write_jsonl(d / f"{lab}.jsonl", [{"id": f"p{i}", "text": f"{lab} answer {i} ×",
                                              "stop_reason": "stop_token:32763"} for i in range(4)])
        blind_sheet.main(["--set", str(d / "set.jsonl"), "--gen", f"m1={d / 'm1.jsonl'}",
                          "--gen", f"m2={d / 'm2.jsonl'}", "--out-dir", str(d / "blind")])
        self.key = json.loads((d / "blind" / "key.json").read_text(encoding="utf-8"))
        with open(d / "blind" / "sheet.csv", encoding="utf-8-sig", newline="") as f:
            self.rows = list(csv.DictReader(f))

    def tearDown(self):
        self.tmp.cleanup()

    def fill(self, name, fn):
        """Write a filled copy of the sheet; fn(label, prompt_id) -> (A, B, C, D)."""
        path = self.d / "blind" / f"{name}.csv"
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(self.rows[0]))
            w.writeheader()
            for r in self.rows:
                k = self.key["items"][r["item"]]
                w.writerow({**r, **dict(zip("ABCD", map(str, fn(k["label"], k["prompt_id"]))))})
        return path

    def run_score(self, *extra):
        return score_blind.main(["--key", str(self.d / "blind" / "key.json"), *extra,
                                 "--out", str(self.d / "blind" / "scores.json")])

    def test_sheet_is_shuffled_blind_and_excel_readable(self):
        raw = (self.d / "blind" / "sheet.csv").read_bytes()
        self.assertTrue(raw.startswith(b"\xef\xbb\xbf"))  # BOM for Excel
        self.assertEqual(len(self.rows), 8)
        self.assertNotIn("label", self.rows[0])
        self.assertFalse(any("m1" in c or "m2" in c for c in self.rows[0] if c != "reply"))
        self.assertTrue(all(k["reply_sha256"] for k in self.key["items"].values()))

    def test_scores_agreement_and_labels(self):
        s1 = self.fill("s1", lambda lab, pid: (2, 2, 2, 1) if lab == "m1" else (0, 1, 1, 0))
        s2 = self.fill("s2", lambda lab, pid: (2, 2, 1, 1) if lab == "m1" else (1, 1, 1, 0))
        code = self.run_score("--sheet", f"s1={s1}", "--sheet", f"s2={s2}", "--compare", "m1:m2")
        self.assertEqual(code, 0)
        r = json.loads((self.d / "blind" / "scores.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(r["per_label"]["m1"]["mean_ABC"]["mean"], 5.5)
        self.assertAlmostEqual(r["per_label"]["m2"]["mean_ABC"]["mean"], 2.5)
        self.assertAlmostEqual(r["per_label"]["m1"]["share_A_eq_2"], 1.0)
        self.assertAlmostEqual(r["per_label"]["m2"]["share_D_eq_1"], 0.0)
        self.assertAlmostEqual(r["agreement"]["B"]["exact_agreement"], 1.0)
        self.assertAlmostEqual(r["agreement"]["B"]["quadratic_weighted_kappa"], 1.0)
        self.assertAlmostEqual(r["agreement"]["A"]["exact_agreement"], 0.5)
        self.assertEqual(r["comparisons"][0]["a_better"], 4)

    def test_two_point_disagreement_must_be_resolved(self):
        s1 = self.fill("s1", lambda lab, pid: (2, 2, 2, 1))
        s2 = self.fill("s2", lambda lab, pid: (0, 2, 2, 1) if (lab, pid) == ("m1", "p0") else (2, 2, 2, 1))
        self.assertEqual(self.run_score("--sheet", f"s1={s1}", "--sheet", f"s2={s2}"), 2)
        with open(self.d / "blind" / "to_discuss.csv", encoding="utf-8-sig", newline="") as f:
            todo = list(csv.DictReader(f))
        self.assertEqual(len(todo), 1)
        self.assertEqual(todo[0]["criterion"], "A")
        res = self.d / "blind" / "resolved.csv"
        res.write_text(f"item,criterion,score\n{todo[0]['item']},A,1\n", encoding="utf-8")
        self.assertEqual(self.run_score("--sheet", f"s1={s1}", "--sheet", f"s2={s2}", "--resolved", str(res)), 0)
        r = json.loads((self.d / "blind" / "scores.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(r["per_label"]["m1"]["mean_ABC"]["mean"], (5 + 6 * 3) / 4)
        self.assertAlmostEqual(r["per_label"]["m1"]["share_A_eq_2"], 0.75)

    def test_invalid_or_altered_sheets_are_rejected(self):
        bad = self.fill("bad", lambda lab, pid: (3, 2, 2, 1))
        ok = self.fill("ok", lambda lab, pid: (2, 2, 2, 1))
        with self.assertRaises(SystemExit):
            self.run_score("--sheet", f"a={bad}", "--sheet", f"b={ok}")
        rows = list(csv.DictReader(open(ok, encoding="utf-8-sig", newline="")))
        rows[0]["reply"], rows[1]["reply"] = rows[1]["reply"], rows[0]["reply"]
        with open(self.d / "blind" / "swapped.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        with self.assertRaises(SystemExit):
            self.run_score("--sheet", f"a={self.d / 'blind' / 'swapped.csv'}", "--sheet", f"b={ok}")
        with self.assertRaises(SystemExit):
            self.run_score("--sheet", f"a={ok}")

    def test_weighted_kappa_known_values(self):
        self.assertAlmostEqual(score_blind.weighted_kappa([0, 1, 2], [0, 1, 2], (0, 1, 2)), 1.0)
        self.assertAlmostEqual(score_blind.weighted_kappa([0, 2], [2, 0], (0, 1, 2)), -1.0)
        self.assertIsNone(score_blind.weighted_kappa([1, 1], [1, 1], (0, 1, 2)))


if __name__ == "__main__":
    unittest.main()
