"""CPU-only checks for sft/prepare_sft_data.py rules (no dataset download)."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sft.prepare_sft_data as p  # noqa: E402

U = lambda c: {"role": "user", "content": c}            # noqa: E731
A = lambda c: {"role": "assistant", "content": c}       # noqa: E731
S = lambda c: {"role": "system", "content": c}          # noqa: E731
LONG = "the quick brown fox jumps over the lazy dog near the river bank on a sunny day in spring"


class Normalization(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(p.normalize("Hello,  WORLD!! ＡＢＣ"), "hello world abc")   # NFKC: full-width letters

    def test_prompt_key_includes_system_and_ignores_formatting(self):
        base = [U("Rewrite this text."), A("x")]
        self.assertEqual(p.prompt_key(base), p.prompt_key([U("rewrite   THIS text"), A("different answer")]))
        self.assertNotEqual(p.prompt_key([S("Be formal.")] + base), p.prompt_key([S("Be concise.")] + base))


class QualityRules(unittest.TestCase):
    def test_f1_only_on_summarize_20k(self):
        cut = [S("Summarize."), U("Long text."), A("The report says that the staffer was calling")]
        ok = [S("Summarize."), U("Long text."), A("The report says the staffer called.")]
        self.assertEqual(p.quality_rule(cut, "smol-summarize-20k"), "F1_summary_truncated")
        self.assertIsNone(p.quality_rule(ok, "smol-summarize-20k"))
        self.assertIsNone(p.quality_rule(cut, "openhermes-50k"))

    def test_f2_non_english(self):
        self.assertEqual(p.quality_rule([U("Translate."), A("これは日本語の文章です。とても長い答えです。")], "x"),
                         "F2_non_english")
        self.assertIsNone(p.quality_rule([U("Hi"), A("This is a normal English answer for you.")], "x"))

    def test_f4_repeated_reply(self):
        conv = [U("a"), A("Password"), U("b"), A("Password"), U("c"), A("Password")]
        self.assertEqual(p.quality_rule(conv, "x"), "F4_repeated_reply")
        self.assertIsNone(p.quality_rule(conv[:4], "x"))

    def test_rule_order_structure_first(self):
        rule, *_ = p.check_rules([U("a"), A("b"), U("c")], "x")
        self.assertEqual(rule, "ends_with_user")


class BenchmarkOverlap(unittest.TestCase):
    def test_13_gram_hit_in_any_role(self):
        fake = {"arc_easy": p.ngram_hashes(LONG), "gsm8k_train": set()}
        with patch.dict(p._BENCH_CACHE, fake, clear=True):
            self.assertEqual(p.benchmark_hits([U("Question: " + LONG), A("ok")]), ["arc_easy"])
            self.assertEqual(p.benchmark_hits([U("hi"), A(LONG.upper() + "!")]), ["arc_easy"])
            self.assertEqual(p.benchmark_hits([U("the quick brown fox"), A("ok")]), [])   # < 13 words


class NearDuplicates(unittest.TestCase):
    def test_system_excluded_and_empty_text_safe(self):
        conv = [U(LONG), A("x")]
        self.assertTrue(np.array_equal(p.user_shingles(conv), p.user_shingles([S("persona")] + conv)))
        self.assertEqual(len(p.minhash(p.user_shingles([U("  !!  "), A("x")]))), p.NUM_PERM)

    def test_minhash_estimates_jaccard(self):
        a, b = p.user_shingles([U(LONG)]), p.user_shingles([U(LONG + " again")])
        true = len(set(a) & set(b)) / len(set(a) | set(b))
        est = (p.minhash(a) == p.minhash(b)).mean()
        self.assertLess(abs(est - true), 0.15)

    def test_clusters(self):
        texts = [LONG, LONG + " again", "completely different words about cooking pasta with salt and water today",
                 LONG]
        sig = np.stack([p.minhash(p.user_shingles([U(t)])) for t in texts])
        roots = p.cluster_signatures(sig)
        self.assertEqual(roots[0], roots[3])          # identical
        self.assertEqual(roots[0], roots[1])          # near duplicate
        self.assertNotEqual(roots[0], roots[2])       # unrelated


class Split(unittest.TestCase):
    def test_sizes_clusters_and_determinism(self):
        def make():
            rows = [{"cluster": i} for i in range(50)]                   # 50 singletons
            rows += [{"cluster": 100} for _ in range(10)]                # one big cluster
            rows += [{"cluster": 200}, {"cluster": 200}]                 # one pair
            return rows
        with patch.object(p, "DEV_SIZE", 5), patch.object(p, "TEST_SIZE", 5):
            first, second = make(), make()
            p.assign_splits(first)
            p.assign_splits(second)
        self.assertEqual([r["out_split"] for r in first], [r["out_split"] for r in second])
        self.assertEqual(sum(r["out_split"] == "dev" for r in first), 5)
        self.assertEqual(sum(r["out_split"] == "test" for r in first), 5)
        self.assertTrue(all(r["out_split"] == "train" for r in first if r["cluster"] == 100))
        self.assertEqual(len({r["out_split"] for r in first if r["cluster"] == 200}), 1)


if __name__ == "__main__":
    unittest.main()
