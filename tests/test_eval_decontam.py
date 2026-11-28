"""CPU checks for sft/eval_decontam.py with the frozen match file (no lm_eval needed)."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sft.eval_decontam import Matcher

PROMPT_SET = ROOT / "sft" / "eval_sets" / "prompt_set.jsonl"


class DecontamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = Matcher()
        cls.rows = [json.loads(l) for l in PROMPT_SET.read_text(encoding="utf-8").splitlines() if l.strip()]

    def test_every_preregistered_message_matches_itself(self):
        for row in self.rows:
            for j, msg in enumerate(row["messages"]):
                hits = self.m.hits([{"role": "user", "content": msg["content"]}])
                self.assertIn(f"prompt_set:{row['id']}:{j}", hits, msg["content"])

    def test_short_text_matches_inside_a_longer_message_but_not_partial_words(self):
        text = "Sure. What is the capital of France? Answer in one short sentence. Thanks"
        self.assertIn("prompt_set:brief-01:0", self.m.hits([{"role": "user", "content": text}]))
        self.assertEqual(self.m.hits([{"role": "user", "content": "What is the capital of Franceland?"}]), [])

    def test_instruction_templates_alone_do_not_match(self):
        templ = ("Your entire response should be in English, and in all lowercase letters. "
                 "No capital letters are allowed. At the end of your response, please explicitly "
                 "add a postscript starting with P.S.")
        self.assertEqual(self.m.hits([{"role": "user", "content": "Tell me about dogs. " + templ}]), [])

    def test_ifeval_task_content_matches(self):
        subset = json.loads((ROOT / "sft" / "eval_sets" / "ifeval_subset.json").read_text(encoding="utf-8"))
        names = {n for n in self.m.grams.values() if n.startswith("ifeval:")}
        self.assertGreater(len(names), 0.9 * subset["prompts_kept"])


if __name__ == "__main__":
    unittest.main()
