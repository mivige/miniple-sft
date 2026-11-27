"""CPU-only checks for sft/chat_template.py: role boundaries, loss mask, shift, sanitization."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sft.chat_template import _load_tokenizer, render

BOS, US, UE, AS, AE = "<|bos|>", "<|user_start|>", "<|user_end|>", "<|assistant_start|>", "<|assistant_end|>"

SINGLE = [
    {"role": "user", "content": "What is 2+2?"},
    {"role": "assistant", "content": "It is 4."},
]
MULTI = SINGLE + [
    {"role": "user", "content": "And 3+3?"},
    {"role": "assistant", "content": "6."},
]


def decoded(ids, mask):
    """[(token string, mask value), ...]: one entry per position, readable by hand."""
    tok = _load_tokenizer()
    return [(tok.decode([i], skip_special_tokens=False), m) for i, m in zip(ids, mask)]


class HandCheckedMask(unittest.TestCase):
    """Expected sequences written out token by token and checked by hand."""

    def test_single_turn(self):
        expected = [
            (BOS, 0), (US, 0),
            ("What", 0), (" is", 0), (" ", 0), ("2", 0), ("+", 0), ("2", 0), ("?", 0),
            (UE, 0), (AS, 0),
            ("It", 1), (" is", 1), (" ", 1), ("4", 1), (".", 1), (AE, 1),
        ]
        self.assertEqual(decoded(*render(SINGLE)), expected)

    def test_multi_turn(self):
        expected = [
            (BOS, 0), (US, 0),
            ("What", 0), (" is", 0), (" ", 0), ("2", 0), ("+", 0), ("2", 0), ("?", 0),
            (UE, 0), (AS, 0),
            ("It", 1), (" is", 1), (" ", 1), ("4", 1), (".", 1), (AE, 1),
            (US, 0), ("And", 0), (" ", 0), ("3", 0), ("+", 0), ("3", 0), ("?", 0), (UE, 0),
            (AS, 0), ("6", 1), (".", 1), (AE, 1),
        ]
        self.assertEqual(decoded(*render(MULTI)), expected)


if __name__ == "__main__":
    unittest.main()
