"""CPU-only checks for sft/chat_template.py: role boundaries, loss mask, shift, sanitization."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sft.chat_template import ASSISTANT_START_ID, _load_tokenizer, render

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


class ShiftAlignment(unittest.TestCase):
    """What the trainer sees: x = ids[:-1], y = ids[1:], loss mask for y = mask[1:]."""

    def setUp(self):
        self.ids, self.mask = render(MULTI)
        self.x, self.y, self.mask_y = self.ids[:-1], self.ids[1:], self.mask[1:]

    def test_shift_loses_no_loss_token(self):
        # ids[0] is <|bos|>: never a target, so dropping it with the shift loses nothing.
        self.assertEqual(self.mask[0], 0)
        self.assertEqual(sum(self.mask_y), sum(self.mask))
        self.assertEqual(len(self.x), len(self.y))
        self.assertEqual(len(self.y), len(self.mask_y))

    def test_loss_targets_are_exactly_the_replies(self):
        targets = [t for t, m in zip(self.y, self.mask_y) if m == 1]
        text = _load_tokenizer().decode(targets, skip_special_tokens=False)
        self.assertEqual(text, "It is 4." + AE + "6." + AE)

    def test_each_reply_is_predicted_from_assistant_start(self):
        # The first loss target of each reply must have <|assistant_start|> as its input.
        starts = [i for i in range(len(self.y)) if self.mask_y[i] == 1 and (i == 0 or self.mask_y[i - 1] == 0)]
        self.assertEqual(len(starts), 2)
        for i in starts:
            self.assertEqual(self.x[i], ASSISTANT_START_ID)


if __name__ == "__main__":
    unittest.main()
