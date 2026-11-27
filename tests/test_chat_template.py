"""CPU-only checks for sft/chat_template.py: role boundaries, loss mask, shift, sanitization."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sft.chat_template import (
    ASSISTANT_END_ID, ASSISTANT_START_ID, BOS_ID, USER_END_ID, USER_START_ID,
    _load_tokenizer, _validate, render, render_prompt,
)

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


class EndOfTurnAndPrompt(unittest.TestCase):
    """The model learns to stop, and generation sees exactly the training format."""

    def test_assistant_end_is_a_loss_target(self):
        ids, mask = render(MULTI)
        ends = [j for j, t in enumerate(ids) if t == ASSISTANT_END_ID]
        self.assertEqual(len(ends), 2)  # one per assistant turn
        for j in ends:
            self.assertEqual(mask[j], 1)
        self.assertEqual(ends[-1], len(ids) - 1)  # the conversation ends on it

    def test_prompt_is_exact_prefix_of_render(self):
        with_system = [{"role": "system", "content": "Be brief."}] + MULTI
        for conv in (MULTI, with_system):
            ids, mask = render(conv)
            user_turns = [k for k, m in enumerate(conv) if m["role"] == "user"]
            for k in user_turns:  # prompt = everything up to and including this user turn
                prompt = render_prompt(conv[: k + 1])
                self.assertEqual(prompt[-1], ASSISTANT_START_ID)
                self.assertEqual(ids[: len(prompt)], prompt)
                # what follows the prompt in training is the reply, with loss
                self.assertEqual(mask[len(prompt)], 1)

    def test_render_rejects_conversation_ending_with_user(self):
        with self.assertRaises(ValueError):
            render(MULTI[:3])

    def test_render_prompt_rejects_conversation_ending_with_assistant(self):
        with self.assertRaises(ValueError):
            render_prompt(MULTI)


class Sanitization(unittest.TestCase):
    """Special-token strings written inside messages stay plain text."""

    def setUp(self):
        tok = _load_tokenizer()
        # All 9 special strings of the course tokenizer (ids 32759..32767), read from the tokenizer itself.
        self.specials = [tok.id_to_token(i) for i in range(BOS_ID, 32768)]
        self.user_text = "Explain these tokens: " + " ".join(self.specials)
        self.reply_text = "Sure: " + "".join(self.specials) + " done."
        self.ids, self.mask = render([
            {"role": "user", "content": self.user_text},
            {"role": "assistant", "content": self.reply_text},
        ])

    def test_only_structural_special_ids(self):
        special_ids = [t for t in self.ids if t >= BOS_ID]
        self.assertEqual(special_ids, [BOS_ID, USER_START_ID, USER_END_ID, ASSISTANT_START_ID, ASSISTANT_END_ID])

    def test_text_round_trips_and_mask_still_correct(self):
        tok = _load_tokenizer()
        full = tok.decode(self.ids, skip_special_tokens=False)
        self.assertEqual(full, BOS + US + self.user_text + UE + AS + self.reply_text + AE)
        targets = [t for t, m in zip(self.ids, self.mask) if m == 1]
        self.assertEqual(tok.decode(targets, skip_special_tokens=False), self.reply_text + AE)


class Validation(unittest.TestCase):
    """Malformed conversations are rejected; system is merged into the first user turn."""

    def test_invalid_conversations_raise(self):
        U = lambda c: {"role": "user", "content": c}
        A = lambda c: {"role": "assistant", "content": c}
        S = {"role": "system", "content": "Be concise."}
        bad = {
            "empty list": [],
            "unknown role": [{"role": "bot", "content": "x"}],
            "missing key": [{"role": "user"}],
            "empty content": [U("Hi"), A("   ")],
            "two users in a row": [U("a"), U("b")],
            "starts with assistant": [A("x")],
            "system not first": [U("a"), S],
            "system alone": [S],
        }
        for name, msgs in bad.items():
            with self.subTest(name), self.assertRaises(ValueError):
                _validate(msgs)

    def test_system_merged_and_input_unchanged(self):
        conv = [{"role": "system", "content": "Be concise."}] + SINGLE
        out = _validate(conv)
        self.assertEqual([m["role"] for m in out], ["user", "assistant"])
        self.assertEqual(out[0]["content"], "Be concise.\n\nWhat is 2+2?")
        self.assertEqual(conv[1]["content"], "What is 2+2?")  # caller's list not modified


if __name__ == "__main__":
    unittest.main()
