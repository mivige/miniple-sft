"""CPU checks for sft/eval_assistant_loss.py (P3): shift, mask, token weighting, manifest."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import MiniPLE, MiniPLEConfig
from sft import chat_template
from sft import eval_assistant_loss as E

SHORT = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]
MULTI = [
    {"role": "user", "content": "What is 2+2?"},
    {"role": "assistant", "content": "It is 4, because two plus two makes four."},
    {"role": "user", "content": "And 3+3?"},
    {"role": "assistant", "content": "6."},
]


def tiny_model() -> MiniPLE:
    torch.manual_seed(1337)
    model = MiniPLE(MiniPLEConfig(
        vocab_size=32768, max_seq_len=128, n_layers=2, d_model=16, d_ff=32,
        n_heads=2, n_kv_heads=1, head_dim=8, local_window=8,
        attention_pattern="GL", ple_dim=4, attn_backend="sdpa", loss_backend="chunked"))
    # Non-zero residual projections so the context actually changes the logits.
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.02 * torch.randn_like(p))
    return model.eval()


def reference_loss(model, messages):
    """Straightforward re-derivation: full logits on ids[:-1], CE where mask[1:] == 1."""
    ids, mask = chat_template.render(messages)
    x = torch.tensor(ids[:-1]).unsqueeze(0)
    y = torch.tensor(ids[1:])
    keep = torch.tensor(mask[1:], dtype=torch.bool)
    with torch.no_grad():
        logits = model(x, return_logits=True)["logits"][0].float()
    return F.cross_entropy(logits[keep], y[keep], reduction="sum").item(), int(keep.sum())


class EvalAssistantLossTests(unittest.TestCase):
    def test_targets_are_shifted_assistant_tokens_only(self):
        ids, mask = chat_template.render(MULTI)
        x, pos, y = E.shifted_targets(MULTI)
        self.assertEqual(x.tolist(), ids[:-1])
        self.assertEqual(y.tolist(), [ids[j + 1] for j in pos.tolist()])
        self.assertEqual(len(pos), sum(mask))  # mask[0] (<|bos|>) is 0
        # every target is assistant content or <|assistant_end|>; both turns end with it
        self.assertEqual(y.tolist().count(chat_template.ASSISTANT_END_ID), 2)
        self.assertNotIn(chat_template.USER_START_ID, y.tolist())
        self.assertNotIn(chat_template.ASSISTANT_START_ID, y.tolist())

    def test_matches_reference_computation(self):
        model = tiny_model()
        for conv in (SHORT, MULTI):
            ce, n = E.score_conversation(model, conv, torch.device("cpu"), torch.float32)
            ref_ce, ref_n = reference_loss(model, conv)
            self.assertEqual(n, ref_n)
            self.assertAlmostEqual(ce, ref_ce, places=3)

    def test_padding_free_score_equals_right_padded_batch(self):
        """Trainer-style right padding must not change the loss (causal attention)."""
        model = tiny_model()
        ce_short, n_short = E.score_conversation(model, SHORT, torch.device("cpu"), torch.float32)
        ids_s, mask_s = chat_template.render(SHORT)
        ids_m, _ = chat_template.render(MULTI)
        t = len(ids_m) - 1
        x = torch.zeros((2, t), dtype=torch.long)
        x[0, :len(ids_s) - 1] = torch.tensor(ids_s[:-1])
        x[1] = torch.tensor(ids_m[:-1])
        with torch.no_grad():
            logits = model(x, return_logits=True)["logits"][0, :len(ids_s) - 1].float()
        keep = torch.tensor(mask_s[1:], dtype=torch.bool)
        padded = F.cross_entropy(logits[keep], torch.tensor(ids_s[1:])[keep], reduction="sum").item()
        self.assertAlmostEqual(ce_short, padded, places=3)

    def test_split_loss_is_token_weighted_not_macro(self):
        model = tiny_model()
        rows = [{"id": "a", "source": "s1", "messages": SHORT},
                {"id": "b", "source": "s2", "messages": MULTI}]
        res = E.evaluate(model, rows, torch.device("cpu"), torch.float32, log_every=0)
        parts = [reference_loss(model, r["messages"]) for r in rows]
        self.assertEqual(res["loss_tokens"], sum(n for _, n in parts))
        self.assertAlmostEqual(res["assistant_token_loss"],
                               sum(c for c, _ in parts) / sum(n for _, n in parts), places=4)
        self.assertAlmostEqual(res["macro_mean_per_conversation_loss"],
                               sum(c / n for c, n in parts) / 2, places=4)
        self.assertEqual(set(res["by_source"]), {"s1", "s2"})

    def test_manifest_mismatch_is_an_error(self):
        with tempfile.TemporaryDirectory() as d:
            data = Path(d) / "dev.jsonl"
            data.write_text(json.dumps({"id": "a", "messages": SHORT}) + "\n", encoding="utf-8")
            good = Path(d) / "manifest.json"
            good.write_text(json.dumps({"files": {"dev.jsonl": {"sha256": E.sha256_file(data)}}}))
            self.assertEqual(E.verify_against_manifest(data, good)["data_sha256"], E.sha256_file(data))
            good.write_text(json.dumps({"files": {"dev.jsonl": {"sha256": "0" * 64}}}))
            with self.assertRaises(ValueError):
                E.verify_against_manifest(data, good)


if __name__ == "__main__":
    unittest.main()
