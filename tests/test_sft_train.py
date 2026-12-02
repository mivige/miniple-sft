"""CPU checks for sft_train.py / sft/sft_data.py (owner: P2).

Run: python -m unittest tests.test_sft_train -v
A tiny MiniPLE (same code, smaller config) in FP32 on CPU; real tokenizer and
chat template. The parameter-inventory test builds the full-size model.
"""
from __future__ import annotations

from dataclasses import asdict
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sft_train  # noqa: E402
from model import MiniPLE, MiniPLEConfig  # noqa: E402
from sft.chat_template import render  # noqa: E402
from sft.sft_data import (  # noqa: E402
    SFTSplit, collate, plan_epoch, split_microbatches, round_up,
)

CPU = torch.device("cpu")
FP32 = torch.float32


def conv(*turns):
    roles = ("user", "assistant")
    return [{"role": roles[i % 2], "content": t} for i, t in enumerate(turns)]


CONVERSATIONS = [
    conv("What is 2+2?", "It is 4."),
    conv("Name a color.", "Blue.", "Another one?", "Green, like grass."),
    conv("Say hello in Italian.", "Ciao!"),
    conv("Capital of France?", "Paris is the capital of France."),
    conv("Count to three.", "One, two, three."),
    conv("Is water wet?", "Water makes things wet.", "Why?", "It adheres to surfaces."),
    conv("Opposite of hot?", "Cold."),
    conv("Spell cat.", "C-A-T."),
    conv("2 times 3?", "Six."),
    conv("Best pet?", "Many people like dogs."),
]


def make_split(conversations, zero_mask=False) -> SFTSplit:
    rendered = [render(c) for c in conversations]
    ids = [np.asarray(i, np.uint16) for i, _ in rendered]
    masks = [np.zeros(len(m), np.uint8) if zero_mask else np.asarray(m, np.uint8) for _, m in rendered]
    offsets = np.concatenate(([0], np.cumsum([len(i) for i in ids])))
    return SFTSplit("test", np.concatenate(ids), np.concatenate(masks), offsets)


def tiny_config() -> MiniPLEConfig:
    return MiniPLEConfig(n_layers=2, d_model=64, d_ff=128, n_heads=2, n_kv_heads=1, head_dim=32,
                         local_window=8, attention_pattern="GL", ple_dim=8,
                         attn_backend="sdpa", loss_backend="chunked", ce_chunk_size=64)


def tiny_model(seed=0) -> MiniPLE:
    torch.manual_seed(seed)
    model = MiniPLE(tiny_config())
    # Non-zero residual projections so every parameter gets a gradient.
    with torch.no_grad():
        for p in model.parameters():
            if p.abs().sum() == 0 and p.ndim == 2:
                p.normal_(0, 0.02)
    return model


def grads_of(model, loss):
    model.zero_grad(set_to_none=True)
    loss.backward()
    return {n: (p.grad.clone() if p.grad is not None else torch.zeros_like(p))
            for n, p in model.named_parameters()}


def make_opt(model, lr=1e-3, muon_lr=2e-3):
    return sft_train.MuonAdamW(model, lr=lr, muon_lr=muon_lr, weight_decay=0.0,
                               betas=(0.9, 0.95), momentum=0.95, ns_steps=5)


def no_scaler():
    return torch.amp.GradScaler("cpu", enabled=False)


class ShiftAndMask(unittest.TestCase):
    def test_targets_are_next_tokens_with_mask(self):
        split = make_split(CONVERSATIONS[1:2])
        ids, mask = render(CONVERSATIONS[1])
        n = len(ids) - 1
        mb = collate(split, np.array([0]), n + 5, "assistant")
        self.assertEqual(mb.x.shape, (1, n + 5))
        self.assertEqual(mb.x[0, :n].tolist(), ids[:-1])          # x = ids[:-1]
        pos = mb.loss_index.tolist()
        self.assertEqual(mb.targets.tolist(), [ids[p + 1] for p in pos])  # y = ids[1:]
        self.assertEqual(pos, [j - 1 for j in range(1, len(ids)) if mask[j]])  # mask[1:]
        self.assertEqual(mb.loss_tokens, sum(mask))
        self.assertTrue(all(p < n for p in pos))                  # no loss on padding
        self.assertEqual(mb.input_tokens, n)

    def test_all_token_mode(self):
        split = make_split(CONVERSATIONS[:2])
        lens = split.input_lengths
        mb = collate(split, np.array([0, 1]), int(lens.max()), "all")
        self.assertEqual(mb.loss_tokens, int(lens.sum()))
        self.assertEqual(split.loss_counts("all").tolist(), lens.tolist())
        width = int(lens.max())
        for r, i in enumerate((0, 1)):
            row = [p - r * width for p in mb.loss_index.tolist() if r * width <= p < (r + 1) * width]
            self.assertEqual(row, list(range(int(lens[i]))))


class Batching(unittest.TestCase):
    def test_plan_covers_each_conversation_once_per_epoch(self):
        rng = np.random.default_rng(0)
        lens = rng.integers(10, 2047, size=500)
        pool = np.arange(500)
        for epoch in range(2):
            updates = plan_epoch(lens, pool, 1337, epoch, 5000)
            flat = np.concatenate(updates)
            self.assertEqual(sorted(flat.tolist()), list(range(500)))
            for u in updates[:-1]:
                self.assertGreaterEqual(lens[u].sum(), 5000)
                self.assertLess(lens[u][:-1].sum(), 5000)
        a = plan_epoch(lens, pool, 1337, 0, 5000)
        b = plan_epoch(lens, pool, 1337, 0, 5000)
        c = plan_epoch(lens, pool, 1337, 1, 5000)
        self.assertTrue(all(np.array_equal(x, y) for x, y in zip(a, b)))
        self.assertFalse(np.array_equal(np.concatenate(a), np.concatenate(c)))

    def test_microbatches_partition_update_within_budget(self):
        rng = np.random.default_rng(1)
        lens = rng.integers(1, 2048, size=300)
        update = rng.permutation(300)[:120]
        mbs = split_microbatches(update, lens, 8192, 64)
        flat = np.concatenate([rows for rows, _ in mbs])
        self.assertEqual(sorted(flat.tolist()), sorted(update.tolist()))
        for rows, pad in mbs:
            self.assertLessEqual(len(rows) * pad, 8192)
            self.assertEqual(pad % 64, 0)
            self.assertGreaterEqual(pad, lens[rows].max())
            self.assertEqual(pad, round_up(int(lens[rows].max()), 64))


class PaddingInvariance(unittest.TestCase):
    def test_loss_and_gradients_independent_of_padding_and_batchmates(self):
        model = tiny_model()
        split = make_split(CONVERSATIONS)
        lens = split.input_lengths
        a, b = 1, 5
        n_a = int(lens[a])

        def ce(rows, pad):
            mb = collate(split, np.array(rows), pad, "assistant")
            return sft_train.masked_ce_sum(model, mb, CPU)

        alone = ce([a], n_a)
        g_alone = grads_of(model, alone)
        padded = ce([a], n_a + 37)
        g_padded = grads_of(model, padded)
        torch.testing.assert_close(padded, alone, rtol=1e-5, atol=1e-5)
        for name in g_alone:
            torch.testing.assert_close(g_padded[name], g_alone[name], rtol=1e-4, atol=1e-6, msg=name)

        b_alone = ce([b], int(lens[b]))
        g_b = grads_of(model, b_alone)
        both = ce([a, b], max(n_a, int(lens[b])) + 3)
        g_both = grads_of(model, both)
        torch.testing.assert_close(both, alone + b_alone, rtol=1e-5, atol=1e-5)
        for name in g_alone:
            torch.testing.assert_close(g_both[name], g_alone[name] + g_b[name], rtol=1e-4, atol=1e-6,
                                       msg=name)


class Accumulation(unittest.TestCase):
    def test_full_batch_equals_accumulated_microbatches(self):
        split = make_split(CONVERSATIONS)
        lens = split.input_lengths
        rows = np.arange(len(split))
        one = [collate(split, rows, int(lens.max()), "assistant")]
        many = [collate(split, np.array([i]), int(lens[i]), "assistant") for i in rows]
        self.assertEqual(sum(m.loss_tokens for m in many), one[0].loss_tokens)

        m1 = tiny_model()
        m2 = copy.deepcopy(m1)
        o1, o2 = make_opt(m1), make_opt(m2)
        for _ in range(2):  # two updates: also checks the optimizer state path
            r1 = sft_train.train_update(m1, o1, no_scaler(), one, CPU, FP32, 1.0)
            r2 = sft_train.train_update(m2, o2, no_scaler(), many, CPU, FP32, 1.0)
            torch.testing.assert_close(r2["loss_sum"], r1["loss_sum"], rtol=1e-5, atol=1e-5)
            self.assertAlmostEqual(r1["grad_norm"], r2["grad_norm"], places=4)
        for (name, p1), p2 in zip(m1.named_parameters(), m2.parameters()):
            torch.testing.assert_close(p2, p1, rtol=1e-4, atol=1e-5, msg=name)

    def test_normalization_is_mean_over_update_loss_tokens(self):
        split = make_split(CONVERSATIONS)
        model = tiny_model()
        mbs = [collate(split, np.array([i]), int(split.input_lengths[i]), "assistant")
               for i in range(len(split))]
        with torch.no_grad():
            sums = [float(sft_train.masked_ce_sum(model, mb, CPU)) for mb in mbs]
        expected = sum(sums) / sum(mb.loss_tokens for mb in mbs)
        # Reference: per-token CE with an explicit full logits computation.
        with torch.no_grad():
            total, count = 0.0, 0
            for i in range(len(split)):
                ids, mask = split.conversation(i)
                x = torch.tensor(ids[:-1], dtype=torch.long)[None]
                y = torch.tensor(ids[1:], dtype=torch.long)
                logits = model(x, return_logits=True, targets=None)["logits"][0]
                nll = torch.nn.functional.cross_entropy(logits.float(), y, reduction="none")
                sel = torch.tensor(mask[1:], dtype=torch.bool)
                total += float(nll[sel].sum())
                count += int(sel.sum())
        self.assertAlmostEqual(expected, total / count, places=4)


class EmptyMask(unittest.TestCase):
    def test_all_zero_mask_fails_explicitly_without_update(self):
        split = make_split(CONVERSATIONS[:3], zero_mask=True)
        with self.assertRaises(ValueError):
            split.validate()
        mbs = [collate(split, np.arange(3), int(split.input_lengths.max()), "assistant")]
        self.assertEqual(mbs[0].loss_tokens, 0)
        model = tiny_model()
        before = copy.deepcopy(model.state_dict())
        with self.assertRaises(sft_train.EmptyLossMaskError):
            sft_train.train_update(model, make_opt(model), no_scaler(), mbs, CPU, FP32, 1.0)
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]), name)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_zero_mask_conversation_contributes_no_gradient(self):
        good = make_split(CONVERSATIONS[:1])
        empty = make_split(CONVERSATIONS[1:2], zero_mask=True)
        mb_good = collate(good, np.array([0]), int(good.input_lengths[0]), "assistant")
        mb_empty = collate(empty, np.array([0]), int(empty.input_lengths[0]), "assistant")
        m1 = tiny_model()
        m2 = copy.deepcopy(m1)
        sft_train.train_update(m1, make_opt(m1), no_scaler(), [mb_good], CPU, FP32, 1.0)
        sft_train.train_update(m2, make_opt(m2), no_scaler(), [mb_good, mb_empty], CPU, FP32, 1.0)
        for (name, p1), p2 in zip(m1.named_parameters(), m2.parameters()):
            torch.testing.assert_close(p2, p1, rtol=0, atol=0, msg=name)


class Overfit(unittest.TestCase):
    def test_loss_goes_close_to_zero_on_ten_conversations(self):
        split = make_split(CONVERSATIONS)
        rows = np.arange(len(split))
        mbs = [collate(split, rows, int(split.input_lengths.max()), "assistant")]
        torch.manual_seed(0)
        model = MiniPLE(tiny_config())
        opt = make_opt(model, lr=1e-2, muon_lr=2e-2)
        losses = []
        for _ in range(300):
            r = sft_train.train_update(model, opt, no_scaler(), mbs, CPU, FP32, 1.0)
            losses.append(float(r["loss_sum"]) / r["loss_tokens"])
        print(f"\noverfit: first loss {losses[0]:.4f}, last loss {losses[-1]:.5f}")
        self.assertLess(losses[-1], 0.05)


class ChatTokenInit(unittest.TestCase):
    def test_only_chat_rows_change_and_become_distinct_mean_rows(self):
        model = tiny_model()
        before = copy.deepcopy(model.state_dict())
        ids = list(sft_train.CHAT_TOKEN_IDS)
        self.assertEqual(ids, [32760, 32761, 32762, 32763])
        report = sft_train.init_chat_tokens(model, seed=1337)
        after = model.state_dict()
        for name, value in after.items():
            if name in ("token_embedding.weight", "ple_embedding.weight"):
                changed = (value != before[name]).any(dim=1).nonzero().flatten().tolist()
                self.assertEqual(changed, ids, name)
                ordinary = torch.ones(value.shape[0], dtype=torch.bool)
                ordinary[list(sft_train.SPECIAL_IDS)] = False
                mean, std = before[name][ordinary].mean(0), before[name][ordinary].std(0)
                noise_norm = float((std * sft_train.CHAT_INIT_NOISE).norm())
                rows = value[ids]
                for r in rows:  # close to the mean ordinary row
                    self.assertLess(float((r - mean).norm()), 2 * noise_norm)
                self.assertEqual(len({tuple(r.tolist()) for r in rows}), 4)  # distinct
            else:
                self.assertTrue(torch.equal(value, before[name]), name)
        self.assertEqual(report["token_ids"], ids)
        # Deterministic given the seed
        other = tiny_model()
        sft_train.init_chat_tokens(other, seed=1337)
        self.assertTrue(torch.equal(other.token_embedding.weight, model.token_embedding.weight))


class ParameterInventory(unittest.TestCase):
    def test_full_model_inventory(self):
        inv = sft_train.parameter_inventory(MiniPLE(MiniPLEConfig()))
        print("\nparameter inventory:", json.dumps(inv))
        self.assertEqual(inv["total"], 146_496_016)
        self.assertEqual(inv["trainable"], inv["total"])
        self.assertEqual(inv["adapters"], 0)
        self.assertTrue(inv["in_size_band"])


class EndToEndResume(unittest.TestCase):
    """CLI on CPU: data checks, base loading, checkpoints, and resume == uninterrupted run."""

    def setUp(self):
        # The tiny test model is far below the course size band; the band check itself
        # is covered by ParameterInventory on the full-size model.
        self._band = sft_train.SIZE_BAND
        sft_train.SIZE_BAND = (0, 10**12)
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.data = root / "data"
        self.data.mkdir()
        files = {}
        for name, convs in (("train", CONVERSATIONS * 3), ("dev", CONVERSATIONS[:4]),
                            ("test", CONVERSATIONS[4:6])):
            path = self.data / f"{name}.jsonl"
            path.write_text("".join(json.dumps({"id": f"{name}{i}", "source": "unit",
                                                "messages": c}) + "\n" for i, c in enumerate(convs)))
            files[path.name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        (self.data / "manifest.json").write_text(json.dumps({"files": files}))
        model = tiny_model()
        self.base = root / "base.pt"
        torch.save({"model": model.state_dict(), "model_config": asdict(model.cfg),
                    "optimizer": {"ignored": True}}, self.base)
        self.base_sha = hashlib.sha256(self.base.read_bytes()).hexdigest()
        self.root = root

    def tearDown(self):
        sft_train.SIZE_BAND = self._band
        sft_train._STOP_SIGNAL = None
        self.tmp.cleanup()

    def argv(self, out):
        return ["--data-dir", str(self.data), "--out-dir", str(out), "--base-checkpoint", str(self.base),
                "--base-sha256", self.base_sha, "--device", "cpu", "--dtype", "fp32", "--workers", "1",
                "--tokens-per-update", "60", "--epochs", "2", "--eval-interval", "3", "--log-interval", "1",
                "--microbatch-tokens", "2048", "--lr", "1e-3", "--muon-lr", "2e-3",
                "--cache-dir", str(self.root / "cache")]

    def test_resume_matches_uninterrupted_run(self):
        out_a, out_b = self.root / "run_a", self.root / "run_b"
        self.assertEqual(sft_train.main(self.argv(out_a)), 0)

        real_update, calls = sft_train.train_update, {"n": 0}

        def interrupted(*args, **kwargs):
            result = real_update(*args, **kwargs)
            calls["n"] += 1
            if calls["n"] == 4:
                sft_train._STOP_SIGNAL = 10  # as if SLURM sent SIGUSR1
            return result

        sft_train.train_update = interrupted
        try:
            self.assertEqual(sft_train.main(self.argv(out_b)), 0)
        finally:
            sft_train.train_update = real_update
        self.assertTrue((out_b / "latest.pt").exists())
        self.assertFalse((out_b / "final.pt").exists())
        sft_train._STOP_SIGNAL = None
        self.assertEqual(sft_train.main(self.argv(out_b)), 0)

        a = torch.load(out_a / "final.pt", weights_only=False)
        b = torch.load(out_b / "final.pt", weights_only=False)
        for name, value in a["model"].items():
            torch.testing.assert_close(b["model"][name], value, rtol=0, atol=0, msg=name)
        ca, cb = a["sft"]["counters"], b["sft"]["counters"]
        for key in ("step", "conversations", "input_tokens", "loss_tokens", "padded_positions"):
            self.assertEqual(ca[key], cb[key], key)
        self.assertEqual(cb["segments"], 2)
        self.assertEqual(cb["replayed_updates"], 0)
        # Same format as the supplied checkpoints: evaluators load it like the base model.
        cfg = MiniPLEConfig.from_checkpoint(b["model_config"])
        MiniPLE(cfg).load_state_dict(b["model"], strict=True)
        self.assertEqual(b["model_config"], asdict(tiny_config()))
        self.assertEqual(b["sft"]["base_sha256"], self.base_sha)
        meta = json.loads((out_b / "metadata.json").read_text())
        self.assertEqual(meta["status"], "complete")
        self.assertEqual(meta["final_sha256"], hashlib.sha256((out_b / "final.pt").read_bytes()).hexdigest())
        events = [json.loads(line) for line in (out_b / "metrics.jsonl").read_text().splitlines()]
        train_events = [e for e in events if e["event"] == "train"]
        for key in ("train_loss", "lr", "grad_norm", "cum_input_tokens", "cum_loss_tokens", "elapsed_s"):
            self.assertIn(key, train_events[-1])
        self.assertTrue(any(e["event"] == "dev" for e in events))
        self.assertTrue(any(e["event"] == "preempted" for e in events))
        # A completed run is not restarted by a chained job.
        self.assertEqual(sft_train.main(self.argv(out_b)), 0)

    def test_changed_configuration_is_rejected(self):
        out = self.root / "run_c"
        self.assertEqual(sft_train.main(self.argv(out)), 0)
        (out / "metadata.json").unlink()  # pretend it is unfinished
        argv = self.argv(out)
        argv[argv.index("--lr") + 1] = "5e-4"
        with self.assertRaises(RuntimeError):
            sft_train.main(argv)

    def test_wrong_base_hash_is_rejected(self):
        argv = self.argv(self.root / "run_d")
        argv[argv.index("--base-sha256") + 1] = "0" * 64
        with self.assertRaises(ValueError):
            sft_train.main(argv)


if __name__ == "__main__":
    unittest.main()
