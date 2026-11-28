"""CPU checks for sft/chat_generate.py (P3): SDPA KV cache, stop tokens, prompt formats."""
from pathlib import Path
import sys
import unittest

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import model as model_module
from attention_sinks import cached_attention_with_sink
from model import MiniPLE, MiniPLEConfig
from sft import chat_template
from sft import chat_generate as G

CPU = torch.device("cpu")


def tiny_model(vocab=32768, local_window=4) -> MiniPLE:
    torch.manual_seed(1337)
    model = MiniPLE(MiniPLEConfig(
        vocab_size=vocab, max_seq_len=64, n_layers=3, d_model=32, d_ff=64,
        n_heads=4, n_kv_heads=2, head_dim=8, local_window=local_window,
        attention_pattern="GLL", ple_dim=4, attn_backend="sdpa", loss_backend="chunked"))
    with torch.no_grad():  # non-zero residual projections and sinks
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return model.eval()


class KVCacheTests(unittest.TestCase):
    def test_cached_logits_match_full_forward_beyond_local_window(self):
        model = tiny_model()
        ids = torch.randint(0, 32768, (1, 20))
        with torch.no_grad():
            full = F.linear(model._decoder(ids)[0], model.token_embedding.weight)
            gen = G.ChatGenerator(model, CPU)
            with G.sdpa_kv_cache():
                cache, lengths = gen._new_cache()
                got = [model.forward_cached(ids[:, :7], cache, lengths)[0]]  # chunked prefill
                for t in range(7, 20):
                    got.append(model.forward_cached(ids[:, t:t + 1], cache, lengths)[0])
        self.assertEqual(int(lengths[0]), 20)
        expected = full[6:]
        torch.testing.assert_close(torch.stack(got), expected, rtol=1e-4, atol=1e-4)

    def test_greedy_tokens_identical_with_and_without_cache(self):
        model = tiny_model()
        prompt = chat_template.render_prompt([{"role": "user", "content": "Hello there, how are you?"}])
        a = G.ChatGenerator(model, CPU, use_cache=True).generate(prompt, 25, stop_ids=())
        b = G.ChatGenerator(model, CPU, use_cache=False).generate(prompt, 25, stop_ids=())
        self.assertEqual(a["text"], b["text"])
        self.assertEqual(a["new_tokens"], 25)
        self.assertEqual(a["stop_reason"], "max_new_tokens")

    def test_patch_is_restored(self):
        model = tiny_model()
        G.ChatGenerator(model, CPU).generate([chat_template.BOS_ID, 5, 6], 3, stop_ids=())
        self.assertIs(model_module.cached_attention_with_sink, cached_attention_with_sink)


class StopAndPromptTests(unittest.TestCase):
    def test_stop_token_is_cut_and_reported(self):
        model = tiny_model()
        prompt = chat_template.render_prompt([{"role": "user", "content": "Hi"}])
        free = G.ChatGenerator(model, CPU).generate(prompt, 5, stop_ids=())
        first = chat_template._load_tokenizer().encode(free["text"], add_special_tokens=False).ids[0]
        stopped = G.ChatGenerator(model, CPU).generate(prompt, 5, stop_ids=(first,))
        self.assertEqual(stopped["new_tokens"], 0)
        self.assertEqual(stopped["text"], "")
        self.assertEqual(stopped["stop_reason"], f"stop_token:{first}")

    def test_budget_is_capped_by_context(self):
        model = tiny_model()
        res = G.ChatGenerator(model, CPU).generate([chat_template.BOS_ID] * 60, 100, stop_ids=())
        self.assertEqual(res["token_budget"], 4)
        self.assertEqual(res["new_tokens"], 4)
        self.assertEqual(res["stop_reason"], "context_limit")

    def test_chat_condition_uses_render_prompt(self):
        msgs = [{"role": "user", "content": "A"}, {"role": "assistant", "content": "B"},
                {"role": "user", "content": "C"}]
        self.assertEqual(G.build_prompt(msgs, "chat"), chat_template.render_prompt(msgs))

    def test_plain_condition_format(self):
        msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello."}, {"role": "user", "content": "Bye"}]
        ids = G.build_prompt(msgs, "plain")
        self.assertEqual(ids[0], chat_template.BOS_ID)
        self.assertNotIn(chat_template.USER_START_ID, ids)
        self.assertEqual(G.decode(ids[1:]),
                         "User: Be brief.\n\nHi\n\nAssistant: Hello.\n\nUser: Bye\n\nAssistant:")


if __name__ == "__main__":
    unittest.main()
