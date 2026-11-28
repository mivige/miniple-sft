"""Chat generation for evaluation and demo (owner: P3).

Prompts are built ONLY with sft.chat_template.render_prompt() ("chat"
condition), or with a documented plain-text format for the base model
("plain" condition, see PLAIN_* below). Generation runs one prompt at a time
(batch size 1, so prompts of any length are handled without padding) and stops
at the first stop token; the stop token itself is cut from the reply.

Why not inference.KVGenerator: its KV cache needs FlashAttention, which is not
available on the cluster GPUs (Turing) nor on Windows. Here model.forward_cached
runs with an SDPA KV cache (sdpa_cached_attention_with_sink, swapped in only
while generating; model.py and attention_sinks.py are unchanged). It applies
RoPE at absolute positions and uses the same causal/local-window mask and
attention sink as the uncached SDPA path. --no-cache re-runs the model on the
whole prefix at every step instead (reference; tests check both give the same
tokens).

Decoding defaults for evaluation (frozen): greedy (temperature 0), FP32,
max_new_tokens 1024 (capped so that prompt + reply <= 2048), stop tokens
<|assistant_end|> (32763) and <|bos|> (32759); in the plain condition also the
stop string "\\nUser:". Sampling (temperature > 0, top-k, top-p) is available for
the demo and uses a seeded torch.Generator.

Only load trusted instructor/self-produced checkpoints (pickle).

Examples:
    python sft/chat_generate.py --checkpoint baselines/50b/final_l3_mix.pt --prompt "Name three colors."
    python sft/chat_generate.py --checkpoint <sft.pt> --in prompts.jsonl --out outputs.jsonl
        (each input line: {"id": ..., "messages": [...]}; the last message must be from the user)
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import model as model_module  # noqa: E402
from attention_sinks import sdpa_attention_with_sink  # noqa: E402
from model import MiniPLE, MiniPLEConfig  # noqa: E402
from sft import chat_template  # noqa: E402
from sft.checkpoint_io import load_trusted_checkpoint  # noqa: E402

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
CONDITIONS = ("chat", "plain")
STOP_IDS = (chat_template.ASSISTANT_END_ID, chat_template.BOS_ID)

# Plain-text condition for the base model, which never saw the chat tokens.
# <|bos|> User: {u}\n\nAssistant: {a}\n\nUser: {u2}\n\nAssistant:
PLAIN_USER = "User: "
PLAIN_ASSISTANT = "Assistant:"
PLAIN_SEP = "\n\n"
PLAIN_STOP_STRINGS = ("\nUser:",)

DEFAULTS = {"temperature": 0.0, "top_k": 0, "top_p": 1.0, "max_new_tokens": 1024,
            "dtype": "fp32", "seed": 1337}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def render_plain_prompt(messages: list[dict]) -> list[int]:
    """Plain-text prompt: same validation/system merge as the chat template, no chat tokens."""
    msgs = chat_template._validate(messages)
    if msgs[-1]["role"] != "user":
        raise ValueError("the conversation must end with a user message")
    parts = []
    for m in msgs:
        if m["role"] == "user":
            parts.append(PLAIN_USER + m["content"])
        else:
            parts.append(PLAIN_ASSISTANT + " " + m["content"])
    text = PLAIN_SEP.join(parts) + PLAIN_SEP + PLAIN_ASSISTANT
    return [chat_template.BOS_ID] + chat_template._encode_text(text)


def build_prompt(messages: list[dict], condition: str) -> list[int]:
    if condition == "chat":
        return chat_template.render_prompt(messages)
    if condition == "plain":
        return render_plain_prompt(messages)
    raise ValueError(f"condition must be one of {CONDITIONS}")


def decode(ids: list[int]) -> str:
    return chat_template._load_tokenizer().decode(ids, skip_special_tokens=False)


def load_model(path: Path, device: torch.device) -> MiniPLE:
    state = load_trusted_checkpoint(path)
    cfg = MiniPLEConfig.from_checkpoint(dict(state["model_config"]))
    cfg.attn_backend = "sdpa"
    cfg.loss_backend = "chunked"
    cfg.gradient_checkpointing = False
    model = MiniPLE(cfg)
    model.load_state_dict(state["model"], strict=True)
    del state
    return model.to(device).eval()


def _rope_at(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, start: int) -> torch.Tensor:
    """model.RotaryEmbedding (interleaved pairs) applied at absolute positions start.. ."""
    t = x.size(1)
    c = cos[start:start + t].to(device=x.device, dtype=x.dtype)[None, :, None, :]
    s = sin[start:start + t].to(device=x.device, dtype=x.dtype)[None, :, None, :]
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((x_even * c - x_odd * s, x_even * s + x_odd * c), dim=-1).flatten(-2)


def sdpa_cached_attention_with_sink(q, k, v, key_cache, value_cache, lengths, sink_logits,
                                    window_left=-1, rotary_cos=None, rotary_sin=None):
    """SDPA replacement for attention_sinks.cached_attention_with_sink (batch size 1).

    Same contract as the FlashAttention version used by model.GQAAttention:
    q, k, v are the new tokens [1, t, H, D] (before RoPE); RoPE is applied at
    their absolute positions, k/v are written into the cache at lengths[0], and
    attention runs over the whole cache with the same causal / local-window mask
    and the same zero-valued sink as the uncached SDPA path. Returns [1, t, Hq, D].
    """
    if q.shape[0] != 1:
        raise ValueError("the SDPA KV cache supports batch size 1 only")
    start, t = int(lengths[0]), q.shape[1]
    end = start + t
    if rotary_cos is not None:
        q = _rope_at(q, rotary_cos, rotary_sin, start)
        k = _rope_at(k, rotary_cos, rotary_sin, start)
    key_cache[:, start:end] = k
    value_cache[:, start:end] = v
    repeat = q.shape[2] // k.shape[2]
    keys = key_cache[:, :end].transpose(1, 2).repeat_interleave(repeat, dim=1)
    values = value_cache[:, :end].transpose(1, 2).repeat_interleave(repeat, dim=1)
    i = torch.arange(start, end, device=q.device)[:, None]
    j = torch.arange(end, device=q.device)[None, :]
    mask = j <= i
    if window_left >= 0:
        mask &= (i - j) <= window_left
    out = sdpa_attention_with_sink(q.transpose(1, 2), keys, values, sink_logits, mask=mask)
    return out.transpose(1, 2)


@contextmanager
def sdpa_kv_cache():
    """Route model.py's cached attention to the SDPA version while generating."""
    original = model_module.cached_attention_with_sink
    model_module.cached_attention_with_sink = sdpa_cached_attention_with_sink
    try:
        yield
    finally:
        model_module.cached_attention_with_sink = original


class ChatGenerator:
    """Batch-size-1 generation with stop tokens.

    use_cache=True (default): SDPA KV cache through model.forward_cached.
    use_cache=False: re-run the model on the whole prefix at every step
    (reference implementation, used by the tests to check the cache).
    """

    def __init__(self, model: MiniPLE, device: torch.device, dtype: str = "fp32",
                 temperature: float = 0.0, top_k: int = 0, top_p: float = 1.0, seed: int = 1337,
                 use_cache: bool = True):
        if temperature < 0 or top_k < 0 or not 0 < top_p <= 1:
            raise ValueError("invalid temperature, top_k or top_p")
        if device.type == "cpu" and dtype != "fp32":
            raise ValueError("on CPU use fp32")
        self.model, self.device, self.dtype = model, device, DTYPES[dtype]
        self.temperature, self.top_k, self.top_p = temperature, top_k, top_p
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.use_cache = use_cache

    def _autocast(self):
        if self.dtype == torch.float32:
            return nullcontext()
        return torch.autocast(self.device.type, dtype=self.dtype)

    def _new_cache(self):
        cfg = self.model.cfg
        shape = (1, cfg.max_seq_len, cfg.n_kv_heads, cfg.head_dim)
        cache = [(torch.empty(shape, device=self.device, dtype=self.dtype),
                  torch.empty(shape, device=self.device, dtype=self.dtype))
                 for _ in self.model.blocks]
        return cache, torch.zeros(1, device=self.device, dtype=torch.int32)

    def _logits(self, ids: torch.Tensor, state) -> torch.Tensor:
        """Next-token logits [V] in FP32. With a cache, ids are only the new tokens."""
        with self._autocast():
            if state is None:
                hidden = self.model._decoder(ids)[:, -1]
                logits = F.linear(hidden, self.model.token_embedding.weight)
            else:
                logits = self.model.forward_cached(ids, *state)
        return logits.float()[0]

    def _pick(self, logits: torch.Tensor) -> int:
        if self.temperature == 0:
            return int(logits.argmax())
        logits = logits / self.temperature
        if self.top_k:
            values, indices = logits.topk(self.top_k)
        else:
            values, indices = logits.sort(descending=True)
        probs = values.softmax(-1)
        if self.top_p < 1:
            remove = probs.cumsum(-1) > self.top_p
            remove[1:] = remove[:-1].clone()
            remove[0] = False
            probs = probs.masked_fill(remove, 0)
        return int(indices[torch.multinomial(probs, 1, generator=self.gen)])

    @torch.inference_mode()
    def generate(self, prompt_ids: list[int], max_new_tokens: int,
                 stop_ids=STOP_IDS, stop_strings=()) -> dict:
        limit = self.model.cfg.max_seq_len
        if len(prompt_ids) >= limit:
            raise ValueError(f"prompt of {len(prompt_ids)} tokens does not fit the {limit}-token context")
        budget = min(max_new_tokens, limit - len(prompt_ids))
        ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        out: list[int] = []
        stop_reason = "max_new_tokens" if budget == max_new_tokens else "context_limit"
        text = None
        with (sdpa_kv_cache() if self.use_cache else nullcontext()):
            state = self._new_cache() if self.use_cache else None
            logits = self._logits(ids, state)  # prefill
            for step in range(budget):
                tok = self._pick(logits)
                if tok in stop_ids:
                    stop_reason = f"stop_token:{tok}"
                    break
                out.append(tok)
                if stop_strings:
                    text = decode(out)
                    hit = min((text.find(s) for s in stop_strings if s in text), default=-1)
                    if hit >= 0:
                        text, stop_reason = text[:hit], "stop_string"
                        break
                if step + 1 == budget:
                    break
                new = torch.tensor([[tok]], dtype=torch.long, device=self.device)
                if state is None:
                    ids = torch.cat([ids, new], dim=1)
                    logits = self._logits(ids, None)
                else:
                    logits = self._logits(new, state)
        if stop_reason != "stop_string":
            text = decode(out)
        return {"text": text, "new_tokens": len(out), "prompt_tokens": len(prompt_ids),
                "stop_reason": stop_reason, "token_budget": budget}


def generate_reply(generator: ChatGenerator, messages: list[dict], condition: str,
                   max_new_tokens: int) -> dict:
    prompt = build_prompt(messages, condition)
    stop_strings = PLAIN_STOP_STRINGS if condition == "plain" else ()
    return generator.generate(prompt, max_new_tokens, STOP_IDS, stop_strings)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--prompt", help="single user message")
    src.add_argument("--in", dest="inp", type=Path, help="JSONL with {id, messages}")
    p.add_argument("--out", type=Path, help="JSONL outputs (with --in)")
    p.add_argument("--condition", choices=CONDITIONS, default="chat")
    p.add_argument("--max-new-tokens", type=int, default=DEFAULTS["max_new_tokens"])
    p.add_argument("--temperature", type=float, default=DEFAULTS["temperature"], help="0 = greedy")
    p.add_argument("--top-k", type=int, default=DEFAULTS["top_k"], help="0 disables top-k")
    p.add_argument("--top-p", type=float, default=DEFAULTS["top_p"], help="1 disables top-p")
    p.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    p.add_argument("--dtype", choices=sorted(DTYPES), default=DEFAULTS["dtype"])
    p.add_argument("--device", default="auto")
    p.add_argument("--no-cache", action="store_true", help="reference: recompute the whole prefix every step")
    args = p.parse_args(argv)
    if args.max_new_tokens < 1:
        p.error("--max-new-tokens must be positive")

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = load_model(args.checkpoint, device)
    gen = ChatGenerator(model, device, args.dtype, args.temperature, args.top_k, args.top_p, args.seed,
                        use_cache=not args.no_cache)
    settings = {"checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256_file(args.checkpoint),
                "condition": args.condition, "max_new_tokens": args.max_new_tokens,
                "temperature": args.temperature, "top_k": args.top_k, "top_p": args.top_p,
                "seed": args.seed, "dtype": args.dtype, "device": str(device),
                "kv_cache": "none" if args.no_cache else "sdpa",
                "generator_sha256": sha256_file(Path(__file__)),
                "chat_template_sha256": sha256_file(Path(chat_template.__file__))}

    if args.prompt is not None:
        t0 = time.perf_counter()
        res = generate_reply(gen, [{"role": "user", "content": args.prompt}], args.condition,
                             args.max_new_tokens)
        res["seconds"] = time.perf_counter() - t0
        print(json.dumps({**settings, **res}, indent=2, ensure_ascii=False))
        return 0

    if args.out is None:
        p.error("--in requires --out")
    rows = [json.loads(line) for line in open(args.inp, encoding="utf-8") if line.strip()]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for i, row in enumerate(rows):
            t0 = time.perf_counter()
            res = generate_reply(gen, row["messages"], args.condition, args.max_new_tokens)
            res["seconds"] = time.perf_counter() - t0
            f.write(json.dumps({"id": row.get("id", i), **res}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{i + 1}/{len(rows)} {res['stop_reason']} {res['new_tokens']} tok "
                  f"{res['seconds']:.1f}s", flush=True)
    args.out.with_suffix(".settings.json").write_text(
        json.dumps({**settings, "input": str(args.inp), "input_sha256": sha256_file(args.inp),
                    "rows": len(rows)}, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
