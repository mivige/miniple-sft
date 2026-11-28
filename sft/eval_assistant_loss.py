"""Held-out assistant-token loss of a MiniPLE checkpoint (owner: P3).

Deliberately independent of the SFT trainer (sft_train.py, sft/sft_data.py):
it shares only sft.chat_template.render() and model.py, so agreement with
P2's `sft_train.py --eval-only` is a real cross-check, not the same code twice.

Convention (agreed with P1/P2):
    ids, mask = render(messages)          # mask aligned with ids
    x = ids[:-1]   y = ids[1:]            # loss on y where mask[1:] == 1
    loss = sum of CE over every loss position of the whole split
           / number of loss positions     # token-weighted, NOT a mean of per-conversation means

Implementation choices (different from the trainer on purpose):
    - one conversation per forward pass (batch 1): no packing and no padding at all;
    - logits from the model's ordinary output path (tied embedding), full vocabulary,
      cast to FP32 before the CE; sums accumulated in FP64;
    - default precision FP32 (no autocast, matmul precision "highest").

The macro mean over conversations and a per-source breakdown are reported as
secondary diagnostics under their own names; the headline number is the
token-weighted `assistant_token_loss`.

Only load trusted instructor/self-produced checkpoints (pickle).

Example:
    python sft/eval_assistant_loss.py --checkpoint final.pt --data data/sft/dev.jsonl \\
        --expected-sha256 b6138e9e... --out runs/eval/pilot150k_lr0.3x_dev_loss.json
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import MiniPLE, MiniPLEConfig  # noqa: E402
from sft import chat_template  # noqa: E402
from sft.checkpoint_io import load_trusted_checkpoint  # noqa: E402

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def verify_against_manifest(data_path: Path, manifest_path: Path | None) -> dict:
    """SHA256 of the JSONL, checked against P1's manifest.json when one is given/found."""
    digest = sha256_file(data_path)
    info = {"data": str(data_path), "data_sha256": digest, "manifest": None}
    if manifest_path is None:
        return info
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest.get("files", {}).get(data_path.name, {}).get("sha256")
    if expected is None:
        raise ValueError(f"{manifest_path} has no sha256 for {data_path.name}")
    if expected != digest:
        raise ValueError(f"SHA256 mismatch for {data_path}: manifest {expected}, file {digest}. "
                         "Use the exact frozen data; never edit the manifest.")
    info.update(manifest=str(manifest_path), manifest_sha256=sha256_file(manifest_path),
                dataset=manifest.get("dataset", {}).get("name"),
                dataset_revision=manifest.get("dataset", {}).get("revision"),
                chat_template_version=manifest.get("chat_template", {}).get("version"))
    return info


def read_conversations(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def shifted_targets(messages: list[dict]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return x = ids[:-1], the positions j of x whose target ids[j+1] has loss, and those targets."""
    ids, mask = chat_template.render(messages)
    if not chat_template.fits(ids):
        raise ValueError(f"conversation of {len(ids)} tokens exceeds {chat_template.MAX_LEN}")
    ids_t = torch.tensor(ids, dtype=torch.long)
    mask_t = torch.tensor(mask, dtype=torch.bool)
    x, y = ids_t[:-1], ids_t[1:]
    positions = torch.nonzero(mask_t[1:], as_tuple=False).flatten()
    if positions.numel() == 0:
        raise ValueError("conversation has no assistant-token targets (all-zero loss mask)")
    return x, positions, y[positions]


@torch.no_grad()
def score_conversation(model: MiniPLE, messages: list[dict], device: torch.device,
                       dtype: torch.dtype) -> tuple[float, int]:
    """Sum of full-vocabulary CE over the assistant targets of one conversation, and their count."""
    x, positions, targets = shifted_targets(messages)
    x = x.unsqueeze(0).to(device)
    ctx = nullcontext() if dtype == torch.float32 else torch.autocast(device.type, dtype=dtype)
    with ctx:
        hidden = model._decoder(x)[0]
        selected = hidden.index_select(0, positions.to(device))
        logits = F.linear(selected, model.token_embedding.weight)
    ce = F.cross_entropy(logits.float(), targets.to(device), reduction="sum")
    return float(ce.double()), int(positions.numel())


def evaluate(model: MiniPLE, rows: list[dict], device: torch.device, dtype: torch.dtype,
             per_conversation: list | None = None, log_every: int = 200) -> dict:
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    macro = []
    by_source = defaultdict(lambda: [0.0, 0, 0])
    t0 = time.perf_counter()
    try:
        for i, row in enumerate(rows):
            ce_sum, n = score_conversation(model, row["messages"], device, dtype)
            if not math.isfinite(ce_sum):
                raise FloatingPointError(f"non-finite loss on conversation {row.get('id', i)}")
            total += ce_sum
            count += n
            macro.append(ce_sum / n)
            src = by_source[row.get("source", "unknown")]
            src[0] += ce_sum
            src[1] += n
            src[2] += 1
            if per_conversation is not None:
                per_conversation.append({"index": i, "id": row.get("id"), "source": row.get("source"),
                                         "loss_tokens": n, "ce_sum": ce_sum})
            if log_every and (i + 1) % log_every == 0:
                print(f"{i + 1}/{len(rows)} conversations, running loss {total / count:.5f}, "
                      f"{time.perf_counter() - t0:.1f}s", flush=True)
    finally:
        model.train(was_training)
    return {
        "assistant_token_loss": total / count,
        "loss_tokens": count,
        "conversations": len(rows),
        "ce_sum": total,
        "perplexity": math.exp(min(total / count, 50.0)),
        "macro_mean_per_conversation_loss": sum(macro) / len(macro),
        "by_source": {k: {"assistant_token_loss": v[0] / v[1], "loss_tokens": v[1], "conversations": v[2]}
                      for k, v in sorted(by_source.items())},
        "seconds": time.perf_counter() - t0,
    }


def load_model(path: Path, device: torch.device) -> tuple[MiniPLE, dict]:
    state = load_trusted_checkpoint(path)
    cfg = MiniPLEConfig.from_checkpoint(dict(state["model_config"]))
    if cfg.vocab_size != 32768 or cfg.max_seq_len < chat_template.MAX_LEN - 1:
        raise ValueError("expected the course vocabulary (32768) and a 2048-token context")
    cfg.attn_backend = "sdpa"  # same backend on every GPU generation (no FlashAttention on Turing)
    cfg.loss_backend = "chunked"  # unused: logits are computed explicitly above
    cfg.gradient_checkpointing = False
    model = MiniPLE(cfg)
    model.load_state_dict(state["model"], strict=True)
    sft_meta = state.get("sft")
    info = {"has_sft_metadata": sft_meta is not None,
            "checkpoint_keys": sorted(state.keys())}
    if isinstance(sft_meta, dict):
        info["sft_metadata_keys"] = sorted(sft_meta.keys())
        for key in ("base_sha256", "base_checkpoint_sha256", "run_fingerprint", "seed"):
            if key in sft_meta:
                info[key] = sft_meta[key]
    del state
    return model.to(device), info


def git_state() -> dict:
    def git(*cmd):
        try:
            return subprocess.run(["git", *cmd], cwd=ROOT, capture_output=True, text=True,
                                  check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    status = git("status", "--porcelain", "--", "sft", "model.py", "tokenizer_utils.py")
    return {"commit": git("rev-parse", "HEAD"),
            # tracked changes or untracked files in the code this evaluator depends on
            "dirty": bool(status) if status is not None else None,
            "status": status.splitlines() if status else [],
            "evaluator_sha256": sha256_file(Path(__file__)),
            "model_py_sha256": sha256_file(ROOT / "model.py")}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, default=ROOT / "data" / "sft" / "dev.jsonl")
    p.add_argument("--manifest", type=Path, default=None,
                   help="P1's manifest.json (default: next to --data if present)")
    p.add_argument("--no-manifest", action="store_true", help="skip the manifest check (recorded)")
    p.add_argument("--expected-sha256", default=None, help="fail unless the checkpoint has this SHA256")
    p.add_argument("--dtype", choices=sorted(DTYPES), default="fp32")
    p.add_argument("--device", default="auto")
    p.add_argument("--max-conversations", type=int, default=None,
                   help="smoke test only: the result is marked complete=false")
    p.add_argument("--out", type=Path, default=None, help="JSON result")
    p.add_argument("--per-conversation-out", type=Path, default=None,
                   help="JSONL with ce_sum and loss_tokens per conversation (for diffing)")
    args = p.parse_args(argv)

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    dtype = DTYPES[args.dtype]
    if device.type == "cpu" and dtype != torch.float32:
        p.error("on CPU use --dtype fp32")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    manifest = None if args.no_manifest else (args.manifest or args.data.parent / "manifest.json")
    if manifest is not None and not manifest.exists():
        if args.manifest is not None:
            p.error(f"{manifest} not found")
        manifest = None
    data_info = verify_against_manifest(args.data, manifest)

    ckpt_sha = sha256_file(args.checkpoint)
    if args.expected_sha256 and ckpt_sha != args.expected_sha256.lower():
        raise ValueError(f"checkpoint SHA256 {ckpt_sha} != expected {args.expected_sha256}")

    rows = read_conversations(args.data)
    complete = args.max_conversations is None or args.max_conversations >= len(rows)
    if not complete:
        rows = rows[:args.max_conversations]

    model, ckpt_info = load_model(args.checkpoint, device)
    per_conv = [] if args.per_conversation_out else None
    result = evaluate(model, rows, device, dtype, per_conv)
    result.update({
        "metric": "token-weighted mean full-vocabulary CE on assistant targets (mask[1:] == 1)",
        "complete": complete,
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": ckpt_sha, "checkpoint_info": ckpt_info,
        "data_info": data_info,
        "chat_template_sha256": sha256_file(Path(chat_template.__file__)),
        "tokenizer_sha256": sha256_file(chat_template.TOKENIZER_PATH),
        "dtype": args.dtype, "autocast": dtype != torch.float32, "matmul_precision": "highest",
        "attn_backend": "sdpa", "batch": "1 conversation per forward, no padding",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "torch": torch.__version__, "python": platform.python_version(),
        "git": git_state(), "command": " ".join(sys.argv),
    })
    print(json.dumps({k: result[k] for k in ("assistant_token_loss", "loss_tokens", "conversations",
                                             "dtype", "device_name", "complete", "seconds")}, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if per_conv is not None:
        args.per_conversation_out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.per_conversation_out, "w", encoding="utf-8") as f:
            for r in per_conv:
                f.write(json.dumps(r) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
