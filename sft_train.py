"""Supervised fine-tuning of the 50B MiniPLE base model (Track E, owner: P2).

What this script does (details and rationale in docs/SFT_TRAINER.md):
- loads ONLY the model weights and config of the base checkpoint (SHA256 checked
  against baselines/manifest.json); optimizer, schedule, RNG and loader state of
  the pretraining run are ignored. A fresh MuonAdamW (muon.py groups) and a fresh
  warmup -> stable -> linear cooldown schedule (train.wsd_lr) are created;
- full fine-tuning: every parameter is trainable, no adapters, so the model is
  the unchanged 146,496,016-parameter architecture;
- one conversation per row, right padding, length bucketing inside each update,
  no packing (sft/sft_data.py);
- loss: summed cross-entropy over loss positions, divided by the number of loss
  positions of the WHOLE optimizer update (not per microbatch). Accumulated
  microbatches therefore give the same gradient as one big batch;
- checkpoints: periodic atomic latest.pt with everything needed to resume
  (auto-resume on start, SIGUSR1/SIGTERM -> save and exit 0 for SLURM chains);
  final.pt in the format of the supplied checkpoints ("model" + "model_config")
  plus "sft" metadata, so evaluators load it exactly like the base model.

Cluster notes (docs/CLUSTER.md): Quadro RTX 6000 = Turing (sm_75): FP16 autocast
with GradScaler, no BF16, no FlashAttention-2 (PyTorch SDPA instead), Muon's
Newton-Schulz in FP16.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import logging
import math
import os
from pathlib import Path
import platform
import random
import signal
import socket
import subprocess
import sys
import time

import numpy as np
import torch

import muon
from model import MiniPLE, MiniPLEConfig
from muon import MuonAdamW
from sft import chat_template
from sft.sft_data import (
    LOSS_MODES, Microbatch, SFTSplit, collate, load_split, plan_epoch, sha256_file, sha256_json,
    split_microbatches, subset_indices, template_fingerprint, verify_data_dir,
)
from train import autocast_context, wsd_lr

REPO = Path(__file__).resolve().parent
DEFAULT_BASE = REPO / "baselines" / "50b" / "final_l3_mix.pt"
BASE_MANIFEST = REPO / "baselines" / "manifest.json"
BASE_MANIFEST_KEY = "50b/final_l3_mix.pt"
SIZE_BAND = (131_846_415, 161_145_617)
FORMAT_VERSION = 1
SUBSET_SEED = 0  # fixed train/dev subsets for pilots, independent of --seed
# Special ids 32759-32767; the four used by the chat template are re-initialized
# (docs/SFT_TRAINER.md, "Chat-token embeddings").
SPECIAL_IDS = range(chat_template.BOS_ID, chat_template.BOS_ID + 9)
CHAT_TOKEN_IDS = (chat_template.USER_START_ID, chat_template.USER_END_ID,
                  chat_template.ASSISTANT_START_ID, chat_template.ASSISTANT_END_ID)
CHAT_INIT_NOISE = 0.1

log = logging.getLogger("sft_train")
_STOP_SIGNAL: int | None = None


class EmptyLossMaskError(ValueError):
    """An optimizer update has no position with loss_mask = 1."""


def _request_stop(signum, _frame):
    global _STOP_SIGNAL
    _STOP_SIGNAL = signum


def slurm_cpus() -> int:
    return max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="SFT of the 50B MiniPLE base model (Track E)")
    p.add_argument("--data-dir", type=Path, required=True,
                   help="Directory with {train,dev,test}.jsonl + manifest.json (mock or real)")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="Run directory (required for training); resumed automatically if it has latest.pt")
    p.add_argument("--cache-dir", type=Path, default=None,
                   help="Rendered-token cache (default: <data-dir>/cache)")
    p.add_argument("--workers", type=int, default=slurm_cpus(),
                   help="Processes used to render conversations (default: SLURM_CPUS_PER_TASK)")
    p.add_argument("--base-checkpoint", type=Path, default=DEFAULT_BASE)
    p.add_argument("--base-sha256", default=None,
                   help=f"Expected base SHA256 (default: {BASE_MANIFEST_KEY} in baselines/manifest.json)")

    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--prepare-cache-only", action="store_true",
                      help="Verify data, render train/dev/test into the cache, exit (CPU job)")
    mode.add_argument("--eval-only", action="store_true",
                      help="Print the assistant-token loss of --eval-checkpoint (default: base) and exit")
    p.add_argument("--eval-checkpoint", type=Path, default=None)
    p.add_argument("--eval-split", choices=("dev", "test"), default="dev")
    p.add_argument("--eval-output", type=Path, default=None, help="Write the --eval-only result as JSON")

    p.add_argument("--chat-token-init", choices=("mean", "keep"), default="mean",
                   help="mean: before training, set the 4 chat-token rows (ids 32760-32763) of the token "
                        "and PLE embeddings to the mean ordinary row + small noise (they are untrained in "
                        "the 50B checkpoint); keep: leave the base rows unchanged")
    p.add_argument("--loss-on", choices=LOSS_MODES, default="assistant",
                   help="assistant: loss_mask from render(); all: every non-padding target")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-train-conversations", type=int, default=0,
                   help="Fixed random subset of train (pilots/checks); 0 = all")
    p.add_argument("--tokens-per-update", type=int, default=65_536,
                   help="Non-padding input tokens per optimizer update (updates close at >= this)")
    p.add_argument("--microbatch-tokens", type=int, default=16_384,
                   help="Max padded positions (rows x length) per microbatch; memory knob only")
    p.add_argument("--eval-microbatch-tokens", type=int, default=32_768)
    p.add_argument("--pad-multiple", type=int, default=64)

    p.add_argument("--lr", type=float, default=6e-5, help="AdamW peak LR (embeddings, norms, sinks)")
    p.add_argument("--muon-lr", type=float, default=8e-5, help="Muon peak LR (hidden matrices)")
    p.add_argument("--weight-decay", type=float, default=0.0, help="Muon weight decay")
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--muon-momentum", type=float, default=0.95)
    p.add_argument("--muon-ns-steps", type=int, default=5)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--warmup-frac", type=float, default=0.02, help="Linear warmup, fraction of updates")
    p.add_argument("--cooldown-frac", type=float, default=0.3,
                   help="Final fraction of updates with linear decay to 0")
    p.add_argument("--max-steps", type=int, default=0,
                   help="DEBUG: shorten the run to this many updates (schedule fitted to it; recorded)")

    p.add_argument("--eval-interval", type=int, default=500, help="Dev evaluation every N updates (0: start/end only)")
    p.add_argument("--eval-conversations", type=int, default=0, help="Fixed dev subset; 0 = whole dev split")
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--save-every-minutes", type=float, default=30.0)
    p.add_argument("--save-epoch-checkpoints", action="store_true",
                   help="Also write model-only epoch<k>.pt at every epoch end")
    p.add_argument("--keep-latest", action="store_true", help="Keep latest.pt after the final save")
    p.add_argument("--no-resume", action="store_true", help="Fail instead of resuming an existing latest.pt")
    p.add_argument("--allow-code-change", action="store_true",
                   help="Allow resuming with a different git commit/diff (recorded in metadata)")

    p.add_argument("--device", default="auto", help="auto, cuda, cpu")
    p.add_argument("--dtype", choices=("auto", "fp16", "bf16", "fp32"), default="auto",
                   help="auto: bf16 on sm_80+, fp16 on older CUDA (Turing), fp32 on CPU")
    p.add_argument("--attn", choices=("auto", "sdpa", "flash"), default="auto",
                   help="auto: FlashAttention only on sm_80+ when installed, else SDPA")
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--ce-chunk-size", type=int, default=2048)
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args(argv)

    positive = ("epochs", "tokens_per_update", "microbatch_tokens", "eval_microbatch_tokens",
                "pad_multiple", "log_interval", "ce_chunk_size", "workers", "muon_ns_steps")
    for name in positive:
        if getattr(args, name) <= 0:
            raise SystemExit(f"--{name.replace('_', '-')} must be positive")
    if not 0 <= args.warmup_frac < 1 or not 0 <= args.cooldown_frac <= 1 \
            or args.warmup_frac + args.cooldown_frac > 1:
        raise SystemExit("need 0 <= warmup-frac, cooldown-frac and warmup-frac + cooldown-frac <= 1")
    if not (args.prepare_cache_only or args.eval_only) and args.out_dir is None:
        raise SystemExit("--out-dir is required for training")
    return args


# --------------------------------------------------------------------------- setup

def setup_logging(out_dir: Path | None) -> None:
    handlers = [logging.StreamHandler(sys.stdout)]
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(out_dir / "train.log"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=handlers, force=True)


def choose_device(spec: str, needs_gpu: bool = True) -> torch.device:
    if spec != "auto":
        return torch.device(spec)
    # A SLURM job without --gres has no CUDA_VISIBLE_DEVICES and would see every GPU
    # of a shared node, including other users' ones: never touch CUDA in that case.
    if not needs_gpu or ("SLURM_JOB_ID" in os.environ and not os.environ.get("CUDA_VISIBLE_DEVICES")):
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cuda_capability(device: torch.device) -> tuple[int, int] | None:
    return torch.cuda.get_device_capability(device) if device.type == "cuda" else None


def choose_dtype(spec: str, device: torch.device) -> torch.dtype:
    if spec != "auto":
        return {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[spec]
    if device.type != "cuda":
        return torch.float32
    # torch.cuda.is_bf16_supported() is True on Turing through slow emulation.
    return torch.bfloat16 if cuda_capability(device) >= (8, 0) else torch.float16


def choose_attn(spec: str, device: torch.device) -> str:
    if spec != "auto":
        return spec
    from attention_sinks import FLASH_ATTN_AVAILABLE
    cap = cuda_capability(device)
    return "flash" if FLASH_ATTN_AVAILABLE and cap is not None and cap >= (8, 0) else "sdpa"


def log_environment(args, device: torch.device, dtype: torch.dtype) -> dict:
    env = {
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "numpy": np.__version__,
        "device": str(device),
        "dtype": str(dtype),
        "threads": torch.get_num_threads(),
    }
    if device.type == "cuda":
        env["gpu"] = torch.cuda.get_device_name(device)
        env["gpu_capability"] = list(torch.cuda.get_device_capability(device))
        env["gpu_count_visible"] = torch.cuda.device_count()
        env["arch_list"] = torch.cuda.get_arch_list()
    for key, value in env.items():
        log.info("env %s: %s", key, value)
    log.info("args: %s", json.dumps({k: str(v) for k, v in vars(args).items()}))
    return env


def git_state(out_dir: Path | None) -> dict:
    def git(*cmd):
        try:
            return subprocess.run(["git", *cmd], cwd=REPO, capture_output=True, text=True,
                                  check=True).stdout
        except Exception:
            return None
    diff = git("diff", "HEAD") or ""
    state = {
        "commit": (git("rev-parse", "HEAD") or "").strip() or None,
        "dirty_files": (git("status", "--porcelain") or "").splitlines(),
        "diff_sha256": sha256_json(diff),
    }
    if out_dir is not None and diff:
        path = out_dir / f"git_diff_{state['diff_sha256'][:12]}.patch"
        path.write_text(diff, encoding="utf-8")
        state["diff_file"] = path.name
    return state


class RunLock:
    """Exclusive advisory lock on <out_dir>/run.lock (released by the OS if the job dies)."""

    def __init__(self, out_dir: Path):
        self.path = out_dir / "run.lock"
        self.handle = None

    def __enter__(self):
        self.handle = open(self.path, "a+")
        try:
            import fcntl
            fcntl.lockf(self.handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:
            pass  # non-POSIX development machine
        except OSError as exc:
            raise RuntimeError(f"{self.path} is locked: another job is using this run directory") from exc
        self.handle.seek(0)
        self.handle.truncate()
        self.handle.write(f"{socket.gethostname()} pid={os.getpid()} job={os.environ.get('SLURM_JOB_ID')}\n")
        self.handle.flush()
        return self

    def __exit__(self, *exc):
        self.handle.close()


def log_event(out_dir: Path, event: str, **values) -> None:
    """Append one JSON record to metrics.jsonl (non-finite floats become null)."""
    def clean(v):
        if isinstance(v, float) and not math.isfinite(v):
            return None
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        return v
    record = {"time_unix": time.time(), "event": event, **clean(values)}
    with (out_dir / "metrics.jsonl").open("a") as f:
        f.write(json.dumps(record, allow_nan=False, default=str) + "\n")


# --------------------------------------------------------------------------- model

def expected_base_sha256(args) -> str:
    if args.base_sha256:
        return args.base_sha256
    manifest = json.loads(BASE_MANIFEST.read_text())
    return manifest[BASE_MANIFEST_KEY]["sha256"]


def load_weights(path: Path, expected_sha256: str | None) -> tuple[dict, dict, str]:
    """Return (model state_dict, model_config dict, sha256). Nothing else is used.

    Only trusted instructor/self-produced checkpoints (pickle).
    """
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download it with: python3 scripts/download_checkpoints.py --checkpoint 50b")
    digest = sha256_file(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"SHA256 mismatch for {path}: expected {expected_sha256}, got {digest}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state, config = ckpt["model"], dict(ckpt["model_config"])
    del ckpt  # optimizer / schedule / RNG / loader state are deliberately discarded
    return state, config, digest


def build_model(state: dict, base_config: dict, args, device: torch.device) -> MiniPLE:
    cfg = MiniPLEConfig.from_checkpoint(dict(base_config))
    # Runtime-only fields; the saved checkpoints keep the base config unchanged.
    cfg.attn_backend = choose_attn(args.attn, device)
    cfg.loss_backend = "chunked"
    cfg.gradient_checkpointing = args.grad_checkpointing
    cfg.ce_chunk_size = args.ce_chunk_size
    model = MiniPLE(cfg)
    model.load_state_dict(state, strict=True)
    return model.to(device)


@torch.no_grad()
def init_chat_tokens(model: MiniPLE, seed: int, noise: float = CHAT_INIT_NOISE) -> dict:
    """Re-initialize the chat-token rows that pretraining never trained.

    For the tied token embedding and the PLE table, each row in CHAT_TOKEN_IDS
    becomes mean(ordinary rows) + N(0, (noise * per-dimension std)^2), where the
    ordinary rows exclude all special ids (SPECIAL_IDS). The mean keeps the tied
    output logit of these tokens at an average level (no softmax spike); the noise
    makes the four tokens distinct. Nothing else in the model changes.
    """
    gen = torch.Generator().manual_seed(seed)
    ids = list(CHAT_TOKEN_IDS)
    report = {"token_ids": ids, "noise": noise, "seed": seed}
    for name, weight in (("token_embedding", model.token_embedding.weight),
                         ("ple_embedding", model.ple_embedding.weight)):
        w = weight.data
        ordinary = torch.ones(w.shape[0], dtype=torch.bool, device=w.device)
        ordinary[list(SPECIAL_IDS)] = False
        rows = w[ordinary].float()
        mean, std = rows.mean(0), rows.std(0)
        before = w[ids].float().norm(dim=1).tolist()
        sample = torch.randn((len(ids), w.shape[1]), generator=gen).to(w.device) * std * noise
        w[ids] = (mean + sample).to(w.dtype)
        report[name] = {"norm_before": before, "norm_after": w[ids].float().norm(dim=1).tolist(),
                        "mean_row_norm": float(mean.norm()),
                        "ordinary_row_norm_mean": float(rows.norm(dim=1).mean())}
    return report


def parameter_inventory(model: MiniPLE) -> dict:
    params = list(model.parameters())  # tied embedding/output weight is listed once
    total = sum(p.numel() for p in params)
    trainable = sum(p.numel() for p in params if p.requires_grad)
    sinks = sum(b.attn.sink_logits.numel() for b in model.blocks)
    inv = {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
        "adapters": 0,
        "deployed": total,
        "token_embedding_tied_output": model.token_embedding.weight.numel(),
        "ple_embedding": model.ple_embedding.weight.numel(),
        "attention_sinks": sinks,
        "size_band": list(SIZE_BAND),
        "in_size_band": SIZE_BAND[0] <= total <= SIZE_BAND[1],
        "method": "full fine-tuning (no adapters)",
    }
    return inv


# --------------------------------------------------------------------------- loss / update

def to_device(mb: Microbatch, device: torch.device):
    def move(t):
        if device.type == "cuda":
            return t.pin_memory().to(device, non_blocking=True)
        return t.to(device)
    return move(mb.x), move(mb.loss_index), move(mb.targets)


def masked_ce_sum(model: MiniPLE, mb: Microbatch, device: torch.device) -> torch.Tensor:
    """Sum (not mean) of full-vocabulary CE over the microbatch's loss positions."""
    x, index, targets = to_device(mb, device)
    hidden = model._decoder(x)
    selected = hidden.reshape(-1, hidden.size(-1)).index_select(0, index)
    mean = model._chunked_linear_cross_entropy(
        selected, model.token_embedding.weight, targets, model.cfg.ce_chunk_size)
    return mean * index.numel()


def train_update(model, optimizer, scaler, microbatches: list[Microbatch], device, dtype,
                 grad_clip: float) -> dict:
    """One optimizer update = mean CE over all loss positions of all its microbatches."""
    n_loss = sum(mb.loss_tokens for mb in microbatches)
    if n_loss == 0:
        raise EmptyLossMaskError("optimizer update has no loss positions (loss_mask all zero)")
    loss_sum = torch.zeros((), device=device, dtype=torch.float32)
    for mb in microbatches:
        if mb.loss_tokens == 0:
            continue  # contributes exactly zero loss and zero gradient
        with autocast_context(device, dtype):
            part = masked_ce_sum(model, mb, device)
        loss_sum += part.detach().float()
        scaler.scale(part / n_loss).backward()
    scaler.unscale_(optimizer)
    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), grad_clip, foreach=(device.type == "cuda"))
    grad_norm = float(grad_norm)  # one synchronization per update
    finite = math.isfinite(grad_norm)
    if not finite and not scaler.is_enabled():
        raise FloatingPointError(f"non-finite gradient norm {grad_norm} without loss scaling")
    scaler.step(optimizer)  # skipped by GradScaler if FP16 gradients overflowed
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    return {"loss_sum": loss_sum, "loss_tokens": n_loss, "grad_norm": grad_norm,
            "skipped": not finite}


@torch.no_grad()
def evaluate_loss(model, split: SFTSplit, indices: np.ndarray, microbatch_tokens: int,
                  pad_multiple: int, device, dtype, loss_on: str = "assistant") -> tuple[float, int]:
    """Mean CE over assistant-token targets (loss_mask) of `indices`; padding excluded."""
    was_training = model.training
    model.eval()
    total = torch.zeros((), device=device, dtype=torch.float64)
    count = 0
    try:
        for rows, pad_len in split_microbatches(indices, split.input_lengths, microbatch_tokens,
                                                pad_multiple):
            mb = collate(split, rows, pad_len, loss_on)
            if mb.loss_tokens == 0:
                continue
            with autocast_context(device, dtype):
                part = masked_ce_sum(model, mb, device)
            total += part.double()
            count += mb.loss_tokens
    finally:
        model.train(was_training)
    if count == 0:
        raise EmptyLossMaskError("evaluation set has no loss positions")
    return float(total) / count, count


def make_optimizer(model, args) -> MuonAdamW:
    return MuonAdamW(model, lr=args.lr, muon_lr=args.muon_lr, weight_decay=args.weight_decay,
                     betas=(args.beta1, args.beta2), momentum=args.muon_momentum,
                     ns_steps=args.muon_ns_steps, compile_ns=False)


def schedule_for(total_steps: int, args) -> dict:
    warmup = max(1, round(args.warmup_frac * total_steps))
    cooldown = round(args.cooldown_frac * total_steps)
    return {"total_steps": total_steps, "warmup_steps": warmup,
            "stable_end_step": total_steps - cooldown, "cooldown_steps": cooldown,
            "shape": "linear warmup -> constant -> linear decay to 0 (train.wsd_lr)"}


def lr_factor(step: int, sched: dict) -> float:
    return wsd_lr(step, sched["total_steps"], sched["stable_end_step"], 1.0, sched["warmup_steps"])


# --------------------------------------------------------------------------- checkpoints

def atomic_torch_save(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def rng_state() -> dict:
    state = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state: dict, device: torch.device) -> None:
    torch.set_rng_state(state["torch"].cpu())
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if device.type == "cuda" and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def last_logged_step(out: Path) -> int:
    """Highest update number with a "train" record in metrics.jsonl (0 if none)."""
    path = out / "metrics.jsonl"
    last = 0
    if path.exists():
        with path.open() as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a line cut by a hard kill
                if rec.get("event") == "train":
                    last = max(last, int(rec.get("step", 0)))
    return last


def write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# --------------------------------------------------------------------------- main

def eval_only(args, data_info, splits, device, dtype) -> None:
    path = args.eval_checkpoint or args.base_checkpoint
    expected = expected_base_sha256(args) if path.resolve() == args.base_checkpoint.resolve() else None
    state, config, digest = load_weights(path, expected)
    model = build_model(state, config, args, device)
    del state
    split = splits[args.eval_split]
    indices = subset_indices(len(split), args.eval_conversations, SUBSET_SEED)
    t0 = time.perf_counter()
    loss, n = evaluate_loss(model, split, indices, args.eval_microbatch_tokens, args.pad_multiple,
                            device, dtype)
    result = {"checkpoint": str(path), "checkpoint_sha256": digest, "split": args.eval_split,
              "conversations": len(indices), "loss_tokens": n, "assistant_token_loss": loss,
              "perplexity": math.exp(min(loss, 50)), "dtype": str(dtype), "device": str(device),
              "data": data_info, "seconds": time.perf_counter() - t0}
    log.info("eval-only: %s", json.dumps(result))
    if args.eval_output:
        write_json(args.eval_output, result)


def run_fingerprint(args, base_sha: str, data_info: dict, dtype: torch.dtype) -> tuple[str, dict]:
    """Everything that defines the run's numbers; resuming requires an exact match."""
    keys = ("chat_token_init", "loss_on", "epochs", "max_train_conversations", "tokens_per_update", "pad_multiple",
            "lr", "muon_lr", "weight_decay", "beta1", "beta2", "muon_momentum", "muon_ns_steps",
            "grad_clip", "warmup_frac", "cooldown_frac", "max_steps", "eval_interval",
            "eval_conversations", "seed")
    spec = {k: getattr(args, k) for k in keys}
    spec.update(base_sha256=base_sha, data_files=data_info["files"],
                data_manifest_sha256=data_info["manifest_sha256"],
                template=template_fingerprint(), dtype=str(dtype), format=FORMAT_VERSION)
    return sha256_json(spec), spec


def main(argv=None) -> int:
    args = parse_args(argv)
    for sig in ("SIGUSR1", "SIGTERM"):
        if hasattr(signal, sig):
            signal.signal(getattr(signal, sig), _request_stop)
    torch.set_num_threads(slurm_cpus())
    training = not (args.prepare_cache_only or args.eval_only)
    setup_logging(args.out_dir if training else None)
    process_start = time.perf_counter()

    device = choose_device(args.device, needs_gpu=not args.prepare_cache_only)
    dtype = choose_dtype(args.dtype, device)
    env = log_environment(args, device, dtype)
    if device.type == "cuda" and cuda_capability(device) < (8, 0):
        muon.NS_CUDA_DTYPE = torch.float16  # no native BF16 on Turing
    if device.type == "cuda" and dtype == torch.bfloat16 and cuda_capability(device) < (8, 0):
        log.warning("BF16 on a pre-Ampere GPU is emulated and slow; use --dtype fp16")

    needed = ("train", "dev", "test") if args.prepare_cache_only else \
        (args.eval_split,) if args.eval_only else ("train", "dev")
    data_info = verify_data_dir(args.data_dir, needed)
    cache_dir = args.cache_dir or args.data_dir / "cache"
    splits = {name: load_split(args.data_dir, name, data_info["files"][f"{name}.jsonl"], cache_dir,
                               args.workers, log.info) for name in needed}
    for name, split in splits.items():
        log.info("%s: %d conversations, %d input tokens, %d assistant loss tokens", name, len(split),
                 int(split.input_lengths.sum()), int(split.loss_counts("assistant").sum()))
    if args.prepare_cache_only:
        log.info("cache ready in %s", cache_dir)
        return 0
    if args.eval_only:
        eval_only(args, data_info, splits, device, dtype)
        return 0

    out = args.out_dir
    with RunLock(out):
        return train(args, out, device, dtype, env, data_info, splits, process_start)


def train(args, out: Path, device, dtype, env, data_info, splits, process_start) -> int:
    metadata_path = out / "metadata.json"
    if metadata_path.exists() and json.loads(metadata_path.read_text()).get("status") == "complete":
        log.info("run already complete (%s); nothing to do", metadata_path)
        return 0

    base_sha_expected = expected_base_sha256(args)
    fingerprint, spec = run_fingerprint(args, base_sha_expected, data_info, dtype)
    git = git_state(out)
    latest = out / "latest.pt"
    resume = latest.exists()
    if resume and args.no_resume:
        raise RuntimeError(f"{latest} exists and --no-resume was given; use a fresh --out-dir")

    config_path = out / "config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text())
        if previous["fingerprint"] != fingerprint:
            changed = sorted(k for k in spec if previous["spec"].get(k) != spec[k])
            raise RuntimeError(f"{out} belongs to a different run configuration (changed: {changed}). "
                               "Use a fresh --out-dir; do not edit config.json.")
        same_code = (previous["git"]["commit"], previous["git"]["diff_sha256"]) == \
            (git["commit"], git["diff_sha256"])
        if not same_code and not args.allow_code_change:
            raise RuntimeError("code (git commit/diff) differs from the run's first segment; "
                               "pass --allow-code-change to accept and record it")
    else:
        write_json(config_path, {"fingerprint": fingerprint, "spec": spec, "git": git,
                                 "args": vars(args), "created_unix": time.time()})

    # ---- model: weights + config only; optimizer and schedule are new.
    if resume:
        ckpt = torch.load(latest, map_location="cpu", weights_only=False)
        if ckpt["fingerprint"] != fingerprint:
            raise RuntimeError(f"{latest} fingerprint does not match this configuration")
        base_config, base_sha = ckpt["model_config"], ckpt["base_sha256"]
        chat_init = ckpt.get("chat_init")
        model = build_model(ckpt["model"], base_config, args, device)
    else:
        state, base_config, base_sha = load_weights(args.base_checkpoint, base_sha_expected)
        model = build_model(state, base_config, args, device)
        del state
        chat_init = None
        if args.chat_token_init == "mean":
            chat_init = init_chat_tokens(model, args.seed)
            log.info("chat-token rows re-initialized: %s", json.dumps(chat_init))
    inventory = parameter_inventory(model)
    log.info("parameters: %s", json.dumps(inventory))
    if not inventory["in_size_band"]:
        raise RuntimeError("model outside the 131,846,415-161,145,617 parameter band")
    optimizer = make_optimizer(model, args)
    for group in optimizer.param_groups:
        log.info("optimizer %s: %d tensors, %d parameters, peak lr %g", group["kind"],
                 len(group["params"]), sum(p.numel() for p in group["params"]), group["initial_lr"])
    scaler = torch.amp.GradScaler(device.type, enabled=(dtype == torch.float16))

    # ---- deterministic data plan (depends only on data, seed, epochs, tokens/update).
    train_split, dev_split = splits["train"], splits["dev"]
    # Subsets use a fixed seed (SUBSET_SEED): --seed changes only the data order.
    pool = subset_indices(len(train_split), args.max_train_conversations, SUBSET_SEED)
    lens = train_split.input_lengths
    loss_counts = train_split.loss_counts(args.loss_on)
    plans = [plan_epoch(lens, pool, args.seed, e, args.tokens_per_update) for e in range(args.epochs)]
    flat_plan = [(e, u) for e, plan in enumerate(plans) for u in range(len(plan))]
    if args.max_steps:
        flat_plan = flat_plan[:args.max_steps]
    total_steps = len(flat_plan)
    sched = schedule_for(total_steps, args)
    dev_idx = subset_indices(len(dev_split), args.eval_conversations, SUBSET_SEED)
    log.info("plan: %d train conversations x %d epochs -> %d updates (%s%s); dev eval on %d conversations",
             len(pool), args.epochs, total_steps, json.dumps(sched),
             " TRUNCATED by --max-steps" if args.max_steps else "", len(dev_idx))

    counters = {"step": 0, "conversations": 0, "input_tokens": 0, "loss_tokens": 0,
                "padded_positions": 0, "skipped_updates": 0, "train_seconds": 0.0,
                "process_seconds_total": 0.0, "segments": 0,
                "replayed_updates": 0, "replayed_input_tokens": 0, "replayed_loss_tokens": 0,
                "peak_allocated_gib": 0.0, "peak_reserved_gib": 0.0}
    if resume:
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        counters.update(ckpt["counters"])
        restore_rng(ckpt["rng"], device)
        del ckpt
        log.info("resumed from %s at update %d/%d", latest, counters["step"], total_steps)
    else:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
    counters["segments"] += 1
    segment = counters["segments"]
    process_seconds_prev = counters["process_seconds_total"]

    # Updates trained after the last saved state (hard kill) are repeated now. They
    # are real exposures/compute: count them separately (lower bound: only logged steps).
    last = last_logged_step(out)
    if last > counters["step"]:
        replayed = [plans[e][u] for e, u in flat_plan[counters["step"]:last]]
        counters["replayed_updates"] += len(replayed)
        counters["replayed_input_tokens"] += int(sum(lens[r].sum() for r in replayed))
        counters["replayed_loss_tokens"] += int(sum(loss_counts[r].sum() for r in replayed))
        log.warning("replaying updates %d-%d already trained before the last save", counters["step"] + 1, last)
        log_event(out, "replay", from_step=counters["step"], to_step=last,
                  replayed_updates=len(replayed))
    log_event(out, "start", segment=segment, resume=resume, step=counters["step"],
              total_steps=total_steps, schedule=sched, fingerprint=fingerprint, env=env, git=git,
              parameters=inventory, base_checkpoint=str(args.base_checkpoint), base_sha256=base_sha,
              data=data_info)

    last_dev = {}

    def evaluate_dev(tag: str) -> float:
        t0 = time.perf_counter()
        loss, n = evaluate_loss(model, dev_split, dev_idx, args.eval_microbatch_tokens,
                                args.pad_multiple, device, dtype)
        last_dev.update(step=counters["step"], loss=loss, tokens=n)
        log.info("dev assistant-token loss %.5f (%d tokens, %s, %.1fs)", loss, n, tag,
                 time.perf_counter() - t0)
        log_event(out, "dev", step=counters["step"], tag=tag, dev_loss=loss, dev_loss_tokens=n,
                  input_tokens=counters["input_tokens"], loss_tokens=counters["loss_tokens"],
                  seconds=time.perf_counter() - t0)
        return loss

    segment_start = time.perf_counter()
    train_seconds_at_start = counters["train_seconds"]

    def update_times() -> None:
        now = time.perf_counter()
        counters["train_seconds"] = train_seconds_at_start + (now - segment_start)
        counters["process_seconds_total"] = process_seconds_prev + (now - process_start)

    def save_latest() -> None:
        update_times()
        t0 = time.perf_counter()
        atomic_torch_save({
            "format": FORMAT_VERSION, "fingerprint": fingerprint, "model": model.state_dict(),
            "model_config": base_config, "base_sha256": base_sha, "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(), "counters": dict(counters), "rng": rng_state(),
            "args": vars(args), "chat_init": chat_init,
        }, latest)
        log.info("saved %s at update %d (%.1fs)", latest, counters["step"], time.perf_counter() - t0)

    if counters["step"] == 0:
        evaluate_dev("start")  # base weights (+ chat-token init), before any update

    model.train()
    optimizer.zero_grad(set_to_none=True)
    last_save = time.perf_counter()
    window = {"loss_sum": 0.0, "loss_tokens": 0, "input_tokens": 0, "padded": 0, "updates": 0,
              "grad_norms": [], "skipped": 0, "t0": time.perf_counter()}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    while counters["step"] < total_steps:
        if _STOP_SIGNAL is not None:
            log.warning("signal %s received: saving and exiting for resume", _STOP_SIGNAL)
            save_latest()
            log_event(out, "preempted", signal=_STOP_SIGNAL, **counters)
            return 0
        step = counters["step"]
        epoch, u = flat_plan[step]
        factor = lr_factor(step, sched)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * factor
        update = plans[epoch][u]
        microbatches = [collate(train_split, rows, pad, args.loss_on) for rows, pad in
                        split_microbatches(update, lens, args.microbatch_tokens, args.pad_multiple)]
        result = train_update(model, optimizer, scaler, microbatches, device, dtype, args.grad_clip)

        counters["step"] += 1
        counters["conversations"] += len(update)
        input_tokens = sum(mb.input_tokens for mb in microbatches)
        padded = sum(mb.padded_positions for mb in microbatches)
        counters["input_tokens"] += input_tokens
        counters["loss_tokens"] += result["loss_tokens"]
        counters["padded_positions"] += padded
        counters["skipped_updates"] += int(result["skipped"])
        window["loss_sum"] += float(result["loss_sum"])
        window["loss_tokens"] += result["loss_tokens"]
        window["input_tokens"] += input_tokens
        window["padded"] += padded
        window["updates"] += 1
        window["skipped"] += int(result["skipped"])
        if not result["skipped"]:
            window["grad_norms"].append(result["grad_norm"])

        done = counters["step"]
        if done % args.log_interval == 0 or done == 1 or done == total_steps:
            elapsed = time.perf_counter() - window["t0"]
            mem = {}
            if device.type == "cuda":
                mem = {"peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
                       "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30}
                counters["peak_allocated_gib"] = max(counters["peak_allocated_gib"], mem["peak_allocated_gib"])
                counters["peak_reserved_gib"] = max(counters["peak_reserved_gib"], mem["peak_reserved_gib"])
                torch.cuda.reset_peak_memory_stats(device)
            train_loss = window["loss_sum"] / max(1, window["loss_tokens"])
            gn = window["grad_norms"]
            rate = window["updates"] / max(elapsed, 1e-9)
            eta_h = (total_steps - done) / max(rate, 1e-9) / 3600
            record = {
                "step": done, "epoch": epoch, "train_loss": train_loss,
                "lr": args.lr * factor, "muon_lr": args.muon_lr * factor,
                "grad_norm": gn[-1] if gn else float("nan"),
                "grad_norm_mean": sum(gn) / len(gn) if gn else float("nan"),
                "grad_norm_max": max(gn) if gn else float("nan"),
                "skipped_updates_window": window["skipped"], "loss_scale": scaler.get_scale(),
                "input_tokens_per_s": window["input_tokens"] / max(elapsed, 1e-9),
                "padding_fraction": 1 - window["input_tokens"] / max(1, window["padded"]),
                "cum_conversations": counters["conversations"],
                "cum_input_tokens": counters["input_tokens"], "cum_loss_tokens": counters["loss_tokens"],
                "cum_padded_positions": counters["padded_positions"],
                "cum_skipped_updates": counters["skipped_updates"],
                "elapsed_s": time.perf_counter() - process_start, "eta_h": eta_h, **mem,
            }
            log.info("step %d/%d ep %d | loss %.4f | lr %.2e | grad %.3f | %.0f tok/s | pad %.1f%% | "
                     "skipped %d | %s | eta %.2fh", done, total_steps, epoch, train_loss, args.lr * factor,
                     record["grad_norm_mean"], record["input_tokens_per_s"],
                     100 * record["padding_fraction"], window["skipped"],
                     " ".join(f"{k} {v:.2f}" for k, v in mem.items()), eta_h)
            log_event(out, "train", **record)
            window.update(loss_sum=0.0, loss_tokens=0, input_tokens=0, padded=0, updates=0,
                          grad_norms=[], skipped=0, t0=time.perf_counter())

        epoch_end = done == total_steps or flat_plan[done][0] != epoch
        if (args.eval_interval and done % args.eval_interval == 0) or epoch_end:
            evaluate_dev(f"epoch_end_{epoch}" if epoch_end else "interval")
        if epoch_end:
            log_event(out, "epoch_end", epoch=epoch, **counters)
            if args.save_epoch_checkpoints:
                path = out / f"epoch{epoch + 1}.pt"
                atomic_torch_save({"model": model.state_dict(), "model_config": base_config,
                                   "sft": {"epoch": epoch + 1, "step": done, "fingerprint": fingerprint,
                                           "base_sha256": base_sha}}, path)
                log.info("saved %s", path)
        if time.perf_counter() - last_save > 60 * args.save_every_minutes and done < total_steps:
            save_latest()
            last_save = time.perf_counter()

    # ---- final checkpoint in the supplied format + metadata
    # The last update is always an epoch end, so the dev loss of the final weights exists.
    final_dev = last_dev.get("loss") if last_dev.get("step") == total_steps else evaluate_dev("final")
    update_times()
    sft_meta = {
        "format": FORMAT_VERSION, "stage": "SFT (Track E)", "fingerprint": fingerprint, "spec": spec,
        "base_checkpoint": str(args.base_checkpoint), "base_sha256": base_sha,
        "data": data_info, "chat_template": {"module": "sft/chat_template.py",
                                             "max_len": chat_template.MAX_LEN,
                                             "fingerprint": template_fingerprint()},
        "chat_token_init": args.chat_token_init, "chat_init_report": chat_init,
        "loss_on": args.loss_on, "seed": args.seed, "schedule": sched, "counters": counters,
        "parameters": inventory, "git": git, "env": env, "truncated_by_max_steps": bool(args.max_steps),
        "normalization": "sum of CE over loss positions / loss positions of the whole update",
    }
    final_path = out / "final.pt"
    atomic_torch_save({"model": model.state_dict(), "model_config": base_config, "sft": sft_meta},
                      final_path)
    digest = sha256_file(final_path)
    (out / "final.pt.sha256").write_text(f"{digest}  final.pt\n")
    sft_meta.update(status="complete", final_checkpoint="final.pt", final_sha256=digest,
                    final_dev_loss=final_dev)
    write_json(out / "metadata.json", sft_meta)
    log_event(out, "complete", final_sha256=digest, **counters)
    log.info("saved %s (sha256 %s); input tokens %d, loss tokens %d, skipped updates %d",
             final_path, digest, counters["input_tokens"], counters["loss_tokens"],
             counters["skipped_updates"])
    if latest.exists() and not args.keep_latest:
        latest.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
