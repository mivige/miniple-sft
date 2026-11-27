"""GPU checks of the SFT setup on the real 50B model (owner: P2). Run inside a GPU job.

    python -u -m sft.gpu_checks --data-dir data/sft_mock --out runs/checks/gpu_checks.json

1. FP16 vs FP32 assistant-token loss of the base model on dev conversations
   (Turing has no BF16: FP16 must not change the measured loss materially).
2. Padding/batch invariance with the real model under FP16 autocast.
3. Muon Newton-Schulz in FP16 vs FP32 on the model's real weight shapes.
4. Peak memory and throughput of forward+backward for several microbatch sizes,
   worst case (rows padded to 2048), to choose --microbatch-tokens.
Nothing is trained or saved except the JSON report.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

import muon
import sft_train
from sft.sft_data import collate, load_split, subset_indices, verify_data_dir


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base-checkpoint", type=Path, default=sft_train.DEFAULT_BASE)
    p.add_argument("--dev-conversations", type=int, default=64)
    p.add_argument("--microbatch-tokens", type=int, nargs="+", default=[8192, 16384, 32768])
    args = p.parse_args()
    sft_train.setup_logging(None)
    device = torch.device("cuda")
    cap = torch.cuda.get_device_capability(device)
    report = {"gpu": torch.cuda.get_device_name(device), "capability": list(cap),
              "torch": torch.__version__, "cuda": torch.version.cuda}
    print(json.dumps(report), flush=True)

    info = verify_data_dir(args.data_dir, ("dev",))
    dev = load_split(args.data_dir, "dev", info["files"]["dev.jsonl"], args.data_dir / "cache", 1)
    state, config, digest = sft_train.load_weights(args.base_checkpoint,
                                                   sft_train.expected_base_sha256(SimpleNamespace(base_sha256=None)))
    report["base_sha256"] = digest
    margs = SimpleNamespace(attn="sdpa", grad_checkpointing=False, ce_chunk_size=2048)
    model = sft_train.build_model(state, config, margs, device)
    del state
    idx = subset_indices(len(dev), args.dev_conversations, sft_train.SUBSET_SEED)

    # 1. FP16 vs FP32
    res = {}
    for name, dtype in (("fp32", torch.float32), ("fp16", torch.float16)):
        t0 = time.perf_counter()
        loss, n = sft_train.evaluate_loss(model, dev, idx, 16384, 64, device, dtype)
        res[name] = {"loss": loss, "tokens": n, "seconds": time.perf_counter() - t0}
    res["abs_diff"] = abs(res["fp16"]["loss"] - res["fp32"]["loss"])
    res["pass"] = math.isfinite(res["fp16"]["loss"]) and res["abs_diff"] < 5e-3
    report["fp16_vs_fp32_dev_loss"] = res
    print("fp16 vs fp32:", json.dumps(res), flush=True)

    # 2. Padding / batchmate invariance under FP16 (forward + gradient norm)
    lens = dev.input_lengths
    a, b = int(idx[0]), int(idx[1])

    def loss_and_grad(rows, pad):
        model.zero_grad(set_to_none=True)
        mb = collate(dev, np.array(rows), pad, "assistant")
        with torch.autocast("cuda", dtype=torch.float16):
            s = sft_train.masked_ce_sum(model, mb, device)
        s.backward()
        g = torch.sqrt(sum((q.grad.float() ** 2).sum() for q in model.parameters() if q.grad is not None))
        return float(s.detach()), float(g), {n: q.grad.float().clone() for n, q in model.named_parameters()
                                    if n in ("token_embedding.weight", "blocks.0.attn.qkv_proj.weight")}

    s1, g1, gr1 = loss_and_grad([a], int(lens[a]))
    s2, g2, gr2 = loss_and_grad([a], int(lens[a]) + 128)
    s3, _, _ = loss_and_grad([b], int(lens[b]))
    s4, _, _ = loss_and_grad([a, b], int(max(lens[a], lens[b])) + 64)
    rel = {n: float((gr2[n] - gr1[n]).norm() / gr1[n].norm()) for n in gr1}
    pad = {"loss_alone": s1, "loss_padded": s2, "rel_loss_diff_padded": abs(s2 - s1) / abs(s1),
           "grad_norm_alone": g1, "grad_norm_padded": g2, "rel_grad_diff_padded": rel,
           "loss_a_plus_b": s1 + s3, "loss_batch_ab": s4,
           "rel_loss_diff_batch": abs(s4 - (s1 + s3)) / abs(s1 + s3)}
    pad["pass"] = pad["rel_loss_diff_padded"] < 1e-3 and pad["rel_loss_diff_batch"] < 1e-3 \
        and max(rel.values()) < 2e-2
    report["padding_invariance_fp16"] = pad
    print("padding:", json.dumps(pad), flush=True)
    model.zero_grad(set_to_none=True)

    # 3. Newton-Schulz FP16 vs FP32 on the real hidden-matrix shapes
    torch.manual_seed(0)
    ns = {}
    shapes = sorted({tuple(q.shape) for n, q in model.named_parameters()
                     if q.ndim == 2 and "embedding" not in n})
    for shape in shapes:
        g = torch.randn((4, *shape), device=device)
        outs = {}
        for name, dt in (("fp32", torch.float32), ("fp16", torch.float16), ("bf16", torch.bfloat16)):
            muon.NS_CUDA_DTYPE = dt
            try:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(5):
                    out = muon.orthogonalize(g, 5).float()
                torch.cuda.synchronize()
                outs[name] = (out, (time.perf_counter() - t0) / 5)
            except RuntimeError as exc:  # e.g. BF16 matmul unavailable on this GPU
                outs[name] = (None, str(exc))
        ref = outs["fp32"][0]
        ns[str(shape)] = {
            n: ({"error": t} if o is None else
                {"rel_diff_vs_fp32": float((o - ref).norm() / ref.norm()), "ms": t * 1e3,
                 "finite": bool(torch.isfinite(o).all())})
            for n, (o, t) in outs.items()}
    muon.NS_CUDA_DTYPE = torch.float16
    report["newton_schulz"] = ns
    report["newton_schulz_pass"] = all(v["fp16"].get("finite", False)
                                       and v["fp16"].get("rel_diff_vs_fp32", 1.0) < 2e-2
                                       for v in ns.values())
    print("newton-schulz:", json.dumps(ns), flush=True)

    # 4. Memory / throughput, worst case rows of 2048 (synthetic ids, all positions with loss)
    perf = {}
    scaler = torch.amp.GradScaler("cuda")
    for gc in (False, True):
        model.cfg.gradient_checkpointing = gc
        for mbt in args.microbatch_tokens:
            rows = max(1, mbt // 2048)
            key = f"{mbt}{'_gradckpt' if gc else ''}"
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            try:
                x = torch.randint(0, 32000, (rows, 2048), device=device)
                index = torch.arange(rows * 2048, device=device)
                targets = torch.randint(0, 32000, (rows * 2048,), device=device)
                times = []
                for it in range(4):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    with torch.autocast("cuda", dtype=torch.float16):
                        h = model._decoder(x).reshape(-1, model.cfg.d_model).index_select(0, index)
                        loss = model._chunked_linear_cross_entropy(
                            h, model.token_embedding.weight, targets, model.cfg.ce_chunk_size)
                    scaler.scale(loss).backward()
                    model.zero_grad(set_to_none=True)
                    torch.cuda.synchronize()
                    if it:
                        times.append(time.perf_counter() - t0)
                perf[key] = {"rows": rows, "tokens_per_s_fwd_bwd": rows * 2048 / (sum(times) / len(times)),
                             "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
                             "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30}
            except torch.OutOfMemoryError:
                perf[key] = {"rows": rows, "oom": True}
                model.zero_grad(set_to_none=True)
            print(key, json.dumps(perf[key]), flush=True)
    model.cfg.gradient_checkpointing = False
    report["memory_throughput_worst_case"] = perf
    report["note"] = ("fwd+bwd only (no optimizer step, which adds ~1.2 GiB of optimizer state); "
                      "real batches are length-bucketed and mostly shorter than 2048")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out}; pass: fp16={res['pass']} padding={pad['pass']} "
          f"ns={report['newton_schulz_pass']}", flush=True)


if __name__ == "__main__":
    main()
