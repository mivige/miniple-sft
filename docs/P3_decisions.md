# P3 – Evaluation (Track E): decisions and results

Decisions taken and work done for the P3 evaluation workstream. Numbers only
from actual runs; each entry lists what was run, on which files, and where the
output is.

## Decisions

| Date | Topic | Decision | Why |
|---|---|---|---|
| 2026-11-28 | Assistant-token loss evaluator | New script `sft/eval_assistant_loss.py`, independent of the trainer: it shares only `sft.chat_template.render()` and `model.py`, not `sft_train.py` / `sft/sft_data.py`. | The cross-check with P2 is only meaningful if the two implementations are different code. |
| 2026-11-28 | Loss convention | `ids, mask = render(messages)`, `x = ids[:-1]`, `y = ids[1:]`, CE only where `mask[1:] == 1`; reported loss = sum of CE over all loss positions of the split / number of loss positions (token-weighted). | Same convention as P1/P2 (`sft/chat_template.py`, `docs/SFT_TRAINER.md`). |
| 2026-11-28 | Batching in the evaluator | One conversation per forward pass: no packing and no padding at all. | Simplest implementation that cannot let padding count; different from the trainer's right-padded length-bucketed batches. |
| 2026-11-28 | Precision of the evaluator | Default FP32 with matmul precision `"highest"`, TF32 off; FP16/BF16 autocast available with `--dtype`. CE always on FP32 logits, sums in FP64. Attention backend SDPA. | FP32 is the reference; FP16 is what P2 uses on Turing. SDPA works on every GPU (no FlashAttention on Turing / Windows). |
| 2026-11-28 | Secondary diagnostics | Also reported, under their own names: macro mean over conversations, per-source loss, per-conversation `ce_sum` (`--per-conversation-out`). | Useful to locate a mismatch; the headline metric stays the token-weighted loss. |
| 2026-11-28 | Provenance | Data checked against P1's `manifest.json` (error on mismatch); `--expected-sha256` checks the checkpoint; output JSON records git commit/status and the SHA256 of the evaluator and `model.py`. | Results must be reproducible without the chat. |

## Results

### Cross-check of the assistant-token loss with P2 (2026-11-28)

- Checkpoint: P2's pilot `sft_pilot150k_lr0.3x_final.pt`, SHA256 `b6138e9e74ba1abe17d996f40a379753f51ab57215c3106cca1d4cc6718c7065` (50B base `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`, seed 1337, P2 commit `f8469d5`). A pilot, not a final model.
- Data: `data/sft/dev.jsonl`, 2,000 conversations, SHA256 `1e9cd359133fc7fd2417754187cb3f0870dd66937e42e1face7eb0395366e811` (= `manifest.json`, SHA256 `45bfd340330e2882b90e187b37ad9031f919433948e771a5c94c79aa5bedb54f`); dataset `HuggingFaceTB/smol-smoltalk@f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc`, chat template v0.
- Code: `sft/eval_assistant_loss.py` SHA256 `bdd810abaebd1c1d5bfcf34acd47d8d0295bc3938b1982eec8614d3eb7a38c52` (uncommitted at run time, on top of `cbe8513`); torch 2.8.0+cu128, Python 3.12.10.
- Command (once per `--dtype`):
  ```
  python sft/eval_assistant_loss.py --checkpoint data/final.pt --data data/sft/dev.jsonl \
      --expected-sha256 b6138e9e74ba1abe17d996f40a379753f51ab57215c3106cca1d4cc6718c7065 \
      --dtype fp32 --out runs/eval/pilot150k_lr0.3x_dev_loss_fp32.json \
      --per-conversation-out runs/eval/pilot150k_lr0.3x_dev_per_conv_fp32.jsonl
  ```

| Who | Precision | Hardware | Assistant-token loss | Loss tokens | Time |
|---|---|---|---|---|---|
| P2 (`sft_train.py --eval-only`) | FP16 | Quadro RTX 6000 | 1.21063 | 1,254,252 | — |
| P3 | FP16 autocast | RTX 5070 (local) | 1.210638 | 1,254,252 | 58 s |
| P3 | FP32, no TF32 | RTX 5070 (local) | 1.210605 | 1,254,252 | 65 s |

Outcome: the token counts are identical and the losses agree to about 1e-5 (FP16 vs FP16) and 3e-5 (FP32 vs FP16), far below the 1e-3 tolerance. Trainer and evaluator measure the same quantity. Macro mean over conversations (diagnostic only): 1.1623.

Output files (`runs/` is git-ignored): `runs/eval/pilot150k_lr0.3x_dev_loss_{fp32,fp16}.json`, `runs/eval/pilot150k_lr0.3x_dev_per_conv_{fp32,fp16}.jsonl`.

Unit tests: `python -m unittest tests.test_eval_assistant_loss -v` (5/5 OK): shifted assistant-only targets, match with a direct computation from full logits, right padding does not change the loss, token-weighted (not macro) mean, manifest mismatch is an error.

## Open points

- `scripts/evaluate.py` and `scripts/evaluate_loss.py` read `state["step"]` (`evaluate_loss.py` also `state["schedule"]`), which SFT checkpoints (`{"model", "model_config", "sft"}`) do not have: they fail with `KeyError` on SFT checkpoints. On CUDA both force `attn_backend="flash"`, unavailable on Turing and on Windows. To fix without changing the scoring.
- Requested by P2: send the frozen IFEval subset and preregistered prompt set to P1 (decontamination) and P2 before the final runs; tell P2 when GPU slots are needed and for how long (max 4 concurrent jobs).
