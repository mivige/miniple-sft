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
| 2026-11-28 | Loading checkpoints on Windows | `sft/checkpoint_io.load_trusted_checkpoint`: on Windows, `pathlib.PosixPath` is mapped to `WindowsPath` only during `torch.load`. Used by the P3 scripts and by `scripts/evaluate.py` / `scripts/evaluate_loss.py`. | The supplied full pretraining checkpoints pickle `PosixPath` objects (training args): `torch.load` fails on Windows with "cannot instantiate 'PosixPath'". File bytes and weights unchanged. |
| 2026-11-28 | Chat generation | `sft/chat_generate.py`: batch size 1 (prompts of any length, no padding), `model.forward_cached` with an SDPA KV cache swapped in only while generating (`model.py` / `attention_sinks.py` unchanged), stop at `<\|assistant_end\|>` (32763) and `<\|bos\|>` (32759), stop token cut. `--no-cache` = full-prefix recomputation (reference). | `inference.KVGenerator` needs FlashAttention (not on Turing / Windows). Checked: cached logits = full forward beyond the local window (CPU test); greedy tokens identical with and without cache on the 50B base and on P2's pilot (RTX 5070, FP32, 400 and 1000 tokens). |
| 2026-11-28 | Frozen decoding for evaluation | Greedy, FP32 (TF32 off), seed 1337 (only used when sampling), `max_new_tokens` 1280 for IFEval (= `max_gen_toks` of the harness's `ifeval.yaml`) and 512 for the preregistered set; prompt + reply ≤ 2048. | Deterministic and hardware-independent as far as possible; IFEval budget as in the harness. |
| 2026-11-28 | Base-model prompting conditions | Both reported, separately: (1) `chat` = the chat template (`render_prompt`), (2) `plain` = `<\|bos\|>User: {u}\n\nAssistant: {a}\n\nUser: {u}\n\nAssistant:` (system merged into the first user message as in the template), extra stop string `"\nUser:"`. SFT checkpoints: `chat` only. | The base model never saw the chat tokens (P2: their embeddings are untrained), so the chat template alone would understate it. |
| 2026-11-28 | IFEval source and verifier | `google/IFEval` revision `966cd89545d6b6acfd7638bc708b98261ca58e84` (541 prompts); official verifier `lm_eval.tasks.ifeval.utils.process_results` from lm-evaluation-harness at the pinned commit `d6de81643928d653435c431bae19945d41d32520` (the `ifeval` task exists there), with its extra deps `langdetect 1.0.9`, `immutabledict 4.3.1`, `nltk 3.10.4`. Prompts go through our generator (not the harness's `generate_until`), because the frozen contract requires `render_prompt`. Response = generated text with leading/trailing whitespace stripped. Reported: prompt-level and instruction-level accuracy, strict and loose, plus per-instruction-type strict accuracy. | Official verifier at a pinned commit; prompts through the frozen chat template. |
| 2026-11-28 | IFEval subset (frozen) | `sft/eval_sets/ifeval_subset.json` (SHA256 `cc24fca941ccb8812b091835c9e56c4d71a7ea584c8d2b52fb90853f3bf489a2`, LF line endings), built by `sft/make_ifeval_subset.py --exclude language:response_language --max-feasible-words 972`: **509 prompts, 782 instructions**. Dropped: the 31 prompts with `language:response_language`, and key 3425 ("at least 1200 words"). | Rules on instruction types only, fixed before any model output on IFEval was looked at. The language prompts ask for Hindi, Korean, Swahili, …: model and tokenizer are English-only. 972 words = 1280 tokens × 0.7594 words/token, measured on the assistant replies of `data/sft/dev.jsonl` with the verifier's word counter (`\w+`) and the frozen tokenizer; only the 1200-word prompt exceeds it (the 800–900-word ones fit). |
| 2026-11-28 | Preregistered prompt set and rubric (frozen) | `sft/eval_sets/prompt_set.jsonl` (SHA256 `592dc1ba887bead43ced618b974c5ac3efa41258398cea9333dc17090e1501f6`): 60 prompts written by P3, 5 categories × 12 (`format`, `brief`, `nonsense`, `multi_turn`, `task`), each with a `check` field; earlier assistant turns of `multi_turn` prompts are fixed text written by P3 (`multi-06` deliberately contains a wrong earlier answer). `sft/eval_sets/RUBRIC.md` (SHA256 `3b7f4d193814a37abc2b9956cde43cd1b172200ad4d1b004b5e1808795b92e69`): A instruction/check, B correctness, C fluency (0/1/2 each), D clean ending (0/1); blind scoring by ≥ 2 team members with `sft/blind_sheet.py` (fixed-seed shuffle, separate key); no LLM judge planned. Frozen before any output on these prompts was generated; approved by P3 (Francesco). | Required by the issue: set and rubric fixed before seeing SFT outputs. |
| 2026-11-28 | Decontamination against the P3 sets (for P1/P2) | `sft/eval_decontam.py` + frozen match file `sft/eval_sets/decontam_ngrams.json` (SHA256 `bb4132f3dda608edc51b83f2dc15179b1820079b5cb3ba24a82fb53bd250c4dc`, LF line endings, deterministic rebuild): P1's normalization and 13-gram hashes; IFEval subset prompts minus the 13-grams of the verifier's own instruction descriptions (807 template 13-grams excluded); all messages of the preregistered set; texts under 13 words matched as whole-word substrings (54 short texts). A conversation is contaminated if any message matches. `--src/--out` writes a train-only filtered copy with dev/test byte-identical (pattern of P2's `sft/make_train_variant.py`). | `smol-contraints` phrases its constraints with IFEval's templates: with plain 13-grams, 70/2000 dev conversations (all `smol-contraints`) share a 13-gram with the subset, all of them template phrases ("your entire response should be in english and in all lowercase letters…", "title wrapped in double angular brackets…"), none a copied task. Without template 13-grams: 4/2000 (0.2%), all `smol-contraints`, matching only across the boundary of two templates. 54 of our texts are shorter than 13 words, so P1's 13-gram check alone would miss them. |
| 2026-11-28 | Line endings of the frozen files | `sft/make_ifeval_subset.py` and `sft/eval_decontam.py` write LF on every OS; the hashes above are of the LF files, identical to the committed blobs (`.gitattributes`: `* text=auto eol=lf`). | First written on Windows with CRLF (SHA256 `e2528d94…23d7` for the subset, `bb50d296…5d2c` for the match file), which differs from what a Linux checkout gets. Same content: the subset keys are identical. The base-model IFEval `plain` run started at 13:22 records the CRLF hash `e2528d94…` in its `settings.json`. |
| 2026-11-28 | Parallel generation | `sft/eval_ifeval.py --workers N`: N processes on the same GPU, each on every N-th prompt; resumable by key. | Decoding is launch-bound (~22 ms/token for 1 process, FP32, RTX 5070). Each prompt is decoded independently, so the split does not change any output. |
| 2026-11-28 | Retention scripts | `scripts/evaluate.py` and `scripts/evaluate_loss.py`: FlashAttention / Liger only when installed (otherwise SDPA attention and chunked full-vocabulary CE); `step`/`schedule` optional (SFT checkpoints have neither); reports now record stage, attention backend, batch size, checkpoint SHA256. Scoring unchanged. | They failed on SFT checkpoints (`KeyError: 'step'`) and on machines without flash-attn. |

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

### 50B base model: assistant-token loss on dev (2026-11-28)

`sft/eval_assistant_loss.py --checkpoint baselines/50b/final_l3_mix.pt --data data/sft/dev.jsonl --dtype fp32`
(checkpoint SHA256 `957249a4…7898` checked; same dev file as above): **1.887878** on 1,254,252 loss tokens
(FP32, RTX 5070, 71 s). Output: `runs/eval/base50b_dev_loss_fp32.json`. For comparison, P2's pilot
`sft_pilot150k_lr0.3x`: 1.210605 (FP32). The base model was never trained on the chat tokens, which
include the `<|assistant_end|>` targets.

### Outputs seen before freezing the preregistered set

Smoke tests of the generator, not part of any set: P2's pilot and the base model on "Write a short list of
three tips for staying focused while studying." and "Explain in detail how photosynthesis works, step by
step."; the base model on 4 IFEval prompts (keys 13, 16, 19, 24, 64 new tokens) to test the pipeline. No
output on the preregistered prompts and no SFT output on IFEval was generated before the set was frozen.

## Open points

- Retention scripts: fixed (see Decisions); still to run on the base model and to compare with `docs/BASELINE.md`.
- IFEval subset and preregistered set to be sent to P1 (decontamination of train) and P2 (before the final runs).
- `tests/test_evaluate_loss.py` fails on Windows only at cleanup (`WinError 32`: the temporary `val.bin` is still memory-mapped when `TemporaryDirectory` deletes it); its assertions pass. Pre-existing, unrelated to the P3 changes.
- Requested by P2: send the frozen IFEval subset and preregistered prompt set to P1 (decontamination) and P2 before the final runs; tell P2 when GPU slots are needed and for how long (max 4 concurrent jobs).
