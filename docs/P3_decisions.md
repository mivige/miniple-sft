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
| 2026-11-28 | One command per checkpoint | `sft/eval_checkpoint.py --checkpoint <pt> --expected-sha256 <sha> --out-dir runs/eval/<name> --split dev` runs dev (or test) assistant loss, prompt set, IFEval, frozen CE and retention with the frozen settings above, skips steps whose output exists, and writes `summary.json` (headline numbers, stop reasons, reply lengths, repetition-loop count, git state). `--conditions plain chat` for the base model. Diagnostic "repetition loop": one non-empty line occurring ≥ 5 times in a reply (chosen after seeing the pilot outputs, so descriptive only). Tests: `tests/test_eval_checkpoint.py`. | Definition of done: single command per checkpoint, JSON output; the same command for every P2 checkpoint. |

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

### 50B base model: IFEval, plain condition (2026-11-28)

`sft/eval_ifeval.py --checkpoint baselines/50b/final_l3_mix.pt --condition plain --out-dir runs/eval/base50b/ifeval_plain --workers 6`
(frozen subset, 509 prompts / 782 instructions; greedy FP32, max_new_tokens 1280; RTX 5070, 6 processes,
13:22–15:30, wall 7,707 s; 560,438 generated tokens). Code = commit `92c015a` (generator and script SHA256 in
`settings.json`; the subset hash recorded there is the CRLF one, see "Line endings").

| Prompt-level strict | Instruction-level strict | Prompt-level loose | Instruction-level loose |
|---|---|---|---|
| 22.40% (114/509) | 34.53% (270/782) | 24.36% | 36.45% |

Stops: 422 at the 1280-token limit, 63 at `<|bos|>`, 24 at the stop string `"\nUser:"`; the base model almost
never ends its reply. Per-type strict accuracy in `results.json`. Outputs: `runs/eval/base50b/ifeval_plain/`.

### 50B base model: IFEval, chat condition (2026-11-28)

`sft/eval_ifeval.py --checkpoint baselines/50b/final_l3_mix.pt --condition chat --out-dir runs/eval/base50b/ifeval_chat --workers 6`
(same subset, now hashed with LF endings: `cc24fca9…89a2`; greedy FP32, max_new_tokens 1280; RTX 5070, 6 processes,
15:46–17:56, wall 7,787 s; 578,393 generated tokens). Generator `6bfbb2f4…`, script `8a1ec424…`, chat template
`b0dc0cf5…` (= the files in commit `1d9953c`).

| Condition | Prompt-level strict | Instruction-level strict | Prompt-level loose | Instruction-level loose |
|---|---|---|---|---|
| plain | 22.40% (114/509) | 34.53% (270/782) | 24.36% (124/509) | 36.45% (285/782) |
| chat | 22.00% (112/509) | 34.65% (271/782) | 24.17% (123/509) | 36.83% (288/782) |

Stops (chat): 442 at the 1280-token limit, 67 at `<|bos|>`, 0 at `<|assistant_end|>`: the base model never
emits the end-of-turn token it has never seen. The two conditions are equal within noise in aggregate (2 prompts, 1
instruction), but not per type: chat is better on `combination:two_responses` (38% vs 5%) and `keywords:existence`
(84% vs 65%), worse on `keywords:frequency` (43% vs 64%) and `keywords:forbidden_words` (6% vs 20%). Easy types for the base model in both: `detectable_format:title`, `keywords:existence`,
`detectable_content:postscript`; near 0: `change_case:english_capital`, `detectable_format:json_format`,
`startend:quotation`, `startend:end_checker`, `length_constraints:nth_paragraph_first_word` (per-type numbers in
each `results.json`). Outputs: `runs/eval/base50b/ifeval_chat/`.

### 50B base model: full table (2026-11-28)

Checkpoint `baselines/50b/final_l3_mix.pt` (SHA256 `957249a4…7898`), P3 setup on the local RTX 5070. Each row
links to its section above.

| Metric | Value | Setup |
|---|---|---|
| IFEval prompt-level strict, plain / chat | 22.40% / 22.00% | 509 prompts, greedy FP32, 1280 tokens |
| IFEval instruction-level strict, plain / chat | 34.53% / 34.65% | 782 instructions |
| IFEval prompt-level loose, plain / chat | 24.36% / 24.17% | |
| IFEval instruction-level loose, plain / chat | 36.45% / 36.83% | |
| Preregistered set (60 prompts) | generated, scored blind later | plain and chat, 512 tokens; see rubric |
| Dev assistant-token loss | 1.887878 | 1,254,252 tokens, FP32 |
| HellaSwag `acc_norm` | 39.29% | full set, BF16, SDPA |
| PIQA `acc` | 67.74% | full set |
| ARC-Easy `acc` | 58.33% | full set |
| ARC-Challenge `acc_norm` | 28.07% | full set |
| Frozen CE | 2.799782 | 128 × 2048, BF16, batch 4, chunked CE |

The preregistered set is the only cell still open, and it stays open on purpose: the base outputs are scored
in the same blind sheet as the SFT outputs.

### 50B base model: retention and frozen CE, sanity check against `docs/BASELINE.md` (2026-11-28)

Commands (code = commit `92c015a`; RTX 5070, torch 2.8.0+cu128, SDPA attention, no FlashAttention/Liger):
`scripts/evaluate_loss.py --checkpoint baselines/50b/final_l3_mix.pt --out runs/eval/base50b/frozen_ce.json --batch-size 4`
(BF16 autocast, chunked full-vocabulary CE, 128 × 2048 frozen validation, SHA256 `cd9b0e5c…81a8`) and
`scripts/evaluate.py --checkpoint baselines/50b/final_l3_mix.pt --data-dir baselines/validation --out runs/eval/base50b/retention.json --batch-size 16`
(BF16 autocast, zero-shot, full sets, no `--limit`, 0 truncated requests).

| Metric | P3 (SDPA, BF16) | `docs/BASELINE.md` | Difference | Baseline stderr |
|---|---|---|---|---|
| Frozen CE | 2.799782 | 2.799718 | +0.000064 | — |
| HellaSwag `acc_norm` (10,042) | 39.29% | 39.23% | +0.07 pp | 0.49 pp |
| PIQA `acc` (1,838) | 67.74% | 67.95% | −0.22 pp (4 items) | 1.09 pp |
| ARC-Easy `acc` (2,376) | 58.33% | 58.38% | −0.04 pp (1 item) | 1.01 pp |
| ARC-Challenge `acc_norm` (1,172) | 28.07% | 27.65% | +0.43 pp (5 items) | 1.31 pp |

Sanity check passed: every difference is far below one standard error. The numbers are not bit-identical
because SDPA and FlashAttention/Liger round differently in BF16, which flips a few near-tied choices. Therefore
base and SFT checkpoints are always compared under this same P3 setup (base re-run here), never against the
`BASELINE.md` numbers directly.

### 50B base model: preregistered set generations (2026-11-28)

`sft/chat_generate.py --checkpoint baselines/50b/final_l3_mix.pt --in sft/eval_sets/prompt_set.jsonl --out runs/eval/base50b/prompt_set_{plain,chat}.jsonl --condition {plain,chat} --max-new-tokens 512`
(greedy FP32, 15:34–15:46). Stops, plain: 33 at the limit, 22 at `"\nUser:"`, 5 at `<|bos|>`; chat: 56 at the limit,
4 at `<|bos|>`. Not scored yet: they are scored blind together with the SFT outputs (`sft/blind_sheet.py`), so
nobody scores the base outputs knowing which model wrote them.

### P2 pilot `sft_pilot150k_lr0.3x`: dev evaluation (2026-11-28)

A pilot, not a final checkpoint, so dev only and no test split. Checkpoint `data/final.pt`, SHA256 `b6138e9e…7065`.
The commands are the same as for the base model, with output in `runs/eval/pilot150k_lr0.3x/`. IFEval runs in the
chat condition only, because that is the condition the SFT model is trained for. It ran 18:00–18:48 (wall
2,861 s, 217,565 generated tokens). The other runs: prompt set 17:57–18:00, frozen CE and retention 18:47–18:50.

| Metric | Base (P3 setup) | Pilot | Difference |
|---|---|---|---|
| Dev assistant-token loss (FP32) | 1.887878 | 1.210605 | −0.677 |
| IFEval prompt-level strict (chat) | 22.00% (112/509) | 16.50% (84/509) | −5.5 pp |
| IFEval instruction-level strict | 34.65% (271/782) | 27.37% (214/782) | −7.3 pp |
| IFEval prompt-level loose | 24.17% | 17.88% | −6.3 pp |
| IFEval instruction-level loose | 36.83% | 29.80% | −7.0 pp |
| HellaSwag `acc_norm` | 39.29% | 36.59% | −2.70 pp (stderr 0.48) |
| PIQA `acc` | 67.74% | 64.64% | −3.10 pp (stderr 1.12) |
| ARC-Easy `acc` | 58.33% | 53.11% | −5.22 pp (stderr 1.02) |
| ARC-Challenge `acc_norm` | 28.07% | 26.62% | −1.45 pp (stderr 1.29) |
| Frozen CE | 2.799782 | 3.290117 | +0.490 |

Observations. These are measured numbers; the explanations are hypotheses that have not been tested yet.

- **Turn ending is learned.** On IFEval, 388/509 replies stop at `<|assistant_end|>`; the base model stopped at it
  0 times. On the preregistered set, 57/60 replies stop there. The median reply is 161 new tokens, against 1,280
  for the base model.
- **IFEval drops**, and the drop comes from two different effects:
  - **Length.** The base model writes 1,280 tokens of continuation almost every time. That passes inclusion
    checks by chance, for example `keywords:existence` (84% → 27%) and `detectable_content:postscript`
    (73% → 50%).
  - **Repetition loops.** 121 replies hit the token limit, and 67 of them repeat the same line at least 5
    times. `combination:repeat_prompt` falls from 28% to 0%: the pilot repeats a fragment in a loop instead
    of repeating the request. Loops are not new with SFT: counted the same way over all replies
    (`summary.json`), the base model loops in 45/509 IFEval replies (chat) and 258/509 (plain), the pilot in 73/509.
  - **Gains** on constraints where short, structured answers help: `number_bullet_lists` 10% → 42%,
    `forbidden_words` 6% → 27%, `constrained_response` 30% → 60%, `end_checker` 4% → 15%.
  - The base model's IFEval score is therefore partly an artefact of its length. For the report, base vs SFT
    on IFEval should be shown together with the stop reasons and reply lengths.
- **Clear forgetting.** Frozen CE rises by 0.49. Three benchmarks drop by 2.8–5.6 stderr; ARC-Challenge drops by
  1.1 stderr.
- **Hypotheses to pass on to P2** (P3 cannot test them on this checkpoint alone): the learning rate, the number
  of steps, or the absence of pretraining data in the mix. The repetition loops come from greedy decoding,
  which stays the frozen decoding rule; P2 could still look at them in the training data and the loss curve.

Outputs: `runs/eval/pilot150k_lr0.3x/{prompt_set_chat.jsonl, ifeval_chat/, frozen_ce.json, retention.json}`.
`runs/eval/pilot150k_lr0.3x_dev_loss_fp32.json` (dev loss, from the cross-check).

### Outputs seen before freezing the preregistered set

Smoke tests of the generator, not part of any set: P2's pilot and the base model on "Write a short list of
three tips for staying focused while studying." and "Explain in detail how photosynthesis works, step by
step."; the base model on 4 IFEval prompts (keys 13, 16, 19, 24, 64 new tokens) to test the pipeline. No
output on the preregistered prompts and no SFT output on IFEval was generated before the set was frozen.

## Open points

- Blind scoring of the preregistered set: waits for the first SFT outputs (base + SFT in the same sheet).
- IFEval subset and preregistered set to be sent to P1 (decontamination of train) and P2 (before the final runs).
- `tests/test_evaluate_loss.py` fails on Windows only at cleanup (`WinError 32`: the temporary `val.bin` is still memory-mapped when `TemporaryDirectory` deletes it); its assertions pass. Pre-existing, unrelated to the P3 changes.
- Requested by P2: send the frozen IFEval subset and preregistered prompt set to P1 (decontamination) and P2 before the final runs; tell P2 when GPU slots are needed and for how long (max 4 concurrent jobs).
