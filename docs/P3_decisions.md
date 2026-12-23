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

### Final checkpoints: dev and test evaluation (2026-11-29)

Checkpoints from P2 (seed 1337, commit `4d67ab1`, LR 1.8e-4 AdamW / 2.4e-4 Muon, 1 epoch;
`docs/SFT_LEDGER.md`), SHA256 checked before each run:

| Arm | Data | Loss on | SHA256 |
|---|---|---|---|
| control | `data/sft_decontam` | assistant tokens | `8932dd99…02cc0` |
| treatment A | `data/sft_decontam` | all tokens | `72137962…21b94` |
| treatment B | `data/sft_decontam` without `smol-contraints` | assistant tokens | `8267e6fe…cc7a` |

Command (dev, then the test loss only, since the other metrics do not depend on the split):
`sft/eval_checkpoint.py --checkpoint data/sft/sft_finals/<pt> --expected-sha256 <sha> --out-dir runs/eval/final_{control,trtA,trtB} --split dev`,
then `... --split test --steps loss`. Dev and test of `data/sft_decontam` are byte-identical to `data/sft`
(dev `1e9cd359…`, test `ac6c4ef1…`). RTX 5070, 11:03–14:23. IFEval wall time: 58 min (control), 64 min (A),
54 min (B). Code: `sft/eval_checkpoint.py` as in commit `2ed2b84`. The only later change is the one that keeps
the steps of earlier invocations in `summary.json`.

| Metric | Base chat | Control | Treatment A | Treatment B |
|---|---:|---:|---:|---:|
| Dev assistant-token loss (FP32) | 1.887878 | 1.117627 | 1.119836 | 1.126170 |
| P2's dev loss (FP16) | — | 1.11764 | 1.11985 | 1.12619 |
| **Test assistant-token loss (FP32)** (1,269,667 tokens) | — | **1.114229** | **1.116815** | **1.120373** |
| IFEval prompt-level strict | 22.00% (112) | 20.24% (103) | 21.41% (109) | 9.82% (50) |
| IFEval instruction-level strict | 34.65% (271) | 31.71% (248) | 34.27% (268) | 19.18% (150) |
| IFEval prompt-level loose | 24.17% | 21.81% | 23.58% | 11.20% |
| IFEval instruction-level loose | 36.83% | 33.89% | 35.81% | 21.48% |
| IFEval: stops at `<\|assistant_end\|>` / at the limit | 0 / 442 | 352 / 157 | 330 / 179 | 362 / 147 |
| IFEval: median reply (tokens) / replies with a line repeated ≥ 5× | 1,280 / 45 | 245 / 102 | 287 / 128 | 184 / 89 |
| Prompt set: stops at `<\|assistant_end\|>` (of 60) | 0 | 57 | 55 | 54 |
| HellaSwag `acc_norm` | 39.29% | 35.91% | 36.71% | 35.79% |
| PIQA `acc` | 67.74% | 63.55% | 63.17% | 63.06% |
| ARC-Easy `acc` | 58.33% | 50.55% | 49.24% | 50.51% |
| ARC-Challenge `acc_norm` | 28.07% | 25.94% | 26.45% | 25.60% |
| Frozen CE | 2.7998 | 3.4519 | 3.3315 | 3.4489 |

Benchmark standard errors are about 0.48 / 1.12 / 1.03 / 1.28 pp. The dev losses match P2's to within 1.5e-5.

**Paired test on IFEval prompt-level strict** (exact McNemar, two-sided). Announced in the report draft
before the final results; three comparisons, no correction applied:

| Comparison | Only the first passes | Only the second passes | p |
|---|---:|---:|---:|
| control vs base (chat) | 60 | 69 | 0.48 |
| control vs treatment A | 29 | 35 | 0.53 |
| control vs treatment B | 66 | 13 | 1.1e-9 |
| control vs pilot 0.3× | 47 | 28 | 0.037 |

Observations, one seed per arm:

- **Treatment B.** Removing `smol-contraints` from train halves IFEval (prompt strict 20.2% → 9.8%,
  p ≈ 1e-9). Its loss on dev/test, retention and frozen CE are almost the same as the control's.
  - The largest drops are on the format constraints that `smol-contraints` teaches with IFEval's own
    templates: `detectable_format:title` 83% → 6%, `constrained_response` 70% → 10%,
    `number_placeholders` 48% → 0%.
  - So the IFEval ability of the SFT model comes almost entirely from that subset. This is expected, since
    the subset is IFEval-style data. Decontamination removed the IFEval tasks from train, but the templates
    are still shared with the evaluation.
- **Treatment A vs control.** The all-token loss changes IFEval by +1.2 pp (p = 0.53, not significant).
  Dev/test loss is slightly worse (+0.002 / +0.003); one seed, so this is not evidence yet. Frozen CE is
  lower (3.33 vs 3.45), which is consistent with A also training on the user tokens, plain text closer to
  pretraining. On the four benchmarks, A is within 1.3 pp of the control.
- **Control vs base.** IFEval is not better than the base (20.2% vs 22.0%, p = 0.48), and the base's score is
  partly a length artefact (section on the pilot). Forgetting is clear: −2.1 to −7.8 pp on the benchmarks
  and frozen CE +0.65. Repetition loops: 102/509 against 45 for the base.

### LR-grid pilots: forgetting vs learning rate (2026-11-29)

Requested by P2. The pilots `pilot150k_lr{0.03,0.1,0.6,1}x` are the same recipe as `pilot150k_lr0.3x`:
150k conversations of `data/sft`, 1 epoch, seed 1337, commit `f8469d5`. Their SHA256 are in `docs/SFT_LEDGER.md`
or P2's message, all checked. Command: `sft/eval_checkpoint.py ... --steps loss frozen_ce retention`
(no IFEval), output in `runs/eval/pilot150k_lr*/`, 14:23–14:38.

| Checkpoint | LR (AdamW / Muon) | Dev loss (P3, FP32) | Frozen CE | HellaSwag | PIQA | ARC-E | ARC-C | Mean of 4 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Base | — | 1.88788 | 2.7998 | 39.29 | 67.74 | 58.33 | 28.07 | 48.36 |
| pilot 0.03× | 1.8e-5 / 2.4e-5 | 1.34576 | 2.9540 | 39.35 | 66.87 | 55.60 | 28.33 | 47.54 |
| pilot 0.1× | 6e-5 / 8e-5 | 1.25383 | 3.0677 | 38.67 | 66.16 | 55.51 | 26.19 | 46.63 |
| pilot 0.3× | 1.8e-4 / 2.4e-4 | 1.21061 | 3.2901 | 36.59 | 64.64 | 53.11 | 26.62 | 45.24 |
| pilot 0.6× | 3.6e-4 / 4.8e-4 | 1.22398 | 3.5226 | 34.53 | 61.97 | 49.24 | 26.19 | 42.99 |
| pilot 1× | 6e-4 / 8e-4 | 1.25747 | 3.7231 | 32.68 | 61.32 | 46.04 | 25.26 | 41.32 |
| final control (full data, 0.3×) | 1.8e-4 / 2.4e-4 | 1.11763 | 3.4519 | 35.91 | 63.55 | 50.55 | 25.94 | 43.99 |

The dev losses match P2's FP16 values to within 5e-5.
- **Forgetting grows with the learning rate.** It is monotone at every grid point on frozen CE (2.95 → 3.72)
  and on the mean of the four benchmarks (47.5 → 41.3). Dev loss is lowest at 0.3×.
- **There is a trade-off.** 0.1× costs +0.043 dev loss compared with 0.3×, and saves 0.22 frozen CE and
  1.4 pp of mean benchmark accuracy.
- **Training longer at the same LR also adds forgetting:** the full-data control has more than pilot 0.3×
  (frozen CE 3.45 vs 3.29).
- **ARC-C stays within 2.8 pp of the base everywhere**, at most about 2 standard errors, so it barely
  separates the points.

### Seeds 1338/1339 of the three arms and the LR 0.1× control (2026-12-01)

Checkpoints from P2 in `data/sft/sft_seeds/`. They use the same recipe and code as the seed-1337 finals: commit `4d67ab1`,
`data/sft_decontam`, B on `data/sft_decontam` without `smol-contraints`. Every SHA256 was checked before its run:

| Checkpoint | SHA256 | Dev loss, P2 (FP16) | Dev loss, P3 (FP32) |
|---|---|---:|---:|
| control seed 1338 | `da4c2836…bfa2` | 1.11732 | 1.117306 |
| control seed 1339 | `f277c11e…3835` | 1.11674 | 1.116720 |
| treatment A seed 1338 | `ed4a611f…5c08` | 1.11963 | 1.119607 |
| treatment A seed 1339 | `d0c72d21…6577` | 1.11930 | 1.119266 |
| treatment B seed 1338 | `b8e47a9f…cb26` | 1.12657 | 1.126548 |
| treatment B seed 1339 | `b0cea740…3e88` | 1.12610 | 1.126083 |
| control, LR 0.1× (6e-5 / 8e-5), seed 1337 | `48c16fa5…1fb0` | 1.15357 | 1.153560 |

P2 notes that control seed 1338 had one FP16 update skipped by the GradScaler, out of about 5,575.

Command, per seed: `sft/eval_checkpoint.py --split dev`, all steps, then `--split test --steps loss`.
- The 0.1× control was run in three parts:
  - dev loss, frozen CE and retention;
  - test loss;
  - prompt set and IFEval.
- The queue ran on the RTX 5070 on 2026-12-01 at 02:22–02:32, then from 15:32 to 22:31, at code `0611755`. Its output is in
  `runs/eval/final_{control,trtA,trtB}_s{1338,1339}/` and `runs/eval/final_control_lr0.1x/`.
- The run was stopped once overnight, at the user's request. The interrupted prompt-set file of control seed
  1338 (45/60 replies) was renamed `prompt_set_chat.partial_killed.jsonl` and regenerated from scratch.
  The 45 replies of the interrupted file are identical to those of the rerun (checked).
- All 10 final runs share the frozen IFEval settings:
  - subset `cc24fca9…`;
  - generator `6bfbb2f4…`;
  - chat template `b0dc0cf5…`;
  - IFEval script `8a1ec424…`;
  - 1,280 new tokens.
- The base model's test loss was also run: **1.885209**.

**Mean ± sample SD over the 3 seeds (1337, 1338, 1339):**

| Metric | Control | Treatment A | Treatment B | Control 0.1× (1 seed) |
|---|---:|---:|---:|---:|
| Dev assistant-token loss | 1.11722 ± 0.00046 | 1.11957 ± 0.00029 | 1.12627 ± 0.00025 | 1.15356 |
| **Test assistant-token loss** | **1.11386 ± 0.00044** | 1.11643 ± 0.00044 | 1.12056 ± 0.00049 | 1.15066 |
| IFEval prompt-level strict | 19.45 ± 0.79% | 19.19 ± 2.02% | 9.69 ± 0.23% | 16.50% |
| IFEval instruction-level strict | 31.50 ± 0.60% | 32.10 ± 2.73% | 19.39 ± 1.23% | 29.41% |
| IFEval prompt-level loose | 21.15 ± 1.13% | 21.35 ± 2.08% | 11.00 ± 0.34% | 18.66% |
| IFEval instruction-level loose | 33.67 ± 0.27% | 34.02 ± 2.57% | 21.57 ± 0.90% | 31.84% |
| IFEval: stops at `<\|assistant_end\|>` (of 509) | 365 ± 11 | 350 ± 20 | 364 ± 12 | 375 |
| IFEval: median reply (tokens) | 235 ± 9 | 240 ± 42 | 185 ± 21 | 178 |
| IFEval: replies with a line repeated ≥ 5× | 88 ± 12 | 99 ± 25 | 77 ± 14 | 81 |
| Prompt set: stops at `<\|assistant_end\|>` (of 60) | 57 ± 0 | 54 ± 2 | 54 ± 2 | 56 |
| HellaSwag `acc_norm` | 35.77 ± 0.12% | 36.77 ± 0.19% | 35.62 ± 0.15% | 37.97% |
| PIQA `acc` | 63.60 ± 0.41% | 63.22 ± 0.41% | 63.57 ± 0.52% | 66.00% |
| ARC-Easy `acc` | 50.62 ± 0.12% | 49.23 ± 0.23% | 50.79 ± 0.52% | 54.34% |
| ARC-Challenge `acc_norm` | 26.14 ± 0.18% | 26.05 ± 0.62% | 25.65 ± 0.18% | 26.02% |
| Mean of the 4 benchmarks | 44.03 ± 0.09 | 43.82 ± 0.10 | 43.91 ± 0.20 | 46.08 |
| Frozen CE | 3.4526 ± 0.0007 | 3.3331 ± 0.0040 | 3.4500 ± 0.0035 | 3.1810 |

Per-seed values are in each `summary.json`. The P3 dev losses match P2's to within 3e-5.

**Paired tests with the seeds.** The protocol was fixed before seeing the seed results, but the tests themselves were not announced in advance:
- *Loss.* A paired t-test over the 3 seeds, pairing each arm with the control of the same seed.
- *IFEval.* Two analyses:
  - McNemar for each seed, on the 509 prompt-level strict outcomes;
  - a sign-flip permutation test over the 509 prompts. Each prompt's outcome is the average over its 3 seeds, and the test uses 100,000 permutations.

| Comparison | Seed 1337 | Seed 1338 | Seed 1339 | Pooled over seeds |
|---|---|---|---|---|
| Dev loss, A − control | +0.00221 | +0.00230 | +0.00255 | +0.00235, t(2) = 23.3, p = 0.002 |
| Test loss, A − control | +0.00259 | +0.00259 | +0.00255 | +0.00258, t(2) = 224, p = 2e-5 |
| Dev loss, B − control | +0.00854 | +0.00924 | +0.00936 | +0.00905, t(2) = 35.4, p = 0.0008 |
| Test loss, B − control | +0.00614 | +0.00775 | +0.00622 | +0.00670, t(2) = 12.8, p = 0.006 |
| IFEval: only control / only A passes, McNemar p | 29 / 35, p = 0.53 | 30 / 26, p = 0.69 | 35 / 29, p = 0.53 | control − A = +0.26 pp, p = 0.84 |
| IFEval: only control / only B passes, McNemar p | 66 / 13, p = 1.1e-9 | 62 / 13, p = 8.4e-9 | 63 / 16, p = 9.4e-8 | control − B = +9.76 pp, p < 1e-5 |
| IFEval: only control / only base (chat) passes, McNemar p | 60 / 69, p = 0.48 | 66 / 79, p = 0.32 | 60 / 77, p = 0.17 | — |

The 0.1× control (seed 1337) against the 0.3× control (seed 1337) and against the base:
- vs the 0.3× control: 27 prompts pass only with 0.1×, 46 only with 0.3×, p = 0.034. Against the other control
  seeds: 30 / 45, p = 0.11 (1338) and 26 / 37, p = 0.21 (1339);
- vs the base in `chat`: 47 pass only with 0.1×, 75 only with the base, p = 0.014.

IFEval is noisy across seeds. Number of prompts passed by 0 / 1 / 2 / 3 of the 3 seeds:
- control: 362 / 47 / 50 / 50;
- A: 363 / 54 / 37 / 55;
- B: 428 / 37 / 21 / 23.

So 97 (control), 91 (A) and 58 (B) prompts depend on the seed. Seed SD of prompt strict:
- control 0.8 pp;
- A 2.0 pp: 21.4, 18.7 and 17.5% for seeds 1337, 1338 and 1339.

The seed-1337 values used for the arm comparison so far were above the mean for both arms.

Strict instruction accuracy by type, mean of 3 seeds, with the per-seed values in brackets:

| Type | n | Control | A | B | 0.1× |
|---|---:|---:|---:|---:|---:|
| `detectable_format:title` | 35 | 85% (83/94/77) | 87% (94/94/71) | 6% (6/6/6) | 86% |
| `detectable_format:constrained_response` | 10 | 73% (70/80/70) | 100% (100/100/100) | 23% (10/30/30) | 50% |
| `detectable_content:number_placeholders` | 25 | 41% (48/36/40) | 25% (36/20/20) | 5% (0/8/8) | 28% |
| `detectable_format:multiple_sections` | 14 | 40% (29/36/57) | 55% (71/50/43) | 17% (14/21/14) | 36% |
| `detectable_format:number_bullet_lists` | 31 | 28% (29/29/26) | 35% (35/35/35) | 2% (6/0/0) | 16% |
| `keywords:forbidden_words` | 49 | 41% (37/43/45) | 40% (35/47/39) | 40% (37/41/43) | 41% |
| `keywords:existence` | 37 | 20% (19/16/24) | 25% (30/24/22) | 22% (19/19/27) | 19% |
| `combination:repeat_prompt` | 40 | 0% (0/0/0) | 0% (0/0/0) | 3% (2/0/5) | 0% |

What the seeds show:
- **Treatment B (no `smol-contraints`).** The halving of IFEval is confirmed on every seed: 9.7 ± 0.2% against
  19.4 ± 0.8%, p < 1e-7 on each seed. B's dev/test loss is also higher (+0.009 / +0.007) on every seed.
  Frozen CE is within 0.007 of the control on each seed. Benchmark differences are below 0.9 pp, under one standard
  error of the benchmark. HellaSwag and ARC-C are lower on all 3 seeds, by 0.1–0.2 and 0.3–0.7 pp.
- **Treatment A vs control.**
  - IFEval: no difference (−0.3 pp, p = 0.84). Seed 1337's +1.2 pp was seed noise: on seed 1338, A is below the
    control.
  - Assistant-token loss: A is worse by a small but very consistent amount. It is +0.0024 on dev and +0.0026 on test, about
    5× the seed SD, and appears on all 3 seeds.
  - Frozen CE: A is lower, 3.333 against 3.453, on all 3 seeds.
  - Benchmarks: A is +1.0 pp on HellaSwag (about 2 standard errors) and −1.4 pp on ARC-E (about 1.4 standard
    errors), with the same sign on every seed.
    The mean of the four benchmarks is equal: 43.8 against 44.0.
- **SFT vs base on IFEval.** On all 3 seeds the control is not better than the base, with p ≥ 0.17.
- **The LR 0.1× control.** It is a single seed and a probe, not an arm.
  - It forgets less: frozen CE is 3.18 instead of 3.45, and the mean of the four benchmarks is 46.1 instead of 44.0.
  - The base reaches 48.4 on that mean, so 0.1× recovers about half of the benchmark loss.
  - The price is assistant-token loss (+0.036 on dev and test) and probably IFEval: 16.5%
    against 20.2% on the same seed (p = 0.034) and 19.4% for the 3-seed mean. Seed 1337 is the control's best seed;
    against 1338 and 1339 the difference is not significant, so one 0.1× seed does not establish it.
  - Of the net 16 instructions lost against the control mean, 14 are `detectable_format` checks: highlighted
    sections −5, bullet lists −4, constrained response −2. Titles do not drop (30/35).
  - The 0.1× run still ends its turns as well as the 0.3× runs: 375/509 IFEval replies stop at `<|assistant_end|>`.
  - So with this data, lowering the LR exchanges forgetting for loss, and probably IFEval. It does not keep the gain for free.

### Training curves from P2's logs (2026-12-02)

P2 sent `metrics.jsonl` and `config.json` of the 9 finals and the 0.1× control, kept in
`data/sft/sft_finals/sft_final_metrics/`. Decisions:
- P2's figure and script are reused, not redone (`docs/figures/sft/finals.png`, `sft/plot_curves.py`, branch
  `p2/sft-trainer` at `92592e0`).
- P2's reading rules apply: last record per step, last shorter train window dropped, A's train loss never compared
  with the other arms.

Checks:
- no duplicates, no NaN;
- final dev loss within 4e-5 of P3's FP32 values for all 10 runs;
- the CSV regenerated from the logs is identical to P2's for the 10 runs;
- control seed 1338 logs `skipped_updates: 1` and has 5,531 updates instead of 5,530, as P2 reported.

Dev loss gaps during training:

| Update | Control, mean of 3 seeds | A − control (seeds 1337 / 1338 / 1339) | 0.1× − control (seed 1337) |
|---:|---:|---|---:|
| 500 | 1.3654 | −0.0013 / −0.0009 / −0.0020 | +0.0113 |
| 1500 | 1.2784 | −0.0012 / −0.0013 / −0.0015 | −0.0014 |
| 2500 | 1.2412 | −0.0021 / −0.0017 / −0.0018 | −0.0083 |
| 3500 | 1.2172 | −0.0017 / −0.0013 / −0.0013 | −0.0121 |
| 4000 | 1.2041 | −0.0020 / −0.0014 / −0.0020 | −0.0107 |
| 4500 | 1.1705 | −0.0001 / −0.0006 / +0.0004 | +0.0057 |
| 5000 | 1.1392 | +0.0010 / +0.0012 / +0.0015 | +0.0230 |
| 5500 | 1.1175 | +0.0022 / +0.0023 / +0.0026 | +0.0358 |

A is below the control until the LR decay (update 3,871) and above it at the end, on every seed. The last dev
evaluation is the best one in all 10 runs.

**Corrections made on 2026-12-02 to the seeds section above and to the report.** The first version (commit `798d43a`):
- compared the 0.1× control only with control seed 1337, the control's best IFEval seed;
- gave "about 100" seed-dependent prompts for every arm;
- stated without a check that the interrupted prompt set would regenerate identically;
- said that B's retention and frozen CE match the control within the seed spread;
- said in the report that neither A nor the control wins outside the loss, ignoring A's lower frozen CE.

### Outputs seen before freezing the preregistered set

Smoke tests of the generator, not part of any set: P2's pilot and the base model on "Write a short list of
three tips for staying focused while studying." and "Explain in detail how photosynthesis works, step by
step."; the base model on 4 IFEval prompts (keys 13, 16, 19, 24, 64 new tokens) to test the pipeline. No
output on the preregistered prompts and no SFT output on IFEval was generated before the set was frozen.

### Blind scoring, failure-case candidates and the prompt-echo analysis (2026-12-07)

**Blind sheet.**
- Models in the sheet, as proposed by P3 and to be confirmed by the team: base `plain`, base `chat`, control, A and B
  at seed 1337. That makes 300 replies. The other seeds are left out to keep the work per scorer at 300 replies.
- Generated with `sft/blind_sheet.py --seed 20261207` into `runs/eval/blind/`:
  - `sheet.csv`, SHA256 `7f1a56f2d1f5a4778e9226318f0a88436247b24e2004ebdb3c501a0900d2e4e3`;
  - `key.json`, SHA256 `0647d97f0ff4ce49fb2e3f299dc90ea61ac966de309a532c5bcf27c0067621b1`.
- **All three members score all 300 replies.** Team decision of 2026-12-07.
  - Each member gets an identical copy, `sheet_P1.csv`, `sheet_P2.csv` or `sheet_P3.csv`, so every reply has three
    independent scores. The rubric asks for at least two.
  - Agreement is reported per pair of scorers (300 shared replies each) and as the mean over the 3 pairs.
- **A split was considered and dropped.** On the same day the team first chose a split: 200 replies each, every
  reply scored twice. `blind_sheet.py --scorers` implements it (key `0eb66c35…3c04`). Nothing was scored with it:
  the per-scorer sheets were deleted, and the key without the assignment was regenerated, byte-identical to
  `0647d97f…`. The option stays in the code.
- A first sheet, made with the default seed 20261128, was deleted unused. A check printed the model labels of its
  first 10 items in a session a scorer (P3) could see, so the sheet was regenerated with a new seed.

Two code changes:
- `blind_sheet.py` now writes UTF-8 with BOM, so Excel opens it correctly.
- The key stores the SHA256 of each reply.

**Scoring script.** `sft/score_blind.py`, with tests in `tests/test_score_blind.py`. It follows `RUBRIC.md`:
- a 2-point disagreement on A, B or C stops the script and lists the items in `to_discuss.csv`; the agreed scores
  go in `--resolved`;
- otherwise the mean over the scorers is used;
- agreement is reported as exact agreement and quadratic-weighted Cohen's kappa per criterion;
- per model: mean A+B+C (± SE over the 60 prompts, also per category), share A = 2, share D = 1.

Each item's final score is the mean of its scorers (all three here).

Paired comparisons (`--compare`) are exploratory, since the rubric does not preregister them.

Instructions for the scorers: `docs/P3_blind_scoring.md`.

**Scoring page by P2** (2026-12-08). `sft/blind_scorer.html`, merged in `795ca40`, is optional for the scorers.
P3 reviewed it:
- it makes no network requests, loads no external files, shows only the chosen sheet and writes only `A`–`D`
  and `notes`;
- a Python port of its CSV parser and writer, run on the real `sheet.csv`, gives the same bytes as Python's
  `csv.writer`, and all 300 reply hashes match the key;
- the browser's `file.text()` drops the leading BOM, so a sheet saved by the page has none. `score_blind.py` reads
  it either way (`utf-8-sig`). Only Excel would need it imported as UTF-8.

Checked on a real partial sheet saved by the page (P2, 3 rows scored, file not kept in the repo):
- 0 reply-hash mismatches, no fixed column changed, no invalid values;
- `score_blind.py` rejects it only for the 1,188 empty score cells, as expected for a partial sheet;
- the file is 9 bytes larger than `sheet.csv`: +12 for the scores, −3 for the dropped BOM. So, apart from the scores,
  it is byte-identical. The scores were not looked at.

**Failure-case candidates** (`sft/failure_candidates.py`).
- Five rules (R1–R5), fixed before reading the matching outputs, select IFEval prompts by the per-prompt
  results of the base, the 3 control seeds and the 3 B seeds.
- Matches: R1 92, R2 20, R3 20, R4 40, R5 21. The first 4 per rule, with excerpts, are in
  `runs/eval/failure_candidates.md`.
- IFEval only, so the preregistered set stays blind. The final pick is made with P1.

**IFEval and copying the prompt** (`sft/ifeval_echo.py`, post hoc). Reading the candidates showed that the base,
in `chat`, usually repeats the request before anything else. Measured:
- The official verifier on the prompt text itself, used as the reply, gives **26.5% prompt strict** and 37.3%
  instruction strict. That is higher than every evaluated model.
- Echo means that the reply's first 40 words contain 8 consecutive words of the prompt's start.
  - Base `chat`: 401/509 replies echo the prompt. For 68 of its 112 passing prompts, the reply echoes and the
    prompt alone passes. 160 of its 271 passed instructions are counted this way, among them 28/31 `keywords:existence`
    and 28/30 `title`.
  - Base `plain`: 248 echoes; 35 of 114 passing prompts.
  - Control: 14, 19 and 20 echoes (seeds 1337, 1338, 1339); 1, 0 and 3 passes.
  - A: 16 echoes, 2 passes; B: 27 echoes, 3 passes.
- These counts show that the copy is enough, not that it is the cause.

**Corrections to the report.**
- *The base's IFEval advantage on keywords.* It was called a length artefact; it comes from copying the prompt.
- *`repeat_prompt` at 0% for SFT.* It was attributed to loops. On these 40 prompts the control loops in only 5, 7 and 7
  replies (seeds 1339, 1337, 1338). In 20, 21 and 24 it answers in under 100 tokens without the repetition.

### Blind scoring: the three sheets and the disagreements (2026-12-08)

The three filled sheets are in `runs/eval/blind/filled/`. SHA256:
- P1 `eabc202b…`;
- P2 `e32fb0c2…`;
- P3 `3f0ef9df…`.

`score_blind.py` accepts all three: 300 items each, reply hashes as in the key, valid scores. Notes: 2 rows (P1), none
from P2 and P3.

Agreement over the 300 replies:

| Criterion | Exact agreement, mean over pairs | Quadratic-weighted κ, mean over pairs | κ per pair (P1-P2, P1-P3, P2-P3) |
|---|---|---|---|
| A (follows the check) | 0.740 | 0.670 | 0.677, 0.673, 0.659 |
| B (content) | 0.803 | 0.798 | 0.822, 0.796, 0.776 |
| C (fluency) | 0.849 | 0.823 | 0.822, 0.828, 0.820 |
| D (acceptable, 0/1) | 0.938 | 0.870 | 0.855, 0.806, 0.949 |

**2-point disagreements.** There are 86 2-point disagreements on 69 replies, where at least one scorer gave 0 and
another gave 2:
- by criterion: A 36, B 23, C 27;
- by category: nonsense 28, multi_turn 19, brief 15, task 12, format 12.

The rubric says these are discussed and the agreed score recorded, so the script stops.

Decisions:
- **No model-level result is computed before the discussion.** The rule that the mean is used only for 1-point
  disagreements is kept. A majority or median rule over three scorers would be a change made after seeing the scores.
- **Discussion page.** `sft/blind_discuss.py` writes `runs/eval/blind/discuss.html`, a read-only page. For each of
  the 69 replies it shows:
  - check, conversation and reply;
  - the disputed criteria with the three scores;
  - the notes.

  It reads only the filled sheets, not the key, so the discussion stays blind.
- **Where the agreed scores go.** They go in the `score` column of `runs/eval/blind/resolved.csv`, a copy of
  `to_discuss.csv`.
  - `score_blind.py --resolved` now skips rows with an empty score, so a partly filled file is accepted.
  - The rows still open are listed again in `to_discuss.csv`, which no longer overwrites the agreed scores.
- **Tests.** The test of the 2-point rule also covers the page and a partly filled resolved file. The 24 P3 tests pass.
- **Interactive page (2026-12-12).** The discussion page records the agreed scores itself:
  - "Open resolved.csv", then one click per disputed criterion. Each click writes the file in place with the File
    System Access API (Chrome/Edge), as P2's scoring page does; other browsers can download the updated file.
  - It shows the progress and the rubric, and can hide the replies already settled.
  - Its JavaScript was checked in headless Edge on the real 86 rows:
    - loading and saving an unchanged file gives the identical text (BOM, CRLF);
    - each click writes its own row and × restores the original;
    - a filled file reloads with its scores;
    - a file without the item/criterion/score columns is rejected.

    Writing to disk needs a user click, so it is not part of the headless check.

### Blind scoring: results (2026-12-12)

The three scorers discussed the 86 2-point disagreements together on the discussion page and recorded all 86 agreed
scores in `runs/eval/blind/resolved.csv`:
- agreed values: 37 at 0, 22 at 1, 27 at 2;
- against the mean of the three scorers: 42 lower, 29 higher, 15 equal.

Only after that was the key used. Command: report section 2, with `--resolved` and four exploratory `--compare`.

| | Base plain | Base chat | Control | A | B |
|---|---:|---:|---:|---:|---:|
| A+B+C (± SE, 60 prompts) | 0.94 ± 0.18 | 0.14 ± 0.07 | 3.54 ± 0.22 | 3.58 ± 0.22 | 3.56 ± 0.25 |
| Share A = 2 | 6.1% | 0.0% | 24.4% | 25.0% | 34.4% |
| Share D = 1 | 36.1% | 1.7% | 92.8% | 89.4% | 86.7% |
| A+B+C with the 86 cases averaged instead of resolved | 0.92 | 0.16 | 3.60 | 3.67 | 3.61 |

Exploratory sign-flip tests on the per-prompt A+B+C:

| Comparison | Difference | p |
|---|---:|---:|
| A − control | +0.03 | 0.89 |
| B − control | +0.02 | 0.96 |
| control − base plain | +2.61 | < 10⁻⁴ |
| base plain − base chat | +0.79 | < 10⁻⁴ |

On nonsense prompts the mean A is 0.14 (control), 0.22 (A) and 0.19 (B), while C is 1.5–1.6. A ≥ 1.5 in 0, 1 and 1 of
12 replies respectively.

Per category, criteria means and agreement: report 3.8; full numbers in `scores.json`.

Figures: `sft/plot_blind.py` → `docs/figures/sft/prereg_{overview,by_category,per_prompt}.png`.
- They are in the style of P2's `plot_curves.py`: matplotlib, the same arm colours, bases in grey.
- They read `scores.json`, to which `score_blind.py` now adds `per_prompt_ABC`.
- The SFT checkpoints are at seed 1337.
- IFEval is shown next to the human score, together with the 26.5% scored by copying the prompt.

**Consistency on identical replies (checked after unblinding).** 20 pairs of byte-identical replies to the same prompt
come from different arms (25 items).
- 13 pairs got identical scores from all three scorers.
- 7 differ by 0.33–1.67 on the final A+B+C, mostly on A. For example, `fmt-09`, control vs A: 1.67.
- `brief-04` is not byte-identical: the base's reply has an extra leading space. The text shown is the same ("Yes, the
  Sun is a planet."), yet the scores are 3.7 for the base and 2.0 for the control.

So differences of one or two points on single replies are within scorer noise. This is in report section 6.

**Failure-case candidates from the preregistered set (2026-12-12).** `sft/failure_candidates.py` has four more rules,
written after unblinding:
- S1: control below base plain, 7 prompts;
- S2: all arms ≤ 2, 7 prompts;
- S3: arms differ by ≥ 3, 11 prompts;
- S4: control at the 512-token limit, 3 prompts.

All matches are listed in `runs/eval/failure_candidates.md`.

Reading:
- The human scores separate SFT from the base clearly. IFEval does not, because of the echo (3.7).
- They do not separate the arms.
- B's IFEval drop does not show in the overall score. This is a hypothesis (IFEval-specific formats), not a result:
  one seed, 60 prompts.

**Correction (2026-12-13).** The report said that the preregistered set "does not use IFEval's templates". That was
wrong: 8 of the 12 format prompts ask for a constraint type that IFEval also verifies, and `fmt-06` asks for
`<<title>>` itself. The 8 are `fmt-02`, `04`, `05`, `06`, `08`, `09`, `10` and `12`. The split was made after seeing the
scores (A+B+C, seed 1337, sign-flip permutation test with 20,000 permutations):

| Prompts | Control | A | B | B − control, p |
|---|---:|---:|---:|---|
| 8 with an IFEval constraint type | 3.83 | 3.75 | 2.79 | −1.04, 0.22 |
| other 52 | 3.50 | 3.55 | 3.68 | +0.18, 0.51 |

The hypothesis stands, but for a different reason: the overlap with IFEval is small, not zero. Report section 4 is
corrected. It also quoted seed-1337 values for forbidden words and bullet lists (37%, 29%); they are now the 3-seed
means of table 3.4 (41%, 28%).

### Failure cases selected with P1 (2026-12-12)

P3 proposed 7 cases from the R and S rules, each with a data question. P1 answered with counts from
`python -m sft.instruction_patterns data/sft_decontam/train.jsonl`. These are regex counts, so lower bounds.

Final list (report section 5):

| # | Case | Cause |
|---|---|---|
| 1 | Base copies and continues (IFEval 227) | Template |
| 2 | B drops `<<title>>` (IFEval 337) | 20 title requests left in B's train, against 6,261 in the full train |
| 3 | `repeat_prompt` (IFEval 288) | only 13 train conversations match IFEval's wording of the request, in every arm |
| 4 | Refusal template on `multi-06` | 276 conversations have a reply opening with "I'm sorry … but as an AI", all `smol-summarize-5k`, with a system message casting the assistant as an AI; only 19 conversations challenge the assistant ("are you sure") |
| 5 | Loops to the limit (`nonsense-08`, `fmt-03`, IFEval 321) | Decoding, greedy with no repetition penalty |

Shorter notes:
- `[Your Name]` (IFEval 1069): 946 train conversations have a reply containing it; that this causes the loop is not shown;
- false premises (`nonsense-01`/`06`): no evidence in the data, but regexes cannot rule it out;
- `task-01` / `brief-08` as a single-seed caution.

P1's wording fixes (same day): the counts are conversations, not replies; the system messages cast the assistant as an AI (P1 read all 276), the example "virtual assistant for email management" came from a reply; "at most 13" became "only 13 match IFEval's wording" (regex lower bound); for the loops, "we did not look for a data source". P1's section 7 uses the same wording.

The pilot examples of the earlier draft (IFEval 1561, 1531, 1379) and IFEval 1180 were dropped: they have no data
link, and the pilots are not final checkpoints.

## Open points

- Blind scoring of the preregistered set. All outputs exist:
  - base `plain`/`chat`;
  - the 3 arms × 3 seeds;
  - the 0.1× control.

  Done (2026-12-12): sheets filled, disagreements discussed, results in report 3.8.

  After the report, publish the blind-scoring package in `docs/eval/blind/` (P2's proposal):
  - key;
  - the three sheets;
  - the resolved scores;
  - `scores.json`;
  - the command used.

  Before publishing:
  - check the notes;
  - check that scorers appear only as P1/P2/P3.
- Done: failure cases selected with P1 (2026-12-12, report section 5).
- Done: train/dev curves with P2 (2026-12-02, report 3.6).
- Done: the IFEval subset and the preregistered set were sent to P1 and P2 before the final runs; P1/P2 built `data/sft_decontam`.
- `tests/test_evaluate_loss.py` fails on Windows only at cleanup (`WinError 32`: the temporary `val.bin` is still memory-mapped when `TemporaryDirectory` deletes it); its assertions pass. Pre-existing, unrelated to the P3 changes.
- Requested by P2: send the frozen IFEval subset and preregistered prompt set to P1 (decontamination) and P2 before the final runs; tell P2 when GPU slots are needed and for how long (max 4 concurrent jobs).
