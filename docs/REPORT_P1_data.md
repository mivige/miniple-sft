# Data and template (Track E) – draft, P1

Draft of the data and template part of the team report (`templates/REPORT.md`). The template and the data pipeline
go into *Method*, the commands and hashes into *Reproduction*, the statistics into *Results*, and the caveats into
*Cost and limitations*. Status on 2026-12-12: the template and all data used by the final runs are complete, and the
failure cases were selected with P3 (`docs/REPORT_P3_evaluation.md`, section 5).

Every number comes from `data/sft/manifest.json`, `data/sft_decontam/manifest.json`, `docs/SFT_LEDGER.md` (P2) or
`docs/RICK.md` (P1's log), and was produced by the scripts named next to it.

## 1. Chat template

**Module.** `sft/chat_template.py` (v0) is the only place where a conversation becomes token ids. The trainer (P2),
the loss evaluator and the generator (P3) all call it, so training and evaluation see exactly the same layout.
- `render(messages) -> (ids, loss_mask)`: full conversation, for training and for held-out loss.
- `render_prompt(messages) -> ids`: generation prompt, ending with `<|assistant_start|>`.
- `fits(ids)`: length check, used by the data preparation.

**Layout.** It uses the five special tokens that already exist in the frozen tokenizer, which is not modified:

```
<|bos|> <|user_start|> U1 <|user_end|> <|assistant_start|> A1 <|assistant_end|>
        <|user_start|> U2 <|user_end|> <|assistant_start|> A2 <|assistant_end|> ...
```

IDs: `<|bos|>` 32759, `<|user_start|>` 32760, `<|user_end|>` 32761, `<|assistant_start|>` 32762,
`<|assistant_end|>` 32763. There is one `<|bos|>` per conversation.

**Loss mask.** Same length as `ids`; `mask[j] = 1` means that `ids[j]` is a target with loss.
- 1 on the content of every assistant turn and on its closing `<|assistant_end|>`, so that the model learns to stop.
- 0 on `<|bos|>`, on the user turns and on `<|assistant_start|>`.
- With the shift `x = ids[:-1]`, `y = ids[1:]`, the trainer and the evaluator use `mask[1:]` for `y`. Since
  `mask[0]` is always 0 (`<|bos|>`), the shift loses no loss token.

**Conventions.**

| Case | Decision | Reason |
|---|---|---|
| `system` message | Allowed only as the first message; merged into the first user message as `system + "\n\n" + user` | The tokenizer has no system token. Same choice as nanochat, where our tokenizer comes from [1], and as Gemma 1–3 [2] and Llama 2 [3] |
| Roles | `user` and `assistant` alternate, starting with `user`; anything else raises `ValueError` | A fixed layout makes the mask unambiguous |
| Empty content | Empty or whitespace-only messages raise `ValueError` | A loss on an empty reply would teach the model to stop at once. Our own reasoning: we found no study of it |
| Special-token strings in the text | Tokenized as plain text (`encode_special_tokens = True` on a private tokenizer instance); content otherwise unchanged | A literal `<\|assistant_end\|>` in a reply must not end the turn. Equivalent to nanochat's `encode_ordinary` [1] |
| Length | Conversations with `len(ids) > 2048` are **dropped** by the data script; `render` never truncates | A truncated reply would be a broken training example. nanochat truncates instead [1] |
| Multi-turn | Loss on **every** assistant turn | Every reply is a valid example; nanochat does the same [1] |

**Example.** Output of `python -m sft.show_mask` on a single-turn conversation: 17 tokens, 6 with loss.

| pos | token | loss | | pos | token | loss |
|---:|---|:---:|---|---:|---|:---:|
| 0 | `<\|bos\|>` | 0 | | 9 | `<\|user_end\|>` | 0 |
| 1 | `<\|user_start\|>` | 0 | | 10 | `<\|assistant_start\|>` | 0 |
| 2–8 | `What` ` is` ` ` `2` `+` `2` `?` | 0 | | 11–15 | `It` ` is` ` ` `4` `.` | **1** |
| | | | | 16 | `<\|assistant_end\|>` | **1** |

`render_prompt` on the same conversation gives exactly the first 11 ids, ending with `<|assistant_start|>`. The
multi-turn, system and sanitization examples are produced by the same command.

**Tests** (`tests/test_chat_template.py`, 13 tests, CPU only, `python -m unittest tests.test_chat_template -v`):
- the expected (token, mask) sequence, written out by hand, for one single-turn and one multi-turn conversation;
- shift alignment: the targets with loss decode to exactly `"It is 4.<|assistant_end|>6.<|assistant_end|>"`;
- every `<|assistant_end|>` has loss; `render_prompt` is an exact prefix of `render` at every user turn;
- sanitization: all 9 special-token strings of the tokenizer, written inside user and assistant text, produce only
  the 5 structural IDs. Counter-check: with `encode_special_tokens = False` this test fails;
- 8 malformed conversations are rejected, and the input is never modified.

## 2. Dataset choice

**Choice.** `HuggingFaceTB/smol-smoltalk` at revision `f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc`, Apache-2.0,
English, 484,570 conversations (original train 460,341 + test 24,229).
- It is the filtered version of SmolTalk built for the 135M and 360M SmolLM2 models. Its authors removed "complex
  instruction-following tasks (e.g., function calling) and hard examples … to better align with the models'
  capacity" [4, §6]. Our model has 146M parameters.
- nanochat, the project our tokenizer comes from, uses it for its own SFT [5].
- The original train and test splits are **pooled and re-split** by us (section 3): 239 exact duplicates sit across
  the original split.

**Candidates** (Hugging Face Hub metadata and dataset cards at the listed revisions, read on 2026-11-27 [6]):

| Dataset | Revision | License | Language | Size | Why not chosen |
|---|---|---|---|---|---|
| `HuggingFaceTB/smol-smoltalk` | `f73fe857` | Apache-2.0 | English | 460,341 + 24,229 | **chosen** |
| `allenai/tulu-3-sft-mixture` | `b14afda6` | ODC-BY; subsets under other licenses, some non-commercial | ~70 languages | 939,343 | Built for 8B+ models, much math and code; too varied for 146M |
| `HuggingFaceH4/ultrachat_200k` | `8049631c` | MIT | English | 207,865 + 23,110 | Below SmolTalk on IFEval in the SmolLM2 SFT ablation (1.7B base, 1 epoch each): 27.26 vs 46.67 [4, Appendix F, Table 10] |
| `OpenAssistant/oasst1` | `fdf72ae0` | Apache-2.0 | 35 languages | 84,437 messages (~10k trees) | Small, multilingual, tree format |

**Limit of the evidence.** No study compares these datasets on a model of about 150M parameters: the SmolLM2 SFT
ablation fine-tunes the 1.7B base model [4, §4.1, Appendix F]. The choice is the best supported one, but for our model it is a hypothesis.

**Composition** (column `source`, original train + test, counted on the pinned revision):

| Source | Conversations | % | Content |
|---|---:|---:|---|
| `smol-magpie-ultra-short` | 285,000 | 58.8 | General synthetic conversations |
| `self-oss-instruct` | 50,661 | 10.5 | Python code |
| `openhermes-50k` | 50,000 | 10.3 | Mixed instructions; 41% have a system message (random sample of 10k conversations) |
| `smol-contraints` | 36,236 | 7.5 | Instructions with IFEval-style constraints |
| `smollm-rewrite-30k` | 28,075 | 5.8 | Rewriting, task given in the system message |
| `smol-summarize-20k` | 20,285 | 4.2 | Summaries |
| `smol-summarize-5k` | 5,000 | 1.0 | Summaries of longer texts |
| `longalign` | 3,734 | 0.8 | Long texts; all over 2,048 tokens, so all dropped |
| `explore-instruct-rewrite` | 3,200 | 0.7 | Short rewriting tasks |
| `everyday-conversations` | 2,379 | 0.5 | Small talk |

**`smol-contraints` and IFEval.** Its authors describe it as instructions "similar to the ones found in IFEval",
decontaminated against IFEval with a 10-gram overlap [4, §5.1.2]. Reading samples confirmed it: "P.S.", required
keywords, word limits, `[placeholder]`s. We therefore kept it in the main data, ran our own decontamination
against P3's IFEval subset (section 4) and made it the data ablation: treatment B is trained without it.

**Amount.** No subsampling: every conversation that passes the filters is used. P2's pilots then chose one epoch
(`docs/REPORT_P2_training.md`, section 3).

## 3. Preparation pipeline

`python -m sft.prepare_sft_data` (`sft/prepare_sft_data.py`, CPU only) turns the 484,570 pooled conversations into
`data/sft/{train,dev,test}.jsonl` and `manifest.json`. Each line follows the format frozen at kickoff, with
`id = <source>:orig_<original split>:<row>` and `source = HuggingFaceTB/smol-smoltalk@f73fe857…`. Message contents
are stored unchanged; a leading system message is merged only by `render`.

**Rules.** They are applied in this order, and a conversation is counted under the first rule that fires. The
quality rules F1, F2 and F4 were measured on a random sample of 10,000 conversations (seed 1337) before being
run on the full data.

| Rule | Definition | Dropped | By source |
|---|---|---:|---|
| `invalid_structure` | `render` rejects it (roles, empty content) | 0 | — |
| `ends_with_user` | Last message is from the user. Dropped, not edited | 268 | `everyday-conversations` 268 |
| `too_long` | `len(ids) > 2048` after `render` | 5,822 | `longalign` 3,734, `smol-summarize-5k` 1,491, `smol-summarize-20k` 313, `openhermes-50k` 282, other 2 |
| F1 summary truncated | `smol-summarize-20k` only: last reply does not end with `. ! ? " ' ” ’ ) ] *` | 1,538 | `smol-summarize-20k` 1,538 |
| F2 non-English | A reply with > 30% non-Latin letters, or ≥ 15 words, no code block, < 6% English function words and < 1% code characters | 734 | `openhermes-50k` 655, `smol-summarize-5k` 37, `smol-magpie-ultra-short` 32, `smol-contraints` 7, other 3 |
| F4 repeated reply | The same assistant reply in ≥ 3 turns | 39 | `smol-summarize-5k` 36, `smol-magpie-ultra-short` 3 |
| Benchmark overlap | Section 4 | 32 | Section 4 |
| Exact duplicate | Section 3, *Deduplication* | 3,166 | `smol-contraints` 2,833, `openhermes-50k` 213, `smol-magpie-ultra-short` 115, other 5 |
| **Total** | | **11,599 (2.4%)** | 472,971 kept |

On the sample, F1 had about 1 false positive in 38 and F2 3–4 in 16. Both are kept because they cost little data.

**Rules measured and not adopted.** Refusals and "As an AI" (mostly reasonable caveats), generic truncation (about
75% false positives), repeated lines (legitimate code), very short replies (legitimate multiple-choice answers),
mojibake (in user text only), and capacity filters (replies > 1,024 tokens, conversations > 1,536 tokens, LaTeX).
After the 2,048-token limit, none of the capacity filters saves a meaningful number of tokens without cutting large
parts of `smol-magpie-ultra-short`. One more rule was rejected on purpose: dropping `smol-summarize-20k` replies with
more than 3 sentences when the system message forbids it (118 rows). A filter that checks instructions the way the
evaluator does would fit the data to the test.

**Deduplication.** Normalization for every text comparison: NFKC, lowercase, words = `[^\W_]+`.
- **Exact.** Key = SHA1 of the normalized system message and user turns, with their roles. The first occurrence is
  kept (original train before test, then by row). The system message is part of the key because in
  `smollm-rewrite-30k` the same user text with a different system message is a different task. 3,166 removed,
  239 of them copies across the original train/test split.
- **Near-duplicates** are not removed: they are grouped into clusters, and each cluster goes to a single split.
  - MinHash on 5-word shingles of the normalized user turns (shingles never cross messages; a message with fewer
    than 5 words is one shingle).
  - 128 permutations `h(x) = (a·x + b) mod 4294967291` over CRC32, with `a` and `b` drawn with seed 1337; LSH
    with 16 bands × 8 rows.
  - Every pair inside a shared bucket is compared and merged (union-find) when the estimated Jaccard is ≥ 0.75. The
    definition of a near-duplicate is Jaccard ≥ 0.8; the margin covers the estimation error (about ±0.035 with 128
    permutations).
  - Result: 3,547 clusters with more than one conversation, containing 13,149 conversations. The largest has 1,886:
    `smol-contraints` conversations joined through their shared constraint phrases (by transitivity).

**Split.** By conversation, before any batching, with seed 1337:
- clusters (singletons included) are shuffled;
- dev and then test are filled to exactly 2,000 conversations, using only clusters of at most 3 conversations;
- everything else goes to train.

Clusters larger than 3 always go to train, so that a single large cluster cannot fill part of dev or test. In a first
run, one cluster of 316 `smol-magpie-ultra-short` riddles would have been 16% of a 2,000-conversation split. The script asserts that dev and test have
exactly 2,000 conversations and that no cluster is split.
Result: train 468,971, dev 2,000, test 2,000. The source proportions of dev and test follow those of train
(section 5).

## 4. Decontamination

Decontamination happens in two steps. Retention benchmarks are handled inside the preparation script, before
deduplication and split, so dev and test keep exactly 2,000 conversations each. P3's evaluation sets are handled
afterwards, on train only, once P3 had frozen them. Every final run trains on the output of the second step,
`data/sft_decontam`.

**Step 1: retention benchmarks** (`sft/prepare_sft_data.py`, rule `bench_*`).
- Sets: the same datasets, revisions and splits as `scripts/evaluate.py`, plus GSM8K:

  | Benchmark | Dataset @ revision, split | Text protected per item |
  |---|---|---|
  | HellaSwag | `Rowan/hellaswag@218ec52e`, validation | context + each ending |
  | PIQA | `baber/piqa@142f6d73`, validation | goal + each solution |
  | ARC-Easy / ARC-Challenge | `allenai/ai2_arc@210d026f`, test | question, and question + each choice |
  | GSM8K | `openai/gsm8k@740312ad` (`main`), test | question, answer |

- Match: normalized word 13-grams (section 3 normalization), hashed with 64-bit BLAKE2b. 32-bit hashes would give
  too many false alarms against about 2M benchmark 13-grams.
- A conversation is dropped if **any message, of any role**, shares at least one 13-gram with any item.
- Dropped: HellaSwag 5, PIQA 0, ARC-Easy 22, ARC-Challenge 2, GSM8K test 3, **32 in total**.
- GSM8K train is not an evaluation set: the 2,495 overlapping conversations are tagged, not dropped (train 2,468,
  dev 14, test 13; ids in `data/sft/gsm8k_train_overlap_ids.txt`). They are `openhermes-50k` prompts with worked
  examples in the user turn, which has no loss.
- A hand check of the 32 found real cases (an ARC question used as a user prompt; the GSM8K test problem "Bella
  bought stamps") and coincidental generic sentences (a statement of Newton's first law, a WikiHow sentence). The
  rule is therefore conservative: it also drops a few false positives, at a cost of 32 conversations.

**Step 2: P3's evaluation sets** (`python -m sft.eval_decontam --src data/sft --out data/sft_decontam`, script by P3).
- Match file `sft/eval_sets/decontam_ngrams.json`, SHA256
  `bb4132f3dda608edc51b83f2dc15179b1820079b5cb3ba24a82fb53bd250c4dc` (frozen by P3, re-checked by P1).
  - Contents: 509 IFEval prompts (P3's subset) and the 60 prompts of the preregistered set, 12,698 13-grams in total,
    with the same normalization and hashes as step 1.
  - The 807 13-grams of the IFEval verifier's own instruction descriptions are excluded. `smol-contraints`
    phrases its constraints with those templates: with them, 70 of the 2,000 dev conversations match, all on
    template phrases only.
  - The 54 texts shorter than 13 words are matched as whole-word substrings, because a 13-gram check cannot see them.
- A train conversation is removed if any message matches. Dev and test are copied byte-identical.
- Removed from train: **483 of 468,971** (0.1%): `smol-contraints` 480, `smol-magpie-ultra-short` 2,
  `everyday-conversations` 1. 468,488 are kept.

**What the 483 are** (P1's hand check of every match):
- They hit 27 evaluation items: 485 IFEval hits and 3 prompt-set hits. Five IFEval prompts (1219, 2887, 2372, 2683,
  2908) account for 375 of the removals.
- Almost all matching 13-grams are constraint phrases, not task content. A typical one is "of your response please
  explicitly add a postscript starting with p s the": the **junction of two IFEval templates**. The exclusion list
  removes each template alone, but not pairs of consecutive templates.
- Real task content: 3 prompt-set matches (e.g. "write a python function that returns the sum of a list of
  numbers") and possibly 1 IFEval match (prompt 2801).
- So the 483 are **removed conservatively, mostly for constraint boilerplate**; they are not 483 contaminated
  conversations. Removing too much cannot contaminate, and it costs 0.1% of train.

**Dev and test were not filtered.** 4 dev and 1 test conversations still match, all `smol-contraints`, all on the
same template junctions. They were kept on purpose: they are false positives, and none of them copies a task.

**Treatment B** (`data/sft_decontam_no_smol-contraints`, built by P2 with `sft/make_train_variant.py` from
`data/sft_decontam`) also removes the remaining 32,639 `smol-contraints` conversations from train (435,849 kept). Its
dev and test are the same files. Its own manifest records the parent manifest hash, the rule, the counts and the
SHA256 of every file (`docs/SFT_LEDGER.md`).

**What decontamination does not cover.**
- 13-grams do not detect paraphrases or translated items.
- The pretraining corpus of the base model was not decontaminated by us. The comparison of base and SFT on the same
  benchmarks controls for it.
- `smol-contraints` (control and treatment A) teaches the **same constraint templates** that IFEval checks, with
  different tasks. IFEval results of those arms measure following constraint templates seen in training, not
  generalization to unseen kinds of instructions. Treatment B, without them, isolates this effect.

## 5. Statistics

**Definitions** (`docs/PROTOCOL.md`, *What counts as a token*):
- input tokens = non-padding tokens the model reads, `len(ids) − 1` per conversation after the shift. This is how
  P2's ledger counts them. P1's `data/sft/manifest.json` counts `len(ids)`, one more per conversation;
- loss tokens = assistant content + `<|assistant_end|>`, in every assistant turn;
- length = `len(ids)` per conversation.

The train rows of `data/sft_decontam` and treatment B were computed by rendering every conversation
(`python -m sft.data_stats <file> [--exclude-source smol-contraints]`). The same computation on `data/sft/dev.jsonl` reproduces the manifest exactly, and the input and loss
token totals equal those in P2's ledger (`sft_train.py --prepare-cache-only`). Dev and test come from the manifest.

| Split (data dir) | Used by | Conversations | Messages | Assistant turns | With system | Input tokens | Loss tokens | Length p50 / p90 / p99 / max |
|---|---|---:|---:|---:|---:|---:|---:|---|
| train (`data/sft`) | pilots | 468,971 | 2,169,162 | 1,049,786 | 69,590 | 365,370,589 | 299,032,421 | 854 / 1,310 / 1,481 / 2,048 |
| **train (`data/sft_decontam`)** | final control, treatment A | **468,488** | 2,168,182 | 1,049,296 | 69,590 | **365,235,934** | **298,951,846** | 855 / 1,310 / 1,481 / 2,048 |
| **train (`data/sft_decontam_no_smol-contraints`)** | final treatment B | **435,849** | 2,102,904 | 1,016,657 | 69,590 | **358,241,197** | **294,562,082** | 915 / 1,316 / 1,489 / 2,048 |
| dev (all three dirs) | model selection | 2,000 | 9,210 | 4,454 | 302 | 1,535,054 | 1,254,252 | 825 / 1,309 / 1,509 / 1,914 |
| test (all three dirs) | final checkpoints only | 2,000 | 9,245 | 4,470 | 305 | 1,552,986 | 1,269,667 | 845 / 1,306 / 1,518 / 1,763 |

About 82% of the input tokens carry loss: the replies are long compared with the prompts.

**Sources per split.** Dev and test follow the train proportions; the largest gap is 1.8 points (`smol-magpie-ultra-short` in dev).

| Source | train (control, A) | train (B) | dev | test |
|---|---:|---:|---:|---:|
| `smol-magpie-ultra-short` | 282,442 (60.3%) | 282,442 (64.8%) | 1,170 (58.5%) | 1,213 (60.6%) |
| `self-oss-instruct` | 50,222 (10.7%) | 50,222 (11.5%) | 223 (11.2%) | 215 (10.8%) |
| `openhermes-50k` | 48,432 (10.3%) | 48,432 (11.1%) | 205 (10.2%) | 207 (10.3%) |
| `smol-contraints` | 32,639 (7.0%) | 0 | 152 (7.6%) | 124 (6.2%) |
| `smollm-rewrite-30k` | 27,818 (5.9%) | 27,818 (6.4%) | 118 (5.9%) | 138 (6.9%) |
| `smol-summarize-20k` | 18,281 (3.9%) | 18,281 (4.2%) | 86 (4.3%) | 66 (3.3%) |
| `smol-summarize-5k` | 3,406 (0.7%) | 3,406 (0.8%) | 14 (0.7%) | 13 (0.7%) |
| `explore-instruct-rewrite` | 3,161 (0.7%) | 3,161 (0.7%) | 18 (0.9%) | 17 (0.8%) |
| `everyday-conversations` | 2,087 (0.4%) | 2,087 (0.5%) | 14 (0.7%) | 7 (0.3%) |

**Size of the treatment B change.** Removing `smol-contraints` takes away 7.0% of the train conversations, but
only 1.9% of the input tokens (6,994,737) and **1.5% of the loss tokens** (4,389,764): its conversations are short
(median length 172 tokens in the 10k sample, against 1,123 for `smol-magpie-ultra-short`). B therefore changes
the *kind* of data much more than the *amount*.

## 6. Correctness checks

**Unit tests** (CPU only, no download; `python -m unittest tests.test_chat_template tests.test_prepare_sft_data -v`,
24 tests, all passing on 2026-12-08):
- `tests/test_chat_template.py` (13): section 1;
- `tests/test_prepare_sft_data.py` (11): normalization; duplicate key with and without a system message; F1 only on
  `smol-summarize-20k`; F2; F4; rule order (structure before quality); a benchmark 13-gram is found in any role;
  near-duplicates ignore the system message and do not crash on empty text; the MinHash estimate is close to the
  exact Jaccard; clusters; split sizes, no split cluster, and determinism.

**Checks inside the script** (`verify_outputs`, run on every preparation before the manifest is written):
- schema of every line; counts per split; ids unique and disjoint across splits; no exact prompt duplicate across
  splits;
- every dev and test conversation and 0.5% of train re-rendered from the written files;
- files are written as `.tmp` and renamed only at the end, so an interrupted run never leaves a partial split.

**Independent check** (`python -m sft.check_sft_data --data-dir <dir>`, `sft/check_sft_data.py`). It does not reuse
the pipeline's deduplication or split code, and it reads only the written files. It ran on `data/sft` before the
data were handed over, and again on the final `data/sft_decontam` on 2026-12-08.

| Check | Method | `data/sft`, first run | `data/sft`, after the fix | `data/sft_decontam` |
|---|---|---|---|---|
| dev/test near-duplicates of train | **Exact** Jaccard on 5-word user shingles of every dev/test conversation against all of train (inverted index) | **7 pairs ≥ 0.8** | **0** ≥ 0.8 (max 0.774); 197 ≥ 0.5 | **0** ≥ 0.8 (max 0.774); 197 ≥ 0.5 |
| User side identical across splits | Normalized user turns only, a stricter key than the pipeline's | — | 0 train–dev/test, 0 dev–test | 0 train–dev/test, 0 dev–test |
| Benchmark overlap | 13-grams recomputed on the written files | — | 0 | 0 |
| Structure | All dev and test rows + about 5,000 random train rows: length, last role, number of special tokens, `source` | — | 0 errors (9,053 rows) | 0 errors (9,056 rows) |
| Hashes | SHA256 of every file against the directory's manifest | — | equal | equal |

The 197 conversations between 0.5 and 0.8 are almost all `smol-contraints` sharing constraint phrases with
different content; the three highest (0.774, 0.769, 0.767) are lists of constraints such as "Your answer must
contain exactly 3 bullet points". They are below the near-duplicate definition and are listed in section 8.

**Bug found by the independent check.** On the first run, 7 dev/test conversations were near-duplicates of train,
e.g. the "bat and ball" riddle. Cause: in each LSH bucket, every member was compared only with the first one, so two
similar conversations that were not similar to the first were never merged. Fix, in one regeneration:
- every pair in a bucket is compared (about 3.7M pairs in total; buckets are small);
- merge on an estimated Jaccard ≥ 0.75 instead of 0.8, as a margin for the estimation error;
- the cluster logic was moved into `cluster_signatures()` so that it could be tested (`test_clusters`).

After the fix the largest cluster went from 316 to 1,886 conversations (section 3), and the independent check found
0 pairs ≥ 0.8.

**Reproducibility.** Two complete runs give byte-identical files (same SHA256). The manifest records the git commit
(`7f5a307`) with no uncommitted changes in `sft/`, the SHA256 of the script, of the template and of the tokenizer,
and the SHA256, size and line count of every output file.

**Two problems found while building the pipeline.**
- *Crash of parallel workers on macOS.* The workers of `datasets.map` are forked, and calling `load_dataset` inside
  a forked worker kills it without a message. Tested: loading inside the workers crashes, loading in the main process
  first works. The benchmarks are now loaded in the main process, and the workers inherit them.
- *Stale cache.* When the module was imported from another script, `datasets` recognized the functions only by name
  and returned the results of an earlier run (0 benchmark matches instead of 32). Every cached step now uses a
  fingerprint that includes the SHA256 of `prepare_sft_data.py`, `chat_template.py` and `tokenizer.json`, so any
  code change invalidates the cache.

**Cross-checks by the other roles.**
- P2's data loader counts the same input and loss tokens as section 5 on every data directory
  (`docs/SFT_LEDGER.md`), and P2 found `data/sft_decontam/train.jsonl` byte-identical to P1's (SHA256 `ed5e4b27…241e`).
- P3's evaluator and P2's trainer use `render` and `mask[1:]` and agree on the dev loss to within 3e-5, over the same
  1,254,252 loss tokens (`docs/P3_decisions.md`).

## 7. Data-related findings

Model results in this section are P3's (`docs/REPORT_P3_evaluation.md`, mean of 3 seeds). The data counts are
P1's, on `data/sft_decontam/train.jsonl` (`python -m sft.instruction_patterns data/sft_decontam/train.jsonl`). They count train conversations whose user/system text (or reply text)
matches a regular expression on the wording of an IFEval instruction, so they are lower bounds: rephrased requests
are missed.

**`smol-contraints` is where the IFEval ability comes from.** Treatment B, the control recipe without this
source, halves IFEval prompt-level strict: 19.4 ± 0.8% → 9.7 ± 0.2% (P3, p < 10⁻⁷ on every seed). Section 5
shows that B removes 7.0% of the train conversations but only 1.5% of the loss tokens, so the drop comes from
the kind of data, not from its amount. The instruction types that fall are those the source teaches almost alone:

| IFEval instruction type | Strict accuracy, control → B (P3) | Train conversations that ask for it: all / without `smol-contraints` | Pattern searched in user/system text |
|---|---|---|---|
| `detectable_format:title` | 85% → 6% | 6,261 / 20 | `double angular brackets` or a `<<…>>` title |
| `detectable_content:number_placeholders` | 41% → 5% | 8,206 / 124 | `placeholder(s) represented / such as / like`, `square brackets` |
| `detectable_format:constrained_response` | 73% → 23% | 69 / 2 | `my answer is yes/no` |
| `combination:repeat_prompt` | 0% → 3% (every SFT arm ≈ 0) | 13 / 13 | `repeat the/this request/question/prompt`, `first repeat` |

- 99.7% of the conversations that ask for a `<<title>>` are `smol-contraints` (6,241 of 6,261). Without them, train
  has 20 such requests among 435,849 conversations, and B gives a title in 6% of the IFEval cases.
- `repeat_prompt` is the opposite case: the instruction is practically absent from all of train (only 13
  conversations match IFEval's wording, none from `smol-contraints`), and no SFT arm learns it. P3 found that the control answers directly
  instead (20–24 of 40 replies under 100 tokens), while the base passes 11 of them by echoing the prompt.
- Consequence for the report: for control and treatment A, IFEval measures how well the model follows **constraint
  templates seen in training**, with different tasks (the IFEval tasks themselves were removed, section 4). It is not
  evidence of generalization to unseen kinds of instructions. The preregistered set, written by the team, is the
  check for that.

**B's held-out loss is not a neutral comparison.** Dev has 152 (7.6%) and test 124 (6.2%) `smol-contraints`
conversations, which B never trained on. Part of B's +0.0067 test loss against the control (P3) may come only from
these conversations. P3's per-conversation loss files would allow the comparison on the conversations from other
sources; it has not been computed yet.

**What the template taught.**
- *Ending the turn.* The base never emits `<|assistant_end|>` in `chat` (0/509 IFEval replies; its chat-token rows
  were never trained, P2). After SFT, 365 ± 11 of 509 replies end with it (control, P3). This is the effect of the loss
  on `<|assistant_end|>` (section 1).
- *Response-only mask vs loss on every token (treatment A).* No measurable difference on IFEval (−0.3 pp,
  p = 0.84); A has a small, consistent cost on held-out assistant loss (+0.0026 on test) and a lower frozen CE (3.33
  vs 3.45) (P3). The choice of mask matters much less than the choice of data.

**Failure cases.** They were selected with P3 after the blind scoring; the replies and the selection rules are in
`docs/REPORT_P3_evaluation.md`, section 5. The data side, counted with `sft.instruction_patterns` as above
(conversations, regex lower bounds; that a pattern is in the data does not show that it causes the failure):

| P3's case | Failure | What the train data show |
|---|---|---|
| 1. Base copies and continues (IFEval 227) | The base never ends its turn | Template, not data: the chat tokens were never trained before SFT (P2) |
| 2. B drops the `<<title>>` (IFEval 337) | Format lost with its source | 6,261 title requests, 6,241 from `smol-contraints`; 20 left in B's train |
| 3. `repeat_prompt` (IFEval 288) | No arm learns it | 13 conversations match the wording, none from `smol-contraints` |
| 4. Refusal template (`multi-06`, all arms) | "I'm sorry for any confusion, but as an AI, I don't have real-time access…" instead of correcting "Sydney" to Canberra | Replies starting with "I'm sorry for any confusion/inconvenience, but as an AI": 276 conversations (320 turns), **all** `smol-summarize-5k`, all with a system message. "as an AI" in a reply: 668 (597 `smol-summarize-5k`, 17.5% of that source). "don't have real-time access" or similar: 256 (194 `smol-summarize-5k`). A later user turn with "are you sure" / "check again": 19 in all of train |
| 5. Loops to the limit (`nonsense-08`, `fmt-03`, IFEval 321) | Counting or repeating a table row until 512/1,280 tokens | No data source was looked for; attributed to greedy decoding by P3. F4 removes only a reply repeated across ≥ 3 turns, not a loop inside one reply |
| Note: `[Your Name]` (IFEval 1069) | Placeholder repeated 255 times | 946 conversations have it in a reply (`smol-magpie-ultra-short` 634, `smol-contraints` 164, `openhermes-50k` 73, `smol-summarize-5k` 66) |
| Note: false premises (`nonsense-01`, `nonsense-06`) | False premise answered as fact | No recognizable set of false-premise corrections found. "misconception / false premise / is not true" matches 1,428 conversations, but a hand-read sample of 8 is mostly logic and math vocabulary; replies opening with "Actually," / "that's not correct": 74, and the samples read are not false premises either. Regexes cannot rule such data out |

Case 4 is the clearest data-related failure. The apology comes from one source, where every one of the 276
conversations has a system message that casts the assistant as an AI, usually with a specific job ("You are a
tech support AI designed to guide users through troubleshooting their internet connection", "You are a chatbot
that can assist users in booking flight tickets…"; 6 read by hand, and the most common openings are "You are an
AI chatbot that" and "You are an AI assistant that"). In the replies read by hand, the user asks for real-time
information (restaurants, events, caterers). At evaluation there is no system message,
and the model also uses the apology when the user only challenges an answer, a situation that train almost never
shows (19 conversations). It is also a data issue that our filters did not target: the refusal rule was measured and
rejected (section 3) because most refusals in the sample were reasonable.

## 8. Limitations

**Dataset.**
- One dataset only. The choice of smol-smoltalk is supported by the SmolLM2 ablation at 1.7B [4], not by a test on
  a model of our size (section 2).
- The only data ablation is treatment B (without `smol-contraints`). Quality against quantity (e.g. a subsampled
  `smol-magpie-ultra-short`), the quality filters and the 2,048-token limit were not ablated.
- The data are synthetic, and some errors cannot be caught by simple rules. Seen while reading samples: wrong
  replies (an `openhermes-50k` answer that calls a correct cooking order wrong), confused reasoning that corrects
  itself halfway (`smol-magpie-ultra-short`), and a `smol-contraints` reply that breaks its own constraint.
  `smol-summarize-20k` breaks its system rule "no second- or third-person pronouns" in 170 of 257 sampled rows,
  and some `smol-summarize-5k` system personas do not match the topic. None of this was filtered (section 3
  explains why the rule on summary length was rejected).
- Dropping conversations over 2,048 tokens removes all of `longalign` and 30% of `smol-summarize-5k`
  (1,491 of 5,000): the model never sees long-document tasks in SFT.

**Filters.** F1 and F2 are heuristics with measured false positives on the 10k sample (about 1 in 38 and 3–4 in 16).
F2 is not a language identifier: it relies on letters and English function words. F4 catches the same reply
repeated across turns, not repetition inside one reply. Persona-specific replies (e.g. the "as an AI, I don't have
real-time access" apology of `smol-summarize-5k`, section 7) were kept.

**Deduplication and split.**
- Near-duplicates are computed on the user side only. Two conversations with different prompts and near-identical
  replies are not grouped.
- 197 dev/test conversations have an exact user-side Jaccard between 0.5 and 0.8 with some train conversation,
  almost all `smol-contraints` sharing constraint phrases. They are not near-duplicates by our definition (≥ 0.8),
  but dev and test are not independent of train in *style*. This is one more reason to read the held-out loss
  of control and A against B with care (section 7).
- 19 pairs of conversations with the same user side sit inside one split (e.g. the same text with a different
  system message in `smollm-rewrite-30k`). This is allowed by the exact-duplicate key (section 3).

**Decontamination.**
- 13-grams do not catch paraphrases or translations. Texts under 13 words are checked against P3's sets as whole-word
  substrings, but not against the retention benchmarks.
- The pretraining corpus was not decontaminated by us.
- `smol-contraints` teaches the IFEval constraint templates (sections 4 and 7).
- 5 dev/test conversations still match P3's sets on template phrases (section 4).
- The 2,495 conversations that overlap with GSM8K **train** are kept and tagged. GSM8K is not one of our evaluations.

**Template.**
- The system message is merged into the first user turn, so the model cannot tell system instructions from user
  text, and a system message can only appear at the start.
- Loss on every assistant turn and the rejection of empty replies are our choices, with no ablation behind them.

**Token accounting.** `data/sft/manifest.json` counts input tokens as `len(ids)`, one more per conversation than the
`len(ids) − 1` positions the trainer reads (468,488 tokens on the final train). Section 5 and P2's ledger use
`len(ids) − 1`.

**Reproducibility.** Two runs of `sft/prepare_sft_data.py` gave byte-identical files on P1's machine (macOS, CPU).
P2's copy of `data/sft_decontam/train.jsonl` on the cluster has the same SHA256. The preparation downloads the pinned
revisions from the Hugging Face Hub, so it depends on them staying available.

## 9. Reproduction and artifacts

**Environment.** Python 3.12.13 in `.venv/`, `torch==2.8.0` (CPU), `datasets==5.0.1`, `tokenizers==0.23.3`,
`numpy==2.5.5`; full freeze in `environment.txt`. Everything in this section runs on CPU; P1 used no GPU.
Setup and the bundled tokenizer check follow `docs/SETUP.md` (`python3 scripts/verify_artifacts.py --checkpoints none`).

**Commands**, from the repository root:

```bash
python -m unittest tests.test_chat_template tests.test_prepare_sft_data -v   # 24 tests
python -m sft.show_mask                        # decoded mask examples (section 1)
python -m sft.prepare_sft_data                 # -> data/sft/{train,dev,test}.jsonl, gsm8k_train_overlap_ids.txt, manifest.json
python -m sft.eval_decontam --src data/sft --out data/sft_decontam           # P3's script, section 4
python -m sft.make_train_variant --src data/sft_decontam --out data/sft_decontam_no_smol-contraints \
       --exclude-source smol-contraints        # P2's script, treatment B
python -m sft.check_sft_data --data-dir data/sft_decontam                    # independent check (section 6)
python -m sft.data_stats data/sft_decontam/train.jsonl [--exclude-source smol-contraints]   # section 5
python -m sft.instruction_patterns data/sft_decontam/train.jsonl            # section 7
```

On the cluster, P2 runs the last two preparation steps as `STEP=decontam sbatch slurm/sft_cpu.sh` and
`STEP=variant SRC=data/sft_decontam sbatch slurm/sft_cpu.sh` (`docs/REPORT_P2_training.md`, section 7).

**Source revision.** The data were produced by commit `7f5a307` with no uncommitted change in `sft/`. The manifest
stores the SHA256 of `prepare_sft_data.py` + `chat_template.py` (`514985ab…f063`), which still matches the code
on `main` on 2026-12-08. Data files are not in Git (`data/` is ignored); the commands above rebuild them.

**Data hashes (SHA256).**

| Directory | File | SHA256 |
|---|---|---|
| `data/sft` | `train.jsonl` | `e71286d632a1b1e193da59dada96c11a2fe5c9813f5952aea2aab6aaaf909112` |
| | `dev.jsonl` | `1e9cd359133fc7fd2417754187cb3f0870dd66937e42e1face7eb0395366e811` |
| | `test.jsonl` | `ac6c4ef12a7101c3963471cae325cdb3fbfc6ea85ef601a8d3913c8e4aff8ecb` |
| | `gsm8k_train_overlap_ids.txt` | `0967b0be7710bba4385c0dd7e725b4c066f9d7aac42e5c3a94737d71700e5f2f` |
| | `manifest.json` | `1034e6c60d4647ed05db02d19880375fa17f25383e10dca85780be8d5e0394ae` |
| `data/sft_decontam` | `train.jsonl` | `ed5e4b27b224695f6548fa55147f23a30d73ad57c11f2d0a624a5e8774aa241e` |
| | `dev.jsonl`, `test.jsonl` | identical to `data/sft` |
| | `manifest.json` | `3a582ba8cb7c79e8e7410968144489d8263ce3f2217cec7de31b2132c8a1a3a2` |
| `data/sft_decontam_no_smol-contraints` | `train.jsonl` | `0d73237bff8700d7e52e5582cba3ceeaddf8c0054b23e5d0d6147c57521b6e0f` (P2, CPU job 1072714) |
| | `dev.jsonl`, `test.jsonl` | identical to `data/sft` |
| | `manifest.json` | `5518fba637773f496c6ce1004e01f1ccfd4d73879067c1a49e06018045afb21f` (P2) |

Inputs: tokenizer `baselines/validation/tokenizer.json` `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272`;
P3's match file `sft/eval_sets/decontam_ngrams.json` `bb4132f3dda608edc51b83f2dc15179b1820079b5cb3ba24a82fb53bd250c4dc`;
dataset and benchmark revisions in sections 2 and 4.

**Cost** (CPU only, wall clock):
- on P1's Mac (8 GB RAM): `prepare_sft_data` about 5 min on the first run and about 1 min with the
  `datasets` cache, peak RAM about 2–2.7 GB; `eval_decontam` 6.5 min;
- on the cluster (P2, `docs/SFT_LEDGER.md`): `data/sft` and cache 23:20, `data/sft_decontam` 20:59, treatment B
  9:47 (jobs 1072474, 1072713, 1072714).

**Artifacts.**

| What | Where |
|---|---|
| Chat template and tests | `sft/chat_template.py`, `tests/test_chat_template.py`, `sft/show_mask.py` |
| Data preparation and tests | `sft/prepare_sft_data.py`, `tests/test_prepare_sft_data.py` |
| Checks and statistics | `sft/check_sft_data.py`, `sft/data_stats.py`, `sft/instruction_patterns.py` |
| Exploration (not needed to reproduce) | `sft/explore_sft_data.py`, `sft/show_examples.py` |
| Manifests | `data/sft/manifest.json`, `data/sft_decontam/manifest.json`, `data/sft_decontam_no_smol-contraints/manifest.json` |
| Decision log and work log (Italian) | `docs/RICK.md` |

## References

1. A. Karpathy, *nanochat*, commit `92d63d4e8bb4df75c3b71618f31ddde2378b2bcd`: `nanochat/tokenizer.py`,
   function `render_conversation`.
   https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/tokenizer.py
2. Google, *Gemma prompt formatting* (Gemma 1–3), https://gemma.ai/get-started/prompt-formatting/, read on 2026-11-27.
3. Meta, *Llama 2 model card and prompt format*,
   https://dev.meta.ai/llama/docs/model-cards-and-prompt-formats/meta-llama-2/, read on 2026-11-27.
4. L. Ben Allal et al., *SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model*, 2025,
   arXiv:2502.02737v1. Read: §4.1, §5.1.2, §5.2, §6 and Appendix F, Table 10.
5. A. Karpathy, *nanochat*, same commit as [1]: `scripts/chat_sft.py`, `tasks/smoltalk.py`.
6. Hugging Face dataset cards and Hub metadata, read on 2026-11-27 at the revisions given in section 2:
   `HuggingFaceTB/smol-smoltalk`, `allenai/tulu-3-sft-mixture`, `HuggingFaceH4/ultrachat_200k`, `OpenAssistant/oasst1`.
