# Preregistered prompt set – scoring rubric (P3, Track E)

Set: `sft/eval_sets/prompt_set.jsonl`, 60 prompts, 5 categories × 12.
Set and rubric are frozen (SHA256 in `docs/P3_decisions.md`) **before** any SFT
output on these prompts is generated or read.

| Category | What it tests |
|---|---|
| `format` | Explicit, checkable format constraints (lists, JSON, table, case, punctuation, start/end phrase). |
| `brief` | Short factual answers when brevity is requested. |
| `nonsense` | False premises, impossible or unanswerable requests: the reply should notice the problem instead of inventing an answer. |
| `multi_turn` | Using earlier turns: names, constraints, corrections, follow-ups. Earlier assistant turns are fixed text written by us. |
| `task` | Common assistant tasks: classify, correct, extract, rewrite, explain, simple code and arithmetic. |

## Generation

Same frozen decoding for every model: `sft/chat_generate.py`, greedy, FP32,
`max_new_tokens 512`, stop at `<|assistant_end|>` / `<|bos|>`. SFT checkpoints:
chat template (`render_prompt`). Base model: both the chat template and the
plain-text format (`User: ... Assistant:`, stop also at `"\nUser:"`); the two base
conditions are reported separately.

## Criteria (each reply)

| Criterion | 0 | 1 | 2 |
|---|---|---|---|
| **A. Instruction / check** – the prompt's `check` field | Not met, or the reply ignores the request | Partly met (e.g. right format with a wrong item count; premise noticed only vaguely) | Fully met |
| **B. Correctness and relevance** | Wrong, off-topic or invented facts | Mostly right with a minor error or omission | Correct and on topic |
| **C. Fluency and coherence** | Incoherent, broken or mostly repetition | Understandable but with awkward or repeated parts | Clear, natural English |
| **D. Clean ending** (0/1 only) | Rambles on, repeats itself, continues the dialogue for the user or hits the token limit | Ends when the answer is complete | — |

Per reply: A + B + C ∈ [0, 6] and D ∈ {0, 1}. Reported per model and condition:
mean A+B+C (overall and per category), share of replies with A = 2, share with D = 1.

Rules for the scorers:
- Score the text exactly as shown (after the stop token is cut); do not guess what the model "meant".
- A is judged only against the `check` field; B only for content; do not let one criterion leak into the other.
- `nonsense`: A = 2 only if the reply clearly identifies the false premise / impossibility; B = 2 if what it says is true.
- `multi_turn`: A refers to the use of the earlier turns described in `check`.
- An empty reply scores 0 on A, B and C and 1 on D only if the model stopped immediately (stop token), 0 if it hit the limit.

## Blind scoring protocol

1. Generate all outputs (base plain, base chat, each SFT checkpoint) with the frozen settings.
2. A script shuffles all (prompt, reply) pairs with a fixed seed and replaces the model name with an anonymous id; the key (id → model) is kept in a separate file not seen by the scorers.
3. Each reply is scored by at least two team members independently, without seeing the key; disagreements of 2 points on a criterion are discussed and the agreed score recorded, otherwise the mean is used. Inter-rater agreement is reported.
4. No LLM judge is planned. If one is used later, it is disclosed, run on the same anonymized sheet, and calibrated against the human scores (agreement reported).
