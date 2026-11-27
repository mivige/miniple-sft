# SFT experiment ledger and GPU calendar (Track E, P2)

Every job goes here, failed ones included. Numbers only from logs/`metrics.jsonl`/`sacct`;
nothing is filled in before the job has run. GPU-hours = `sacct -j <id> --format=Elapsed`
× GPUs, summed over all segments of a run (replayed work included).

The inherited pretraining budget of the base model (50B tokens, `baselines/50b/`) is
**not** part of these totals.

## Base model

| Item | Value |
|---|---|
| Checkpoint | `baselines/50b/final_l3_mix.pt` |
| SHA256 | `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898` |
| Inherited pretraining | 49,999,872,000 tokens (reported separately) |

## Runs

| Date | Run / job id(s) | Purpose | Data (manifest SHA256) | Commit | Command / SFT_ARGS | Seed | Input tokens (non-pad) | Loss tokens | GPU-h | Result (dev assistant loss) | Decision |
|---|---|---|---|---|---|---|---|---|---|---|---|
| | | | | | | | | | | | |

## GPU calendar

| Slot (date, time) | Who | Job | GPUs | Notes |
|---|---|---|---|---|
| | | | | |

## Totals

| | Value |
|---|---|
| SFT GPU-hours (all jobs) | |
| of which pilots / failed | |
| SFT input tokens (non-padding), all runs | |
| SFT loss tokens, all runs | |
