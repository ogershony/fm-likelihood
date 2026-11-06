# Best-of-N chunk selection: task success

Policy `lerobot/smolvla_libero`, `libero_10`, 2 episodes common to all arms (same task and init state). Likelihood: K = 8, 1 probe.

| arm | success | rate [95% CI] | vs reference: wins / losses | McNemar p | median chunk time (s) |
|---|---|---|---|---|---|
| ref | 1/2 | 50.0% [9.5%, 90.5%] | — | — | 2.25 |
| bon | 1/2 | 50.0% [9.5%, 90.5%] | 0 / 0 | 1.000 | 2.02 |

## Per task

| task | ref | bon |
|---|---|---|
| 0 | 1/2 | 1/2 |

bon: argmax-logp and argmin-accel pick the same candidate in 24% of 17 chunks (chance = 25%).
