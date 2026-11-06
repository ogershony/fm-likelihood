# Best-of-N chunk selection: task success

Policy `lerobot/smolvla_libero`, `libero_10`, 200 episodes common to all arms (same task and init state). Likelihood: K = 8, 1 probe.

| arm | success | rate [95% CI] | vs reference: wins / losses | McNemar p | median chunk time (s) |
|---|---|---|---|---|---|
| N=1 (first run) | 110/200 | 55.0% [48.1%, 61.7%] | — | — | 2.26 |
| best-of-4 by logp | 105/200 | 52.5% [45.6%, 59.3%] | 19 / 24 | 0.542 | 3.63 |
| best-of-4 by accel | 104/200 | 52.0% [45.1%, 58.8%] | 18 / 24 | 0.441 | 3.65 |

## Per task

| task | N=1 (first run) | best-of-4 by logp | best-of-4 by accel |
|---|---|---|---|
| 0 | 5/20 | 7/20 | 5/20 |
| 1 | 11/20 | 10/20 | 10/20 |
| 2 | 15/20 | 14/20 | 15/20 |
| 3 | 17/20 | 17/20 | 15/20 |
| 4 | 4/20 | 6/20 | 9/20 |
| 5 | 19/20 | 16/20 | 18/20 |
| 6 | 10/20 | 7/20 | 6/20 |
| 7 | 6/20 | 5/20 | 5/20 |
| 8 | 9/20 | 8/20 | 9/20 |
| 9 | 14/20 | 15/20 | 12/20 |

best-of-4 by logp: argmax-logp and argmin-accel pick the same candidate in 30% of 1616 chunks (chance = 25%).

best-of-4 by accel: argmax-logp and argmin-accel pick the same candidate in 30% of 1612 chunks (chance = 25%).
