# Best-of-N chunk selection: task success

Policy `lerobot/smolvla_libero`, `libero_10`, 200 episodes common to all arms (same task and init state). Likelihood: K = 8, 1 probe.

| arm | success | rate [95% CI] | vs reference: wins / losses | McNemar p | median chunk time (s) |
|---|---|---|---|---|---|
| execute 50, replan (first run) | 110/200 | 55.0% [48.1%, 61.7%] | — | — | 2.26 |
| execute 25, replan (consistency run) | 135/200 | 67.5% [60.7%, 73.6%] | 38 / 13 | 0.001 | 1.76 |

## Per task

| task | execute 50, replan (first run) | execute 25, replan (consistency run) |
|---|---|---|
| 0 | 5/20 | 8/20 |
| 1 | 11/20 | 17/20 |
| 2 | 15/20 | 19/20 |
| 3 | 17/20 | 19/20 |
| 4 | 4/20 | 6/20 |
| 5 | 19/20 | 20/20 |
| 6 | 10/20 | 9/20 |
| 7 | 6/20 | 11/20 |
| 8 | 9/20 | 12/20 |
| 9 | 14/20 | 14/20 |
