# benchmarks

Evaluation code that uses `fm_likelihood` but is not part of the library.

## libero/ — failure detection: likelihood vs denoising acceleration

Roll out `lerobot/smolvla_libero` in LIBERO `libero_10` and score every executed chunk online with
(a) `action_log_likelihood` (K=8 Heun steps, 1 probe) and (b) `denoising_acceleration`. The executed
chunk is the one the baseline's sampler produced, with the same noise, so both signals describe the
same actions. Success labels come from the simulator.

### Install
```bash
module load cmake        # egl_probe builds from source
pip install -e ".[sim,dev]"
```
`rollout.py` writes a LIBERO config to `benchmarks/libero/.libero/` (this skips the interactive prompt)
and renders headless with `MUJOCO_GL=egl`.

### Run
```bash
EXTRA=--check sbatch --array=0 benchmarks/libero/rollout.sbatch   # executed chunk == predict_action_chunk; frame dump
sbatch --array=0-9 benchmarks/libero/rollout.sbatch               # 10 tasks x init states 0-19
python benchmarks/libero/balance.py                               # gate: >= 20% successes and >= 20% failures
INITS=20-29 sbatch --array=3,7 benchmarks/libero/rollout.sbatch   # top-up (balance.py prints this)
python benchmarks/libero/analyze.py                               # writes results/SUMMARY.md, roc.png, traces.png
```
Episode logs are appended per task (`results/episodes/task{T}.jsonl`). Init states that are already
logged are skipped, so reruns and top-ups are safe. `results/obs/` keeps the raw frames, state and
executed chunks at every chunk boundary, so chunks can be re-scored offline with more steps or probes.

### Metric
Primary: AUROC of the episode score = mean over the first W chunks (W = shortest successful
episode). Failed episodes run to the 520-step limit and have more chunks, so pooling over all chunks
partly measures episode length; those rows are reported but flagged as confounded.

## so101_bon/ — real-robot Best-of-N scaling on SO-101 (frozen SmolVLA)

141 real-robot pick-and-place episodes across 5 tabletop positions (`P0–P4`, identical `τ = 1.0`, zero retraining, 100% visually audited). See [`so101_bon/SUMMARY.md`](so101_bon/SUMMARY.md) for tables, figures, and the 3-page PDF, run `python3 benchmarks/so101_bon/verify_stats.py` to reproduce every exact p-value, or download all rollout videos from [`OG7407/so101_bon_real_robot_eval`](https://huggingface.co/datasets/OG7407/so101_bon_real_robot_eval).
