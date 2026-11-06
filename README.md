# fm_likelihood

Exact action log-likelihood for flow-matching robot policies, with a SmolVLA adapter,
a validation suite, and a denoising-acceleration baseline signal.

## Install

```bash
pip install -e ".[smolvla,dev]"
pytest
python scripts/validate_smolvla.py --out results
```

`import fm_likelihood` works without lerobot; only `fm_likelihood.adapters.smolvla` needs it.

## Layout

```
src/fm_likelihood/
  core.py            # integrator, prior
  divergence.py      # hutchinson(), exact_trace(), make_probes()
  baselines.py       # denoising acceleration
  checks.py          # validation checks
  adapters/smolvla.py
scripts/validate_smolvla.py
tests/test_core.py
```

## Caveats

- The full padded-chunk density is infinite (padding dims are constant in the data). The SmolVLA
  adapter scores the real action dims only, integrated from t_min = 0.02, in normalized action
  space. Real dims are mildly coupled to padding (9–15% velocity change), so this is a consistent
  score, not the exact marginal. Only differences within one checkpoint and one normalizer are
  meaningful, and they are most reliable within one observation.
- The velocity field is least reliable near t ≈ 0 and t ≈ 1 (SmolVLA trains on a skewed
  Beta time distribution).
- RTC must be off during scoring.
- float32 only in v0.
- Hutchinson noise at 4 probes (per-step divergence std, real dims): 34 at t=0.1, 6 at t=0.5, 1.7 at t=0.9. Discretization error |logp(64)−logp(128)| = 2.5.
- Cost: ~9 s per likelihood call (K=32, 4 probes) on an RTX 2080 Ti, nearly independent of batch size.
- See results/SUMMARY.md.
