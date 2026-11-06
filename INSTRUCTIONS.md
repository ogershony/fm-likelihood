# INSTRUCTIONS.md

## Scope

Build and validate `fm_likelihood`, a small Python library that computes the exact action log-likelihood of flow-matching robot policies, with a SmolVLA adapter, a validation suite, and a denoising-acceleration baseline signal. This corresponds to project action items 3 (likelihood routine) and 4 (baseline signal). No robot hardware is involved; everything runs against `lerobot/smolvla_base` and the public `lerobot/svla_so101_pickplace` dataset.

Do not edit the installed `lerobot` package. All code lives in this repo and imports from `lerobot`.

## Background (read before coding)

### The math

SmolVLA learns a velocity field $v_\theta(x, t \mid o)$ and samples actions by solving $\dot{x}_t = v_\theta(x_t, t \mid o)$. The log-density of a point along an ODE trajectory obeys the instantaneous change of variables:

$$
\frac{d}{dt} \log p_t(x_t) = -\nabla_x \cdot v_\theta(x_t, t \mid o)
$$

### Time convention (t=0 data, t=1 noise)

In LeRobot's `modeling_smolvla.py`:

- Training: `x_t = t * noise + (1 - t) * actions`, target `u_t = noise - actions`. So **t = 1 is noise, t = 0 is data.**
- Sampling: starts at `x_1 = noise`, steps with `dt = -1 / num_steps` from t = 1 down to t = 0.

The velocity field is defined in the direction of increasing t. Therefore, to compute the likelihood of a given action `a`:

1. Set `x_0 = a`.
2. Integrate `dx/dt = v(x, t)` **forward** from t = 0 to t = 1 (positive dt). This is the reverse of the sampler but does not negate `v`.
3. Accumulate `int_div = ∫_0^1 ∇·v(x_t, t) dt` along the way.
4. Result: `log π(a | o) = log N(x_1; 0, I) + int_div`.

The sign on `int_div` is **positive** because we move from data toward noise. Get this sign wrong and samples will score lower than random points.

### Divergence via Hutchinson

Exact divergence costs D Jacobian-vector products per step (D = chunk_size × max_action_dim = 50 × 32 = 1600 for SmolVLA). Use the Hutchinson estimator instead:

$$
\nabla\cdot v = \mathbb{E}_{\epsilon}[\epsilon^\top (\partial v / \partial x)\, \epsilon], \quad \epsilon \sim \text{Rademacher}
$$

One VJP per probe: `vjp = autograd.grad(v_out, x, grad_outputs=eps)`, then `(vjp * eps).sum()`. Fix the probes across the whole trajectory (lower variance). Differentiate with respect to `x` only, never `o` or `t`.

### SmolVLA architecture facts that matter

- `attention_mode = "cross_attn"`: the VLM processes the prefix (images, language, state); the action expert processes the suffix (action tokens) and reads VLM features through cross-attention. Information flows one way, VLM → expert.
- `sample_actions` has two blocks: (Block 2) embed prefix, run VLM once, cache per-layer K/V as `past_key_values`; (Block 3) Euler loop calling `denoise_step(x_t, prefix_pad_masks, past_key_values, timestep)`.
- `past_key_values` depends only on the observation. It is the conditioning. `denoise_step` is the velocity field with `o` baked in.
- The model operates on padded chunks `(B, chunk_size, max_action_dim)`. For SO-101, 6 of 32 action dims are real; the rest are trained to flow to zero. The density we compute is over the full padded chunk.
- Real-time chunking (RTC) modifies the velocity field. It must be **off** during likelihood computation.

## Library structure

Use the src layout with setuptools.

```
fm_likelihood/
├── pyproject.toml
├── README.md
├── src/
│   └── fm_likelihood/
│       ├── __init__.py
│       ├── core.py            # integrator, prior
│       ├── divergence.py      # hutchinson(), exact_trace()
│       ├── baselines.py       # denoising acceleration
│       ├── checks.py          # validation checks, model-agnostic where possible
│       └── adapters/
│           ├── __init__.py
│           └── smolvla.py     # prepare_inputs, build_prefix_cache, make_velocity_fn, action_log_likelihood, select_best_of_n
├── scripts/
│   └── validate_smolvla.py    # runs all checks, writes results to results/
└── tests/
    └── test_core.py           # toy vector fields with analytic answers, no lerobot needed
```

`pyproject.toml`:

```toml
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "fm_likelihood"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = ["torch", "numpy"]

[project.optional-dependencies]
smolvla = ["lerobot[smolvla]"]
dev = ["pytest", "matplotlib"]

[tool.setuptools.packages.find]
where = ["src"]
```

Install with `pip install -e ".[smolvla,dev]"`. Use absolute imports (`from fm_likelihood.core import ...`) everywhere. `adapters/smolvla.py` imports `lerobot` lazily or guarded so `import fm_likelihood` works without it.

## Core API (`core.py`)

```python
def likelihood_integrate(
    v,                      # callable (x: Tensor[B,...], t: 0-dim Tensor) -> Tensor[B,...]
    x_data,                 # Tensor[B, ...], the points to score, already in model space
    num_steps: int = 32,
    n_probes: int = 4,
    seed: int = 0,
) -> dict:
    """
    Returns {
      "logp": Tensor[B],          # log N(x_noise_end) + int_div
      "x_end": Tensor[B, ...],    # the endpoint on the noise side
      "int_div": Tensor[B],       # accumulated divergence integral
      "log_prior": Tensor[B],
    }
    """
```

Behaviour:

- Integrate t from 0 (data) to 1 (noise) with dt = +1/num_steps. There is one fixed convention, no option; a model with t=0 noise / t=1 data is handled by its adapter passing `lambda x, t: -v(x, 1 - t)`.
- Heun only (no solver option): evaluate `v` at `(x, t)` and at `(x + dt*v0, t + dt)`, average both the velocity and the divergence.
- `log_prior = log_standard_normal(x_end) = -0.5 * ||x_end||^2 - 0.5 * D * log(2π)`, D = number of elements per sample.
- Everything in float32. Do not use autocast inside the integrator.

`divergence.py`:

```python
def hutchinson(v, x, t, probes) -> tuple[Tensor, Tensor]:
    """Returns (v_out detached, div_estimate[B]). probes: Tensor[n_probes, *x.shape], Rademacher."""

def exact_trace(v, x, t) -> Tensor:
    """Loop over D basis vectors, one VJP each. Batch size 1 only. For validation."""

def make_probes(shape, n_probes, seed, device) -> Tensor:
    """Rademacher probes, fixed per call."""
```

## SmolVLA adapter (`adapters/smolvla.py`)

Verify the exact method names against the installed `lerobot` version before writing; the names below are from recent versions and may differ slightly. Read `SmolVLAPolicy.predict_action_chunk` (or whatever calls `self.model.sample_actions`) and `VLAFlowMatching.sample_actions` first.

```python
def prepare_inputs(policy, batch):
    """Mirror what predict_action_chunk does before calling model.sample_actions.
    Returns (images, img_masks, lang_tokens, lang_masks, state)."""

def build_prefix_cache(model, images, img_masks, lang_tokens, lang_masks, state):
    """Block 2 of sample_actions, verbatim, under torch.no_grad():
       embed_prefix -> make_att_2d_masks -> position_ids -> vlm_with_expert.forward(inputs_embeds=[prefix_embs, None], use_cache=True)
    Returns (prefix_pad_masks, past_key_values)."""

def make_velocity_fn(model, prefix_pad_masks, past_key_values, bsize):
    """Returns v(x, t) = model.denoise_step(x_t=x, prefix_pad_masks=..., past_key_values=..., timestep=t.expand(bsize)).
    Check denoise_step's expected timestep shape (should be (B,)).
    Check whether denoise_step or vlm_with_expert.forward is wrapped in @torch.no_grad or autocast; if so, wrap the call in torch.enable_grad() and float32."""

def pad_actions(actions, chunk_size, max_action_dim):
    """Zero-pad (B, T, A) real actions into (B, chunk_size, max_action_dim)."""

def action_log_likelihood(policy, batch, actions_norm, num_steps=32, n_probes=4, seed=0) -> dict:
    """actions_norm: (B, chunk_size, action_dim) in the policy's normalized action space.
    Pads, builds cache, builds v, calls likelihood_integrate. Returns the integrator dict."""

def sample_chunks(policy, batch, noise=None, num_steps=None) -> Tensor:
    """Thin wrapper over model.sample_actions with RTC off. Allows overriding num_steps and passing fixed noise."""

def select_best_of_n(policy, batch, N, num_steps_sample=10, num_steps_lik=32, n_probes=4, seed=0) -> dict:
    """Expand the single observation along batch to N, sample N chunks with N different noises,
    score all N, return {"chunk": chunks[best], "logp_best": logp[best], "logp_all": logp, "chunks_all": chunks}."""
```

Observation expansion: use `.expand(N, ...)` on image, state, and token tensors; do not copy. It is acceptable for v0 that the prefix cache is computed N times. Note it as a TODO.

The policy must be in float32 for all of this: `policy.to(torch.float32)`. bf16 support is out of scope for v0.

## Baseline signal (`baselines.py`)

Denoising acceleration: run the stock sampler (`num_steps=10`, RTC off) and record the velocity at every step.

```python
def denoising_acceleration(policy, batch, noise=None, num_steps=10) -> dict:
    """Runs the Euler loop manually (reuse build_prefix_cache + make_velocity_fn), recording v_k at each step.
    Returns {
      "chunk": final x,
      "velocities": Tensor[num_steps, B, ...],
      "accel_norm": Tensor[num_steps-1, B],   # ||v_{k+1} - v_k|| per step, flattened over (T, D)
      "accel_scalar": Tensor[B],              # a single number per chunk; use the mean over steps, and also store max
    }"""
```

This is the comparison signal for the failure-detection experiment. Keep it cheap and keep its sampler identical to the policy's.

## Validation script (`scripts/validate_smolvla.py`)

Run in order. Each step writes a small JSON and, where useful, a PNG to `results/`. Stop and report if any step fails its criterion; later steps are meaningless if earlier ones fail.

### Step 0: stock pipeline

Load `lerobot/smolvla_base` and its pre/post-processors via `make_pre_post_processors`. Load `lerobot/svla_so101_pickplace` with `delta_timestamps` set from the policy's `action_delta_indices` so `batch["action"]` is a full chunk of `chunk_size` steps (or use `make_dataset`). Preprocess one batch, call `select_action`, confirm an action comes out with the expected shape. Record shapes of every tensor in the preprocessed batch.

### Step 1: cache path equals joint path

Take a dataset chunk `a` (normalized, padded), draw `eps`, set `t = 0.5`, `x_t = t*eps + (1-t)*a`.

- Path A: `v` via `make_velocity_fn` (uses `past_key_values`).
- Path B: joint pass, as in `VLAFlowMatching.forward`: `embed_prefix` + `embed_suffix(x_t, t)`, concatenate masks, `make_att_2d_masks`, `vlm_with_expert.forward(inputs_embeds=[prefix_embs, suffix_embs], past_key_values=None, use_cache=False)`, slice last `chunk_size`, `action_out_proj`.

Criterion: `max |vA - vB| < 1e-4` in float32. Also check at `t = 0.1` and `t = 0.9`.

### Step 2: round trip

Draw `noise`. Call `sample_chunks(policy, batch, noise=noise, num_steps=K)` for K in {32, 64}. Feed the resulting chunk into `likelihood_integrate(..., num_steps=K)`. Compare `x_end` to `noise` (ignore `logp`).

Criterion: relative L2 error `||x_end - noise|| / ||noise||` below 5e-2 at K=32, and it decreases when K doubles. If the error is O(1), the time direction or dt sign is wrong.

### Step 3: Hutchinson vs exact

Batch size 1. At three `(x_t, t)` pairs (t in {0.1, 0.5, 0.9}), compute `exact_trace`. Compute Hutchinson with n_probes in {1, 4, 8, 32}, 10 seeds each. Save a plot: estimates vs exact, per probe count.

Criterion: mean over seeds within 1 std of exact for every probe count (no bias). Report the std at 4 and 8 probes; this is the per-step estimator noise and goes in the report.

### Step 4: step convergence

One dataset chunk. `logp` at num_steps in {16, 32, 64, 128}, 8 probes, same seed. Plot.

Criterion: `|logp(64) - logp(128)|` small relative to the spread seen in Step 5. Record the number as the discretization error estimate.

### Step 5: ordering

For 16 dataset chunks with their observations:

- `logp(a)` for the ground-truth chunk.
- `logp(a + σ ε)` for σ in {0.05, 0.1, 0.3, 1.0} (normalized units), 3 noise draws each.

Criterion: median `logp` monotonically decreasing in σ. Plot.

### Step 6: samples vs data

Same 16 observations. Sample one chunk each with `sample_chunks` (num_steps=10, the stock sampler). Score it. Compare to `logp(a)` of the dataset chunk for the same observation.

Criterion: policy samples score comparably to or higher than dataset chunks on average. If samples score far lower than data, the divergence sign is wrong; go back to core.py. Note: `smolvla_base` is not fine-tuned on this dataset, so some gap is expected; the sign error produces a large, consistent gap in the wrong direction, which is what you are checking for.

### Step 7: cost

Time `action_log_likelihood` at B=8, num_steps=32, n_probes=4, on the available GPU. Time `denoising_acceleration` at B=8. Time `select_best_of_n` for N in {1, 4, 8}. Record ms per call. This decides whether failure detection runs online.

## Unit tests (`tests/test_core.py`)

No lerobot. Use toy vector fields with analytic answers:

- Linear flow `v(x, t) = A x` with known `tr(A)`: `int_div` must equal `tr(A)` to solver tolerance; `x_end` must equal `expm(A) x_0`.
- A 2D Gaussian-to-Gaussian flow with known log-density: check `logp` against the closed form.
- Hutchinson on a fixed Jacobian: unbiased across seeds.

## Caveats to document in README

- The density is over the padded chunk (chunk_size × max_action_dim), in normalized action space. Only differences within one checkpoint and one normalizer are meaningful.
- The velocity field is least reliable near t ≈ 0 and t ≈ 1 because SmolVLA samples training times from a skewed Beta distribution.
- RTC must be off during scoring.
- float32 only in v0.
- Hutchinson noise at 4 probes is whatever Step 3 measured; state it.

## Deliverables

1. The package, installable with `pip install -e ".[smolvla,dev]"`, `pytest` passing.
2. `scripts/validate_smolvla.py` run to completion with `results/` containing the JSONs and plots for Steps 0 through 7.
3. A short `results/SUMMARY.md` stating pass/fail per step, the numbers from Steps 3, 4 and 7, and anything that had to be changed from these instructions (method names, signatures, dtype handling), so the LeWAM adapter can follow the same path.

## Things to verify in the installed lerobot before writing code

- Exact names and signatures of: the policy method that prepares inputs and calls `sample_actions`; `embed_prefix`; `embed_suffix`; `make_att_2d_masks`; `vlm_with_expert.forward` (return structure when suffix is `None`); `denoise_step` (argument names, `timestep` shape); `euler_integrate`; `make_flow_matching_inputs` and `FlowConvention`.
- Whether any of those are decorated with `@torch.no_grad()` or use autocast.
- `policy.config` fields: `chunk_size`, `max_action_dim`, `num_steps`, `use_cache`, `attention_mode`, and the RTC flag.
- How the preprocessor normalizes actions (MEAN_STD vs MIN_MAX) and that `batch["action"]` after preprocessing is what the training loss sees.