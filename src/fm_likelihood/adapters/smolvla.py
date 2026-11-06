"""SmolVLA adapter.

lerobot is imported lazily via ``_require_lerobot`` so this module can be imported
(and ``fm_likelihood`` used) without it. Do not edit the installed lerobot package.

Written against lerobot 0.6.1. All chunks here are in the model's space: normalized,
padded to (chunk_size, max_action_dim). The policy must be float32
(``policy.to(torch.float32)``). RTC never applies: we call ``denoise_step`` directly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from fm_likelihood.core import likelihood_integrate
from fm_likelihood.divergence import VelocityFn

if TYPE_CHECKING:
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, VLAFlowMatching  # noqa: F401


def _require_lerobot():
    """Import and return the lerobot SmolVLA modeling module, with a helpful error."""
    try:
        from lerobot.policies.smolvla import modeling_smolvla
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "The SmolVLA adapter needs lerobot. Install with: pip install -e '.[smolvla]'"
        ) from e
    return modeling_smolvla


def _check_policy(policy) -> None:
    cfg = policy.config
    if not cfg.use_cache:
        raise ValueError("SmolVLA adapter needs config.use_cache=True (denoise_step reads the prefix cache).")
    if cfg.adapt_to_pi_aloha:
        raise ValueError("adapt_to_pi_aloha is not supported (it changes the action space).")
    bad = {p.dtype for p in policy.parameters() if p.is_floating_point() and p.dtype != torch.float32}
    if bad:
        raise ValueError(f"Policy must be float32, found {bad}. Call policy.to(torch.float32).")


def prepare_inputs(policy, batch: dict):
    """Mirror what predict_action_chunk does before calling model.sample_actions.

    ``batch`` is a preprocessed batch (after the policy's preprocessor).
    Returns (images, img_masks, lang_tokens, lang_masks, state).
    """
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    images, img_masks = policy.prepare_images(batch)
    state = policy.prepare_state(batch)
    return images, img_masks, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK], state


def build_prefix_cache(model, images, img_masks, lang_tokens, lang_masks, state):
    """Block 2 of sample_actions, verbatim, under torch.no_grad().

    embed_prefix -> make_att_2d_masks -> position_ids ->
    vlm_with_expert.forward(inputs_embeds=[prefix_embs, None], use_cache=True)

    Returns (prefix_pad_masks, past_key_values).
    """
    m = _require_lerobot()
    with torch.no_grad():
        prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state
        )
        prefix_att_2d_masks = m.make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        _, past_key_values = model.vlm_with_expert.forward(
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )
    return prefix_pad_masks, past_key_values


def make_velocity_fn(model, prefix_pad_masks, past_key_values, bsize: int) -> VelocityFn:
    """Return v(x, t) = model.denoise_step(x_t=x, prefix_pad_masks=..., past_key_values=...,
    timestep=t.expand(bsize)).

    denoise_step appends suffix K/V to the cache and then crops it, which leaves a
    slice carrying autograd history in the cache; each call would then chain its
    graph onto the previous one. So we snapshot the prefix K/V once and put them back
    after every call. denoise_step has no no_grad/autocast in lerobot 0.6.1.
    """
    prefix_kv = [(layer.keys, layer.values) for layer in past_key_values.layers]

    def v(x: Tensor, t: Tensor) -> Tensor:
        try:
            return model.denoise_step(
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=past_key_values,
                x_t=x,
                timestep=t.expand(bsize),
            )
        finally:
            for layer, (k, val) in zip(past_key_values.layers, prefix_kv):
                layer.keys, layer.values = k, val

    return v


def pad_actions(actions: Tensor, chunk_size: int, max_action_dim: int) -> Tensor:
    """Zero-pad (B, T, A) real actions into (B, chunk_size, max_action_dim).

    Already-padded chunks pass through unchanged.
    """
    _, T, A = actions.shape
    if T > chunk_size or A > max_action_dim:
        raise ValueError(
            f"actions {tuple(actions.shape)} exceed (chunk_size, max_action_dim)=({chunk_size}, {max_action_dim})"
        )
    return F.pad(actions, (0, max_action_dim - A, 0, chunk_size - T))


DEFAULT_T_MIN = 0.02


def real_dim_mask(policy) -> Tensor:
    """{0,1} mask over (chunk_size, max_action_dim): 1 on the real action dims."""
    cfg = policy.config
    device = next(policy.parameters()).device
    m = torch.zeros(cfg.chunk_size, cfg.max_action_dim, device=device)
    m[:, : cfg.action_feature.shape[0]] = 1
    return m


def _velocity_for_batch(policy, batch: dict) -> tuple[VelocityFn, int]:
    """Check the policy, build the prefix cache for ``batch``, return (v, batch size)."""
    _check_policy(policy)
    policy.eval()
    images, img_masks, lang_tokens, lang_masks, state = prepare_inputs(policy, batch)
    prefix_pad_masks, past_key_values = build_prefix_cache(
        policy.model, images, img_masks, lang_tokens, lang_masks, state
    )
    bsize = state.shape[0]
    return make_velocity_fn(policy.model, prefix_pad_masks, past_key_values, bsize), bsize


def action_log_likelihood(
    policy,
    batch: dict,
    actions_norm: Tensor,
    num_steps: int = 32,
    n_probes: int = 4,
    seed: int = 0,
    t_min: float = DEFAULT_T_MIN,
    real_dims_only: bool = True,
) -> dict[str, Tensor]:
    """Score actions_norm (B, chunk_size, action_dim), in normalized action space.

    Already-padded chunks (B, chunk_size, max_action_dim), e.g. from sample_chunks,
    are accepted; their padding dims are discarded and replaced by exact zeros.

    Defaults score the density of the real action dims only, integrated from t_min:
    the padding dims are always 0 in the data, so their density is a spike, their
    velocity is ~x/t near t=0, and the full padded density is infinite (it grows like
    D_pad * log(num_steps)). See results/SUMMARY.md.

    Pads, builds cache, builds v, calls likelihood_integrate.
    Returns the integrator dict.
    """
    cfg = policy.config
    action_dim = cfg.action_feature.shape[0]
    x = pad_actions(actions_norm[..., :action_dim], cfg.chunk_size, cfg.max_action_dim)
    v, bsize = _velocity_for_batch(policy, batch)
    if bsize != x.shape[0]:
        raise ValueError(f"batch has {bsize} observations but got {x.shape[0]} chunks")
    mask = real_dim_mask(policy) if real_dims_only else None
    return likelihood_integrate(v, x, num_steps=num_steps, n_probes=n_probes, seed=seed, t_min=t_min, dim_mask=mask)


def sample_chunks(policy, batch: dict, noise: Tensor | None = None, num_steps: int | None = None) -> Tensor:
    """The stock sampler with RTC off: lerobot's euler_integrate over denoise_step.

    Allows overriding num_steps and passing fixed noise. Returns padded, normalized
    chunks (B, chunk_size, max_action_dim); ``[..., :action_dim]`` matches
    ``policy.predict_action_chunk(batch, noise)``.
    """
    m = _require_lerobot()
    cfg = policy.config
    with torch.no_grad():
        v, bsize = _velocity_for_batch(policy, batch)
        if noise is None:
            device = next(policy.parameters()).device
            noise = policy.model.sample_noise((bsize, cfg.chunk_size, cfg.max_action_dim), device)
        return m.euler_integrate(v, noise, num_steps or cfg.num_steps)


def select_best_of_n(
    policy,
    batch: dict,
    N: int,
    num_steps_sample: int = 10,
    num_steps_lik: int = 32,
    n_probes: int = 4,
    seed: int = 0,
    t_min: float = DEFAULT_T_MIN,
) -> dict[str, Tensor]:
    """Expand the single observation to N (via .expand, no copy), sample N chunks
    with N different noises, score all N.

    TODO: the prefix cache is computed twice (sample, score), each at batch size N.

    Returns {"chunk", "logp_best", "logp_all", "chunks_all"}; chunks are padded, normalized.
    """
    cfg = policy.config
    batch_n = {
        k: val.expand(N, *val.shape[1:]) if isinstance(val, Tensor) and val.ndim > 0 and val.shape[0] == 1 else val
        for k, val in batch.items()
    }
    device = next(policy.parameters()).device
    gen = torch.Generator().manual_seed(seed)
    noise = torch.randn(N, cfg.chunk_size, cfg.max_action_dim, generator=gen).to(device)

    chunks = sample_chunks(policy, batch_n, noise=noise, num_steps=num_steps_sample)
    logp = action_log_likelihood(
        policy, batch_n, chunks, num_steps=num_steps_lik, n_probes=n_probes, seed=seed, t_min=t_min
    )["logp"]
    best = logp.argmax()
    return {"chunk": chunks[best], "logp_best": logp[best], "logp_all": logp, "chunks_all": chunks}
