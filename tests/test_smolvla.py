"""SmolVLA adapter tests on a tiny randomly initialized SmolVLA (real lerobot code,
2 VLM layers, no pretrained weights). Needs lerobot and Hub access for the SmolVLM2
config/tokenizer (a few MB). Building the model takes ~40s on CPU, once per session.
"""

import pytest
import torch

from fm_likelihood import exact_trace, hutchinson, likelihood_integrate, make_probes
from fm_likelihood.adapters import smolvla as A

CHUNK, ACTION_DIM, MAX_ACTION_DIM = 8, 6, 32


def test_pad_actions():
    a = torch.randn(2, 5, 6)
    p = A.pad_actions(a, 8, 32)
    assert p.shape == (2, 8, 32)
    assert torch.equal(p[:, :5, :6], a) and p[:, 5:].abs().sum() == 0 and p[:, :, 6:].abs().sum() == 0
    assert torch.equal(A.pad_actions(p, 8, 32), p)  # already padded: unchanged
    with pytest.raises(ValueError):
        A.pad_actions(torch.randn(1, 9, 6), 8, 32)


@pytest.fixture(scope="module")
def policy():
    pytest.importorskip("lerobot")
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    cfg = SmolVLAConfig(
        input_features={
            "observation.images.top": PolicyFeature(FeatureType.VISUAL, (3, 64, 64)),
            "observation.state": PolicyFeature(FeatureType.STATE, (ACTION_DIM,)),
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (ACTION_DIM,))},
        load_vlm_weights=False,
        num_vlm_layers=2,  # layer 0 self-attn (appends to the cache), layer 1 cross-attn
        chunk_size=CHUNK,
        n_action_steps=CHUNK,
        device="cpu",
    )
    torch.manual_seed(0)
    try:
        return SmolVLAPolicy(cfg).to(torch.float32).eval()
    except OSError as e:  # no Hub access for the SmolVLM2 config/tokenizer
        pytest.skip(f"cannot build tiny SmolVLA: {e}")


def make_batch(policy, B=2):
    texts = ["pick up the cube", "place it in the box"][:B] + ["stack"] * max(0, B - 2)
    tok = policy.model.vlm_with_expert.processor.tokenizer(texts, padding="longest", return_tensors="pt")
    g = torch.Generator().manual_seed(B)
    return {
        "observation.images.top": torch.rand(B, 3, 64, 64, generator=g),
        "observation.state": torch.randn(B, ACTION_DIM, generator=g),
        "observation.language.tokens": tok["input_ids"],
        "observation.language.attention_mask": tok["attention_mask"].bool(),
    }


@pytest.fixture(scope="module")
def batch(policy):
    return make_batch(policy)


@pytest.fixture(scope="module")
def velocity(policy, batch):
    """(v, prefix_pad_masks, past_key_values, inputs) for the 2-observation batch."""
    inputs = A.prepare_inputs(policy, batch)
    pm, kv = A.build_prefix_cache(policy.model, *inputs)
    return A.make_velocity_fn(policy.model, pm, kv, bsize=2), pm, kv, inputs


def noise(B=2, seed=0):
    return torch.randn(B, CHUNK, MAX_ACTION_DIM, generator=torch.Generator().manual_seed(seed))


def test_sample_chunks_matches_predict_action_chunk(policy, batch):
    eps = noise()
    ref = policy.predict_action_chunk(dict(batch), noise=eps.clone())
    ours = A.sample_chunks(policy, batch, noise=eps.clone())
    assert ours.shape == (2, CHUNK, MAX_ACTION_DIM)
    torch.testing.assert_close(ours[..., :ACTION_DIM], ref, rtol=0, atol=1e-6)


def test_cached_velocity_matches_joint_pass(policy, velocity):
    """Validation step 1: cache path == VLAFlowMatching.forward's joint pass."""
    m = A._require_lerobot()
    v, _, _, (images, img_masks, lang_tokens, lang_masks, state) = velocity
    model = policy.model
    a, eps = noise(seed=1), noise(seed=2)
    for t in (0.1, 0.5, 0.9):
        x_t = t * eps + (1 - t) * a
        v_a = v(x_t, torch.tensor(t))
        with torch.no_grad():
            pe, ppm, pam = model.embed_prefix(images, img_masks, lang_tokens, lang_masks, state=state)
            se, spm, sam = model.embed_suffix(x_t, torch.full((2,), t))
            pad, att = torch.cat([ppm, spm], 1), torch.cat([pam, sam], 1)
            (_, suffix_out), _ = model.vlm_with_expert.forward(
                attention_mask=m.make_att_2d_masks(pad, att),
                position_ids=torch.cumsum(pad, 1) - 1,
                past_key_values=None,
                inputs_embeds=[pe, se],
                use_cache=False,
            )
            v_b = model.action_out_proj(suffix_out[:, -CHUNK:].float())
        assert (v_a - v_b).abs().max() < 1e-4, t


def test_velocity_leaves_cache_untouched(velocity):
    """After forward + backward passes the prefix K/V are the originals, with no autograd history."""
    v, _, kv, _ = velocity
    before = [(layer.keys, layer.values) for layer in kv.layers]
    x = noise()
    hutchinson(v, x, torch.tensor(0.3), make_probes(x.shape, 2, 0, "cpu"))
    hutchinson(v, x, torch.tensor(0.6), make_probes(x.shape, 2, 0, "cpu"))
    for (k, val), layer in zip(before, kv.layers):
        assert layer.keys is k and layer.values is val
        assert layer.keys.grad_fn is None and layer.values.grad_fn is None


def test_velocity_batch_independent(velocity):
    """Hutchinson's per-sample sum assumes no cross-sample Jacobian terms."""
    v, _, _, _ = velocity
    x = noise().requires_grad_(True)
    (g,) = torch.autograd.grad(v(x, torch.tensor(0.5))[1].sum(), x)
    assert g[0].abs().max() == 0 and g[1].abs().max() > 0


def test_hutchinson_vs_exact_on_smolvla(policy):
    """Validation step 3, small: Hutchinson mean over seeds agrees with exact_trace."""
    b1 = make_batch(policy, B=1)
    pm, kv = A.build_prefix_cache(policy.model, *A.prepare_inputs(policy, b1))
    v = A.make_velocity_fn(policy.model, pm, kv, bsize=1)
    x, t = noise(B=1), torch.tensor(0.5)
    exact = exact_trace(v, x, t)
    ests = torch.stack([hutchinson(v, x, t, make_probes(x.shape, 8, s, "cpu"))[1] for s in range(30)])
    assert abs(ests.mean() - exact) < 4 * ests.std() / 30**0.5 + 1e-3


def test_round_trip(policy, batch, velocity):
    """Validation step 2: sample from noise, integrate back, recover the noise; error falls with K."""
    v, _, _, _ = velocity
    eps = noise(seed=3)
    errs = []
    for K in (16, 32):
        chunk = A.sample_chunks(policy, batch, noise=eps.clone(), num_steps=K)
        x_end = likelihood_integrate(v, chunk, num_steps=K, n_probes=1)["x_end"]
        errs.append(((x_end - eps).norm() / eps.norm()).item())
    assert errs[1] < errs[0] and errs[1] < 5e-2, errs


def test_action_log_likelihood(policy, batch):
    actions = A.sample_chunks(policy, batch, noise=noise(seed=4))[..., :ACTION_DIM]
    out = A.action_log_likelihood(policy, batch, actions, num_steps=4, n_probes=2)
    assert out["logp"].shape == (2,) and out["x_end"].shape == (2, CHUNK, MAX_ACTION_DIM)
    assert torch.isfinite(out["logp"]).all()
    torch.testing.assert_close(out["logp"], out["log_prior"] + out["int_div"])
    with pytest.raises(ValueError, match="observations"):
        A.action_log_likelihood(policy, batch, actions[:1], num_steps=2, n_probes=1)


def test_check_policy_rejects_no_cache(policy, batch):
    policy.config.use_cache = False
    try:
        with pytest.raises(ValueError, match="use_cache"):
            A.sample_chunks(policy, batch, noise=noise())
    finally:
        policy.config.use_cache = True


def test_select_best_of_n(policy):
    out = A.select_best_of_n(policy, make_batch(policy, B=1), N=3, num_steps_sample=4, num_steps_lik=4, n_probes=2)
    assert out["chunks_all"].shape == (3, CHUNK, MAX_ACTION_DIM) and out["logp_all"].shape == (3,)
    assert out["logp_best"] == out["logp_all"].max()
    assert torch.equal(out["chunk"], out["chunks_all"][out["logp_all"].argmax()])
    assert not torch.equal(out["chunks_all"][0], out["chunks_all"][1])  # different noises


def test_denoising_acceleration(policy, batch):
    from fm_likelihood.baselines import denoising_acceleration

    K, eps = 5, noise(seed=5)
    out = denoising_acceleration(policy, batch, noise=eps.clone(), num_steps=K)
    # Same sampler as the policy: final chunk identical to sample_chunks.
    torch.testing.assert_close(out["chunk"], A.sample_chunks(policy, batch, noise=eps.clone(), num_steps=K), rtol=0, atol=0)
    assert out["velocities"].shape == (K, 2, CHUNK, MAX_ACTION_DIM)
    assert out["accel_norm"].shape == (K - 1, 2)
    # Euler: x_0 = noise + dt * sum_k v_k with dt = -1/K.
    torch.testing.assert_close(out["chunk"], eps - out["velocities"].sum(0) / K, rtol=1e-5, atol=1e-5)
    ref = (out["velocities"][2, 1] - out["velocities"][1, 1]).norm()
    torch.testing.assert_close(out["accel_norm"][1, 1], ref)
    torch.testing.assert_close(out["accel_scalar"], out["accel_norm"].mean(0))
    torch.testing.assert_close(out["accel_max"], out["accel_norm"].max(0).values)
    assert not out["velocities"].requires_grad
    with pytest.raises(ValueError):
        denoising_acceleration(policy, batch, noise=eps, num_steps=1)


def test_action_log_likelihood_real_dims(policy, batch):
    """Default scoring ignores padding: a padded chunk with junk in the pad dims scores
    the same as its real dims alone, and the prior counts only CHUNK*ACTION_DIM elements."""
    chunk = A.sample_chunks(policy, batch, noise=noise(seed=6))
    junk = chunk.clone()
    junk[..., ACTION_DIM:] = torch.randn_like(junk[..., ACTION_DIM:])
    a = A.action_log_likelihood(policy, batch, chunk, num_steps=4, n_probes=2)
    b = A.action_log_likelihood(policy, batch, junk[..., :ACTION_DIM], num_steps=4, n_probes=2)
    c = A.action_log_likelihood(policy, batch, junk, num_steps=4, n_probes=2)
    torch.testing.assert_close(a["logp"], b["logp"])
    torch.testing.assert_close(a["logp"], c["logp"])
    x_end = a["x_end"][..., :ACTION_DIM]
    torch.testing.assert_close(a["log_prior"], fm_likelihood_log_prior(x_end))


def fm_likelihood_log_prior(x):
    from fm_likelihood import log_standard_normal
    return log_standard_normal(x)
