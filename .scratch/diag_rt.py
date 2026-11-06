import sys, torch
sys.path.insert(0, "scripts")
import validate_smolvla as V
from pathlib import Path
from fm_likelihood import likelihood_integrate
from fm_likelihood.adapters import smolvla as A
ctx = V.Ctx(out=Path(".scratch/dbg"), device=torch.device("cuda"))
s = V.load(ctx); cfg = s["cfg"]; pol = s["policy"]
batch, actions = V.obs_batch(ctx); batch = V.subbatch(batch, slice(0, 4)); actions = actions[:4]
noise = torch.randn(4, 50, 32, generator=torch.Generator().manual_seed(2)).cuda()
v, _ = A._velocity_for_batch(pol, batch)
rel = lambda a, b: ((a - b).norm() / b.norm()).item()
for K in (32, 64, 128):
    chunk = A.sample_chunks(pol, batch, noise=noise.clone(), num_steps=K)
    xe = likelihood_integrate(v, chunk, num_steps=K, n_probes=1)["x_end"]
    print(f"K={K} rel_err real={rel(xe[...,:6], noise[...,:6]):.4f} pad={rel(xe[...,6:], noise[...,6:]):.4f}  |chunk pad| max={chunk[...,6:].abs().max():.2e} mean={chunk[...,6:].abs().mean():.2e}", flush=True)
# velocity in pad dims vs x/t along the sampling path: v_pad * t / x_pad
with torch.no_grad():
    x = noise.clone(); K = 64
    for k in range(K):
        t = 1 - k / K
        vt = v(x, torch.tensor(t, device="cuda"))
        if k % 8 == 0 or k >= K - 3:
            ratio = (vt[..., 6:] * t / x[..., 6:]).median().item()
            print(f"t={t:.3f} |v_real|={vt[...,:6].abs().mean():.3f} |v_pad|={vt[...,6:].abs().mean():.3f}  median(v_pad*t/x_pad)={ratio:.3f}", flush=True)
        x = x - vt / K
# divergence split: real vs pad dims, Hutchinson restricted with probes zero on other dims, at small t on a data chunk
from fm_likelihood import hutchinson, make_probes
a = A.pad_actions(actions, 50, 32)
for t in (0.02, 0.05, 0.1, 0.3, 0.6, 0.9):
    xt = t * noise + (1 - t) * a
    P = make_probes(xt.shape, 16, 0, "cuda")
    m = torch.zeros_like(xt); m[..., :6] = 1
    _, dr = hutchinson(v, xt, torch.tensor(t, device="cuda"), P * m)
    _, dp = hutchinson(v, xt, torch.tensor(t, device="cuda"), P * (1 - m))
    print(f"t={t}: div_real={dr.mean():.1f} div_pad={dp.mean():.1f}  (-1300/t would be {-1300/t:.0f}; +1300/t {1300/t:.0f})", flush=True)
