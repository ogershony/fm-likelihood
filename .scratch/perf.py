import sys, time, json, torch
sys.path.insert(0, "scripts")
import validate_smolvla as V
from pathlib import Path
from fm_likelihood.adapters import smolvla as A
ctx = V.Ctx(out=Path(".scratch/dbg"), device=torch.device("cuda"))
s = V.load(ctx); pol = s["policy"]
batch, actions = V.obs_batch(ctx)   # 16 observations
sync = torch.cuda.synchronize
def timeit(fn, n=2):
    fn(); sync(); t = time.perf_counter()
    for _ in range(n): fn()
    sync(); return (time.perf_counter() - t) / n * 1000
out = {}
# 1) Where does time go: one velocity forward and one forward+VJP, vs batch size
v16, _ = A._velocity_for_batch(pol, batch)
for B in (1, 16):
    b = V.subbatch(batch, slice(0, B)); v, _ = A._velocity_for_batch(pol, b)
    x = torch.randn(B, 50, 32, device="cuda"); t = torch.tensor(0.5, device="cuda")
    with torch.no_grad(): fwd = timeit(lambda: v(x, t), 10)
    from fm_likelihood import hutchinson, make_probes
    P = make_probes(x.shape, 4, 0, "cuda")
    hut = timeit(lambda: hutchinson(v, x, t, P), 5)
    out[f"fwd_ms_B{B}"] = fwd; out[f"fwd+4vjp_ms_B{B}"] = hut
    print(f"B={B}: forward {fwd:.1f} ms, forward+4 VJP {hut:.1f} ms", flush=True)
# GPU-side time of the forward (kernel time only) vs wall time
from torch.profiler import profile, ProfilerActivity
x = torch.randn(1, 50, 32, device="cuda"); b1 = V.subbatch(batch, slice(0, 1)); v1, _ = A._velocity_for_batch(pol, b1)
with torch.no_grad():
    v1(x, torch.tensor(0.5, device="cuda")); sync()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(5): v1(x, torch.tensor(0.5, device="cuda"))
        sync()
ev = prof.key_averages()
gpu_us = sum(e.self_device_time_total for e in ev) / 5
nk = sum(e.count for e in ev if e.self_device_time_total > 0) / 5
out["fwd_B1_gpu_kernel_ms"] = gpu_us / 1000; out["fwd_B1_kernels"] = nk
print(f"B=1 forward: GPU kernel time {gpu_us/1000:.1f} ms over ~{nk:.0f} kernels", flush=True)
# 2) Throughput at (K=32,P=4) vs batch
for B in (1, 8, 16, 32):
    idx = list(range(16)) * 2
    b = V.subbatch(batch, slice(0, min(B, 16))) if B <= 16 else {k: (torch.cat([v, v]) if isinstance(v, torch.Tensor) and v.ndim > 0 else v) for k, v in batch.items()}
    a = actions[:B] if B <= 16 else torch.cat([actions, actions])
    ms = timeit(lambda: A.action_log_likelihood(pol, b, a, num_steps=32, n_probes=4), 1)
    out[f"lik_K32P4_B{B}_ms"] = ms
    print(f"K=32 P=4 B={B}: {ms:.0f} ms  -> {B/ms*1000:.2f} chunks/s", flush=True)
# 3) Cheaper configs: latency (B=1) and detection quality on 16 obs
ref = A.action_log_likelihood(pol, batch, actions, num_steps=64, n_probes=8)["logp"]
g = torch.Generator().manual_seed(123)
noisy = {sg: actions + sg * torch.randn(actions.shape, generator=g).cuda() for sg in (0.02, 0.05)}
def spear(a, b):
    ra, rb = a.argsort().argsort().float(), b.argsort().argsort().float()
    return torch.corrcoef(torch.stack([ra, rb]))[0, 1].item()
for K, P in [(32, 4), (16, 4), (16, 1), (8, 4), (8, 1), (4, 1)]:
    ms = timeit(lambda: A.action_log_likelihood(pol, b1, actions[:1], num_steps=K, n_probes=P), 1)
    clean = A.action_log_likelihood(pol, batch, actions, num_steps=K, n_probes=P)["logp"]
    r = {"ms_B1": ms, "spearman_vs_ref": spear(clean, ref), "mean_abs_err_vs_ref": (clean - ref).abs().mean().item()}
    for sg, xn in noisy.items():
        ln = A.action_log_likelihood(pol, batch, xn, num_steps=K, n_probes=P)["logp"]
        r[f"frac_noisy_below_clean_s{sg}"] = (ln < clean).float().mean().item()
        r[f"median_gap_s{sg}"] = (clean - ln).median().item()
    out[f"K{K}_P{P}"] = r
    print(f"K={K} P={P}: {ms:.0f} ms (B=1) | rank corr vs K64P8 {r['spearman_vs_ref']:.3f} | |err| {r['mean_abs_err_vs_ref']:.1f} | noisy<clean: s0.02 {r['frac_noisy_below_clean_s0.02']:.2f} (gap {r['median_gap_s0.02']:.0f}), s0.05 {r['frac_noisy_below_clean_s0.05']:.2f} (gap {r['median_gap_s0.05']:.0f})", flush=True)
Path(".scratch/perf.json").write_text(json.dumps(out, indent=2))
