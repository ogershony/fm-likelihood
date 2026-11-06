import time, torch
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from fm_likelihood.baselines import denoising_acceleration
from fm_likelihood.adapters import smolvla as A

dev = "cuda"
print(torch.cuda.get_device_name(0), flush=True)
policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base").to(dev).to(torch.float32).eval()
cfg = policy.config
print({k: (v.type, v.shape) for k, v in cfg.input_features.items()}, cfg.output_features, cfg.chunk_size, cfg.max_action_dim, cfg.num_steps, flush=True)
B = 8
g = torch.Generator().manual_seed(0)
batch = {}
for k, f in cfg.input_features.items():
    batch[k] = (torch.rand if "image" in k else torch.randn)(B, *f.shape, generator=g).to(dev)
tok = policy.model.vlm_with_expert.processor.tokenizer(["pick up the cube\n"] * B, padding="max_length", max_length=cfg.tokenizer_max_length, return_tensors="pt")
batch["observation.language.tokens"] = tok["input_ids"].to(dev)
batch["observation.language.attention_mask"] = tok["attention_mask"].bool().to(dev)
noise = torch.randn(B, cfg.chunk_size, cfg.max_action_dim, generator=g).to(dev)

out = denoising_acceleration(policy, batch, noise=noise.clone(), num_steps=10)
ref = A.sample_chunks(policy, batch, noise=noise.clone(), num_steps=10)
print("max |chunk - sample_chunks| =", (out["chunk"] - ref).abs().max().item())
print("accel_norm per step (sample 0):", [round(x, 3) for x in out["accel_norm"][:, 0].tolist()])
print("accel_scalar:", [round(x, 3) for x in out["accel_scalar"].tolist()])
print("accel_max:", [round(x, 3) for x in out["accel_max"].tolist()])
print("finite:", all(torch.isfinite(v).all().item() for v in out.values()))
for _ in range(2): denoising_acceleration(policy, batch, num_steps=10)
torch.cuda.synchronize(); t0 = time.perf_counter(); n = 5
for _ in range(n): denoising_acceleration(policy, batch, num_steps=10)
torch.cuda.synchronize(); print(f"denoising_acceleration B=8 K=10: {(time.perf_counter()-t0)/n*1000:.1f} ms/call")
