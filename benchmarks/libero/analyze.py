"""Compare failure detection: action log-likelihood vs denoising acceleration.

    python benchmarks/libero/analyze.py [--results DIR] [--balanced] [--force]

Signals (higher = more suspicious): neg_logp = -logp, accel_mean, accel_max.
Primary metric: episode score pooled over the first W chunks, where W is the smallest
number of chunks any successful episode has. Failed episodes run to the step limit and have
more chunks, so pooling over all chunks would partly measure episode length.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from balance import check, load_episodes  # noqa: E402
from metrics import auroc, bootstrap_auroc, roc_curve, threshold_at_fpr, zscore_within  # noqa: E402

NAN = float("nan")
ALL_SIGNALS = {
    "neg_logp": lambda c: -c["logp"],
    "accel_mean": lambda c: c["accel_mean"],
    "accel_max": lambda c: c["accel_max"],
    # consistency mode: previous plan's unexecuted tail under the new observation
    "neg_cons_logp": lambda c: -c["cons_logp"] if "cons_logp" in c else NAN,
    "cons_drop": lambda c: c["cons_new_logp"] - c["cons_logp"] if "cons_logp" in c else NAN,
}
LABELS = {"neg_logp": "likelihood (−logp)", "accel_mean": "accel (mean)", "accel_max": "accel (max)",
          "neg_cons_logp": "old plan −logp", "cons_drop": "consistency drop"}
SIGNALS = dict(ALL_SIGNALS)


def balanced_subsample(eps, seed=0):
    """Drop majority-class episodes at random, stratified by task, until classes are equal."""
    rng = np.random.default_rng(seed)
    y = np.array([not e["success"] for e in eps])
    maj = bool(y.sum() > (~y).sum())
    n_keep = int(min(y.sum(), (~y).sum()))
    maj_idx = np.flatnonzero(y == maj)
    tasks = np.array([eps[i]["task_id"] for i in maj_idx])
    # proportional allocation across tasks
    keep = []
    for t in np.unique(tasks):
        idx = maj_idx[tasks == t]
        k = int(round(n_keep * len(idx) / len(maj_idx)))
        keep += list(rng.choice(idx, size=min(k, len(idx)), replace=False))
    keep = set(keep) | set(np.flatnonzero(y != maj).tolist())
    return [e for i, e in enumerate(eps) if i in keep]


def chunk_matrix(eps, sig, z_task=False):
    """List of per-episode arrays of chunk scores (optionally z-scored within task)."""
    vals = [np.array([SIGNALS[sig](c) for c in e["chunks"]]) for e in eps]
    if z_task:
        flat = np.concatenate(vals)
        groups = np.concatenate([[e["task_id"]] * len(v) for e, v in zip(eps, vals)])
        ok = np.isfinite(flat)
        z = np.full_like(flat, NAN)
        z[ok] = zscore_within(flat[ok], groups[ok])
        out, i = [], 0
        for v in vals:
            out.append(z[i : i + len(v)]); i += len(v)
        vals = out
    return vals


def pooled(vals, how, W=None):
    f = np.nanmean if how == "mean" else np.nanmax
    out = []
    for v in vals:
        v = v[:W] if W else v
        out.append(f(v) if np.isfinite(v).any() else NAN)
    return np.array(out)


def online_alarm(vals_succ, vals_fail, fail_eps, W=None, fpr=0.10):
    """Alarm when a chunk's score exceeds thr; thr = flags at most fpr of successful episodes."""
    cut = (lambda v: v[:W]) if W else (lambda v: v)
    succ_max = [np.nanmax(cut(v)) for v in vals_succ if np.isfinite(cut(v)).any()]
    thr = threshold_at_fpr(succ_max, fpr) if succ_max else float("inf")
    flagged, first_step, lead = 0, [], []
    for v, e in zip(vals_fail, fail_eps):
        hit = np.flatnonzero(np.nan_to_num(cut(v), nan=-np.inf) > thr)
        if len(hit):
            flagged += 1
            s = e["chunks"][hit[0]]["start_step"]
            first_step.append(s); lead.append(e["steps"] - s)
    return {"threshold": float(thr), "frac_failures_flagged": flagged / max(len(vals_fail), 1),
            "median_first_alarm_step": float(np.median(first_step)) if first_step else None,
            "median_steps_before_end": float(np.median(lead)) if lead else None}


def analyze(eps, n_boot=1000):
    y = np.array([not e["success"] for e in eps])
    tasks = np.array([e["task_id"] for e in eps])
    succ_chunks = [e["n_chunks"] for e in eps if e["success"]]
    W = int(min(succ_chunks)) if succ_chunks else 1
    res = {"n": len(eps), "n_fail": int(y.sum()), "n_success": int((~y).sum()), "W": W, "tables": {},
           "mode": eps[0].get("mode", "plain"), "n_action_steps": eps[0].get("n_action_steps", 50)}
    for z in (False, True):
        vals = {s: chunk_matrix(eps, s, z_task=z) for s in SIGNALS}
        for pool_name, how, w in [("window_mean", "mean", W), ("window_worst", "max", W),
                                  ("all_mean", "mean", None), ("all_worst", "max", None)]:
            scores = {s: pooled(vals[s], how, w) for s in SIGNALS}
            key = f"{pool_name}{'_ztask' if z else ''}"
            res["tables"][key] = bootstrap_auroc(scores, y, n_boot=n_boot, strata=tasks)
            if key == "window_mean":
                res["roc"] = {s: [a.tolist() for a in roc_curve(scores[s], y)] for s in SIGNALS}
        if not z:
            # per-chunk AUROC at each chunk index both classes reach
            per = {}
            for ci in range(max(e["n_chunks"] for e in eps)):
                m = np.array([e["n_chunks"] > ci for e in eps])
                if y[m].all() or (~y[m]).all() or m.sum() < 10:
                    continue
                per[ci] = {s: auroc([v[ci] for v, mm in zip(vals[s], m) if mm], y[m]) for s in SIGNALS}
                per[ci] = {s: (None if np.isnan(x) else x) for s, x in per[ci].items()}
                per[ci]["n"] = int(m.sum()); per[ci]["n_fail"] = int(y[m].sum())
            res["per_chunk"] = per
            fe = [e for e in eps if not e["success"]]
            res["alarm"] = {}
            for s in SIGNALS:
                vs = [v for v, e in zip(vals[s], eps) if e["success"]]
                vf = [v for v, e in zip(vals[s], eps) if not e["success"]]
                res["alarm"][s] = {"window": online_alarm(vs, vf, fe, W), "all": online_alarm(vs, vf, fe, None)}
            res["traces"] = {s: {lab: [[float(x) for x in v] for v, e in zip(vals[s], eps) if e["success"] == (lab == "success")]
                                 for lab in ("success", "failure")} for s in SIGNALS}
    a_, b_ = ("neg_logp", "accel_mean") if "neg_logp" in SIGNALS else ("sig_neg_logp", "sig_accel_all")
    if a_ in SIGNALS and b_ in SIGNALS:
        xa, xb = np.concatenate(chunk_matrix(eps, a_)), np.concatenate(chunk_matrix(eps, b_))
        ok = np.isfinite(xa) & np.isfinite(xb)
        res["spearman_neg_logp_vs_accel_mean_chunks"] = spearman(xa[ok], xb[ok])
    t = res["timing"] = {}
    ch = [c for e in eps for c in e["chunks"]]
    t["sample_s_median"] = float(np.median([c["sample_s"] for c in ch]))
    t["lik_s_median"] = float(np.median([c["lik_s"] for c in ch]))
    return res


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def plots(res, out: Path, tag: str):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    for s, (fpr, tpr) in res["roc"].items():
        a = res["tables"]["window_mean"][s]["auroc"]
        ax.plot(fpr, tpr, label=f"{LABELS[s]}  AUROC {a:.3f}")
    ax.plot([0, 1], [0, 1], ls=":", c="gray")
    ax.set_xlabel("FPR (successes flagged)"); ax.set_ylabel("TPR (failures flagged)")
    ax.set_title(f"Episode score: mean of first {res['W']} chunks"); ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(out / f"roc{tag}.png", dpi=110); plt.close(fig)

    if len(SIGNALS) > 6:
        return
    fig, axs = plt.subplots(1, len(SIGNALS), figsize=(4 * len(SIGNALS), 3.5))
    for ax, s in zip(axs, SIGNALS):
        for lab, col in (("success", "C0"), ("failure", "C3")):
            tr = res["traces"][s][lab]
            L = max((len(v) for v in tr), default=0)
            med = [np.median([v[i] for v in tr if len(v) > i]) for i in range(L)]
            for v in tr:
                ax.plot(v, c=col, alpha=0.08, lw=0.8)
            ax.plot(med, c=col, lw=2, label=f"{lab} (n={len(tr)}) median")
        ax.set_title(LABELS[s]); ax.set_xlabel(f"chunk index ({res['n_action_steps']} steps each)")
    axs[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / f"traces{tag}.png", dpi=110); plt.close(fig)


def fmt(r):
    return f"{r['auroc']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]"


def summary_md(res, rep, res_bal=None) -> str:
    L = []
    L.append("# LIBERO failure detection: likelihood vs denoising acceleration\n")
    L.append(f"Mode: `{res['mode']}`, {res['n_action_steps']} actions executed per chunk. "
             f"Policy `lerobot/smolvla_libero`, suite `libero_10`, every executed chunk scored online. "
             f"Likelihood: real dims, t_min = 0.02, K = 8 Heun steps, 1 probe. "
             f"Baseline: velocity change across the 10 sampler steps that produced the executed chunk.\n")
    L.append(f"**Episodes:** {rep['n']} ({rep['success']} success, {rep['failure']} failure, success rate "
             f"{rep['success_rate']:.1%}). Balance gate (≥ 20% each class): "
             f"{'PASS' if rep['balanced'] else 'FAIL — see balanced subset'}.\n")
    L.append("| task | success |\n|---|---|")
    for t, s in sorted(rep["per_task"].items(), key=lambda kv: int(kv[0])):
        L.append(f"| {t} | {s['success']}/{s['n']} |")
    L.append("")
    L.append(f"## AUROC (failure = positive), 95% bootstrap CI, stratified by task\n")
    L.append(f"W = {res['W']} chunks (shortest successful episode). Primary row in bold.\n")
    sigs = list(SIGNALS)
    best_lik = "cons_drop" if "cons_drop" in sigs else "neg_logp"
    dkey = f"{best_lik} - accel_mean" if f"{best_lik} - accel_mean" in res["tables"]["window_mean"] else f"accel_mean - {best_lik}"
    sign = 1 if dkey.startswith(best_lik) else -1
    L.append("| pooling | " + " | ".join(LABELS[x] for x in sigs) + f" | Δ {LABELS[best_lik]} − accel mean [CI] |")
    L.append("|---" * (len(sigs) + 2) + "|")
    for key in ["window_mean", "window_worst", "window_mean_ztask", "window_worst_ztask",
                "all_mean", "all_worst", "all_mean_ztask", "all_worst_ztask"]:
        tb = res["tables"][key]
        d = tb[dkey]
        lo, hi = sorted([sign * d["ci"][0], sign * d["ci"][1]])
        row = f"| {key} | " + " | ".join(fmt(tb[x]) for x in sigs) + f" | {sign * d['diff']:+.3f} [{lo:+.3f}, {hi:+.3f}] |"
        L.append(row.replace(f"| {key} |", f"| **{key}** |") if key == "window_mean" else row)
    L.append("\n`all_*` pooling uses every chunk; failed episodes have more chunks, so it is length-confounded.\n")
    if res_bal is not None:
        tb = res_bal["tables"]["window_mean"]
        L.append(f"**Balanced subset** ({res_bal['n']} episodes), window_mean AUROC: "
                 + ", ".join(f"{LABELS[x]} {fmt(tb[x])}" for x in sigs) + ".\n")
    L.append("## Per-chunk AUROC (chunk index k, episodes still running)\n")
    L.append("| k | n (fail) | " + " | ".join(LABELS[x] for x in sigs) + " |")
    L.append("|---" * (len(sigs) + 2) + "|")
    f3 = lambda x: "—" if x is None else f"{x:.3f}"
    for k, r in res["per_chunk"].items():
        L.append(f"| {k} | {r['n']} ({r['n_fail']}) | " + " | ".join(f3(r[x]) for x in sigs) + " |")
    L.append("\n## Online alarm at 10% FPR on successful episodes\n")
    L.append("| signal | window: failures flagged | window: median alarm step | all chunks: flagged | all: median alarm step |\n|---|---|---|---|---|")
    for s, a in res["alarm"].items():
        w, al = a["window"], a["all"]
        L.append(f"| {LABELS[s]} | {w['frac_failures_flagged']:.0%} | {w['median_first_alarm_step']} | "
                 f"{al['frac_failures_flagged']:.0%} | {al['median_first_alarm_step']} |")
    L.append(f"\nSpearman(−logp, accel mean) over all chunks: {res['spearman_neg_logp_vs_accel_mean_chunks']:.2f}. "
             f"Median time per chunk batch: sampler+baseline {res['timing']['sample_s_median']:.2f} s, "
             f"likelihood {res['timing']['lik_s_median']:.2f} s.\n")
    L.append("Plots: `roc.png`, `traces.png`. Raw numbers: `analysis.json`.")
    return "\n".join(L) + "\n"


def summary_md_signals(res, rep, ref) -> str:
    try:
        from signals import SIGNAL_DOCS
    except ImportError:
        SIGNAL_DOCS = {}
    L = ["# Candidate failure-detection signals\n",
         f"Mode `{res['mode']}`, {res['n_action_steps']} actions per chunk. Episodes {rep['n']} "
         f"({rep['success']} success, {rep['failure']} failure). Balance gate: {'PASS' if rep['balanced'] else 'FAIL'}. "
         f"W = {res['W']} chunks. AUROC with 95% bootstrap CI (stratified by task); Δ is paired vs `{ref}`.\n",
         "| signal | window_mean | Δ vs ref [CI] | window_mean_ztask | window_worst | all_worst | alarm@10%FPR (window) |",
         "|---|---|---|---|---|---|---|"]
    tb = res["tables"]
    order = sorted(SIGNALS, key=lambda k: -tb["window_mean"][k]["auroc"])
    for k in order:
        if k == ref:
            d = "—"
        else:
            key = f"{k} - {ref}" if f"{k} - {ref}" in tb["window_mean"] else f"{ref} - {k}"
            sg = 1 if key.startswith(k) else -1
            r = tb["window_mean"][key]
            lo, hi = sorted([sg * r["ci"][0], sg * r["ci"][1]])
            d = f"{sg * r['diff']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        al = res["alarm"][k]["window"]["frac_failures_flagged"]
        L.append(f"| `{k}` | {fmt(tb['window_mean'][k])} | {d} | {fmt(tb['window_mean_ztask'][k])} | "
                 f"{fmt(tb['window_worst'][k])} | {fmt(tb['all_worst'][k])} | {al:.0%} |")
    L.append("\n## Definitions\n")
    for k in order:
        L.append(f"- `{k}`: {SIGNAL_DOCS.get(k, '')}")
    t = res["timing"]
    L.append(f"\nMedian time per chunk batch: sampler {t['sample_s_median']:.2f} s, all other signals {t['lik_s_median']:.2f} s.")
    return "\n".join(L) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=str(HERE / "results"))
    p.add_argument("--balanced", action="store_true", help="also report a class-balanced subsample")
    p.add_argument("--force", action="store_true", help="run even if the balance gate fails")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--signals", default=None, help="comma-separated sig_* subset")
    p.add_argument("--max-regen-err", type=float, default=None, help="mask chunks whose regenerated chunk differs more")
    p.add_argument("--ref", default="sig_accel_all", help="reference signal for paired differences (sig_* mode)")
    a = p.parse_args()
    out = Path(a.results)
    eps = load_episodes(out)
    if not any("cons_logp" in c for e in eps for c in e["chunks"]):
        for k in ("neg_cons_logp", "cons_drop"):
            SIGNALS.pop(k, None)
    sig_keys = sorted({k for e in eps for c in e["chunks"] for k in c if k.startswith("sig_")})
    if a.signals:
        sig_keys = [k for k in sig_keys if k in a.signals.split(",")]
    if sig_keys:
        SIGNALS.clear()
        for k in sig_keys:
            SIGNALS[k] = (lambda c, k=k: c.get(k, NAN))
            LABELS.setdefault(k, k)
        if a.max_regen_err is not None:
            n0 = sum(len(e["chunks"]) for e in eps)
            for e in eps:
                bad = [c for c in e["chunks"] if c.get("regen_err", 0) > a.max_regen_err]
                for c in bad:
                    for k in sig_keys:
                        c[k] = NAN
            nb = sum(1 for e in eps for c in e["chunks"] if c.get("regen_err", 0) > a.max_regen_err)
            print(f"masked {nb}/{n0} chunks with regen_err > {a.max_regen_err}")
    rep = check(eps)
    if not rep["balanced"] and not (a.force or a.balanced):
        sys.exit(f"Balance gate failed ({rep['success']} success / {rep['failure']} failure). "
                 f"Run balance.py for a top-up plan, or pass --balanced / --force.")
    res = analyze(eps, a.n_boot)
    res_bal = None
    if a.balanced or not rep["balanced"]:
        res_bal = analyze(balanced_subsample(eps), a.n_boot)
    plots(res, out, "")
    (out / "analysis.json").write_text(json.dumps({"full": {k: v for k, v in res.items() if k != "traces"},
                                                   "balanced": None if res_bal is None else
                                                   {k: v for k, v in res_bal.items() if k != "traces"}}, indent=1))
    md = summary_md_signals(res, rep, a.ref) if sig_keys else summary_md(res, rep, res_bal)
    (out / "SUMMARY.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
