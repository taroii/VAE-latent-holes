import argparse
import json
import math
import os
import time

import numpy as np
import torch

from . import coverage as cv
from . import vae

RESULTS = "results"
TAUS = (0.5, 0.1)
MNIST_SX = 0.2
SYN_SX = 0.1
SYN_SPREAD = 0.25
SYN_HIDDEN = (128, 128)


@torch.no_grad()
def decode(model, z, batch=4096):
    return torch.cat([model.decode(z[s:s + batch].float()) for s in range(0, z.shape[0], batch)])


def matched_random_H(n, sig2, seed, m=20000):
    k = len(sig2)
    mu = cv.random_means(n, k, torch.sqrt(sig2), seed)
    z = cv.sample_prior(m, k, seed + 7)
    logr = cv.log_ratio(z, mu, sig2)
    return {f"H_{t}": cv.hole_fraction(logr, t) for t in TAUS}


def evaluate(model, x, sx, x_held=None, seed=0, m_prior=20000):
    mu, var = vae.encode(model, x)
    n, k = mu.shape
    stats, zp, logr = cv.coverage_stats(mu, var, TAUS, m_prior, m_prior, seed)
    sig2 = var.mean(0)
    act = mu.var(0) > 0.01
    rec, kl = vae.elbo_terms(model, x, sx)
    out = dict(stats)
    out.update({
        "N": n, "k": k, "rec": rec, "kl": kl,
        "sigma_j": sig2.sqrt().tolist(),
        "mu_var_j": mu.var(0).tolist(),
        "active": int(act.sum()),
        "matched_random": matched_random_H(n, sig2, seed),
        "pred_gamma": {f"H_{t}": cv.predicted_H_diag(n, sig2.numpy(), t, seed=seed) for t in TAUS},
    })
    if x_held is not None:
        nh = min(n, x_held.shape[0])
        mh, vh = vae.encode(model, x_held[:nh])
        idx = torch.randperm(n, generator=torch.Generator().manual_seed(seed))[:nh]
        lr_tr = cv.log_ratio(zp, mu[idx], var[idx])
        lr_he = cv.log_ratio(zp, mh, vh)
        out["heldout"] = {"n": nh, **{f"H_{t}_train": cv.hole_fraction(lr_tr, t) for t in TAUS},
                          **{f"H_{t}_held": cv.hole_fraction(lr_he, t) for t in TAUS},
                          "corr_logr": float(np.corrcoef(lr_tr.numpy(), lr_he.numpy())[0, 1])}
    return out, zp, logr


@torch.no_grad()
def classifier_conf(clf, xd):
    return torch.cat([torch.softmax(clf(xd[s:s + 4096]), 1).max(1).values for s in range(0, xd.shape[0], 4096)])


def run_mnist(k, n, beta, seed, steps, clf, xtr, xte, force=False):
    name = f"k{k}_n{n}_b{beta:g}_s{seed}"
    path = os.path.join(RESULTS, "mnist", name + ".json")
    if os.path.exists(path) and not force:
        return
    t0 = time.time()
    x = vae.subset(xtr, n, seed)
    model = vae.train_vae(x, k, beta=beta, sx=MNIST_SX, steps=steps, seed=seed)
    out, zp, logr = evaluate(model, x, MNIST_SX, xte, seed)
    xd = decode(model, zp)
    conf = classifier_conf(clf, xd).double()
    hole = logr < math.log(0.5)
    zq = cv.sample_qagg(zp.shape[0], *vae.encode(model, x), seed + 3)
    out["conf_data"] = float(classifier_conf(clf, decode(model, zq)).mean())
    out["conf_in"] = float(conf[hole].mean()) if hole.any() else None
    out["conf_out"] = float(conf[~hole].mean()) if (~hole).any() else None
    out.update({"beta": beta, "seed": seed, "steps": steps, "sx": MNIST_SX, "device": str(vae.device()), "time": time.time() - t0})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path.replace(".json", ".npz"), logr=logr.float().numpy(), conf=conf.float().numpy())
    if k == 2 and seed == 0:
        torch.save(model.state_dict(), path.replace(".json", ".pt"))
    with open(path, "w") as f:
        json.dump(out, f)
    print(name, {kk: round(out[kk], 4) for kk in ("H_0.5", "kl_p_q", "kl_q_p", "mi", "rec")}, out["active"], f"{out['time']:.0f}s", flush=True)


def run_synth(sep, n, k, beta, seed, steps, force=False):
    name = f"sep{sep:g}_n{n}_k{k}_b{beta:g}_s{seed}"
    path = os.path.join(RESULTS, "synth", name + ".json")
    if os.path.exists(path) and not force:
        return
    t0 = time.time()
    x, _ = vae.clusters(n, sep, SYN_SPREAD, seed)
    xh, _ = vae.clusters(10000, sep, SYN_SPREAD, seed + 1000)
    model = vae.train_vae(x, k, beta=beta, sx=SYN_SX, steps=steps, seed=seed, hidden=SYN_HIDDEN, sigmoid=False, dev=torch.device("cpu"))
    out, zp, logr = evaluate(model, x, SYN_SX, xh, seed)
    xd = decode(model, zp).double().numpy()
    thr = np.quantile(vae.clusters_logpdf(xh.numpy(), sep, SYN_SPREAD), 0.01)
    off = vae.clusters_logpdf(xd, sep, SYN_SPREAD) < thr
    hole = (logr < math.log(0.5)).numpy()
    out["off_data"] = float(off.mean())
    out["off_in"] = float(off[hole].mean()) if hole.any() else None
    out["off_out"] = float(off[~hole].mean()) if (~hole).any() else None
    out.update({"sep": sep, "beta": beta, "seed": seed, "steps": steps, "sx": SYN_SX, "spread": SYN_SPREAD, "device": "cpu", "time": time.time() - t0})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path.replace(".json", ".pt"))
    with open(path, "w") as f:
        json.dump(out, f)
    print(name, {kk: round(out[kk], 4) for kk in ("H_0.5", "off_data", "kl_p_q", "kl_q_p", "mi")}, f"{out['time']:.0f}s", flush=True)


SWEEPS = {
    "mnist_k": [dict(k=k, n=60000, beta=1.0) for k in (2, 3, 4, 6, 8, 16, 32)],
    "mnist_n": [dict(k=k, n=n, beta=1.0) for k in (2, 4) for n in (500, 2000, 6000, 20000, 60000)],
    "mnist_beta": [dict(k=8, n=60000, beta=b) for b in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)],
    "synth_sep": [dict(sep=s, n=10000, k=2, beta=1.0) for s in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)],
    "synth_n": [dict(sep=2.0, n=n, k=2, beta=1.0) for n in (100, 300, 1000, 3000, 10000, 30000)],
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sweep", choices=sorted(SWEEPS))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    if a.sweep.startswith("mnist"):
        xtr, _ = vae.mnist(True)
        xte, _ = vae.mnist(False)
        clf = vae.load_classifier(os.path.join(RESULTS, "classifier.pt"))
        for seed in a.seeds:
            for c in SWEEPS[a.sweep]:
                run_mnist(c["k"], c["n"], c["beta"], seed, a.steps or 20000, clf, xtr, xte, a.force)
    else:
        for seed in a.seeds:
            for c in SWEEPS[a.sweep]:
                run_synth(c["sep"], c["n"], c["k"], c["beta"], seed, a.steps or 10000, a.force)


if __name__ == "__main__":
    main()
