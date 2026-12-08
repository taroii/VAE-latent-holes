# Trains one VAE per configuration and writes its metrics to results/mnist or results/synth.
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
TAU = 0.5
M_PRIOR = 20000
ACTIVE_VAR = 0.01
MNIST_SX = 0.2
SYN_SX = 0.1
SYN_SPREAD = 0.25
SYN_HIDDEN = (128, 128)
MNIST_STEPS = 20000
SYN_STEPS = 10000
MNIST_MAP = dict(k=2, n=60000, beta=1.0, seed=0)
MNIST_MAP_RES = 401
SYN_MAP_N = 10000


@torch.no_grad()
def decode(model, z, batch=4096):
    return torch.cat([model.decode(z[s:s + batch].float()) for s in range(0, z.shape[0], batch)])


# Hole fraction of Setting A with the same N and the trained VAE's average posterior variances.
def setting_a_reference(n, sig2, seed):
    k = len(sig2)
    mu = cv.setting_a_means(n, k, torch.sqrt(sig2), seed)
    z = cv.sample_prior(M_PRIOR, k, seed + 7)
    return cv.hole_fraction(cv.log_ratio(z, mu, sig2), TAU)


# Metrics shared by the MNIST and synthetic runs.
def evaluate(model, x, mu, var, sx, seed):
    n, k = mu.shape
    out, zp, logr = cv.coverage_stats(mu, var, TAU, M_PRIOR, M_PRIOR, seed)
    sig2 = var.mean(0)
    out.update({
        "N": n, "k": k, "rec": vae.reconstruction_loss(model, x, sx),
        "sigma_j": sig2.sqrt().tolist(),
        "active": int((mu.var(0) > ACTIVE_VAR).sum()),
        "setting_a_reference": setting_a_reference(n, sig2, seed),
        "eq5": cv.eq5_diag(n, sig2.numpy(), TAU, seed=seed),
    })
    return out, zp, logr


# r(z) at the same prior draws, built from held-out codes and from an equally sized subset of training codes.
def heldout_check(model, zp, mu, var, x_held, seed):
    n = mu.shape[0]
    nh = min(n, x_held.shape[0])
    mh, vh = vae.encode(model, x_held[:nh])
    idx = torch.randperm(n, generator=torch.Generator().manual_seed(seed))[:nh]
    lr_tr = cv.log_ratio(zp, mu[idx], var[idx])
    lr_he = cv.log_ratio(zp, mh, vh)
    return {"H_train": cv.hole_fraction(lr_tr, TAU), "H_held": cv.hole_fraction(lr_he, TAU),
            "corr_logr": float(np.corrcoef(lr_tr.numpy(), lr_he.numpy())[0, 1])}


# Largest class probability for each decoded image.
@torch.no_grad()
def classifier_conf(clf, xd):
    return torch.cat([torch.softmax(clf(xd[s:s + 4096]), 1).max(1).values for s in range(0, xd.shape[0], 4096)])


def run_mnist(k, n, beta, seed, steps, clf, xtr, ytr, xte, force=False):
    name = f"k{k}_n{n}_b{beta:g}_s{seed}"
    path = os.path.join(RESULTS, "mnist", name + ".json")
    if os.path.exists(path) and not force:
        return
    t0 = time.time()
    idx = vae.subset(xtr.shape[0], n, seed)
    x, y = xtr[idx], ytr[idx]
    model = vae.train_vae(x, k, beta=beta, sx=MNIST_SX, steps=steps, seed=seed)
    mu, var = vae.encode(model, x)
    out, zp, logr = evaluate(model, x, mu, var, MNIST_SX, seed)
    out["heldout"] = heldout_check(model, zp, mu, var, xte, seed)
    # Classifier confidence on decoded prior draws, split by whether the draw is in a hole.
    xd = decode(model, zp)
    conf = classifier_conf(clf, xd).double()
    hole = logr < math.log(TAU)
    zq = cv.sample_qagg(zp.shape[0], mu, var, seed + 3)
    out["conf_data"] = float(classifier_conf(clf, decode(model, zq)).mean())
    out["conf_in"] = float(conf[hole].mean()) if hole.any() else None
    out["conf_out"] = float(conf[~hole].mean()) if (~hole).any() else None
    out.update({"beta": beta, "seed": seed, "time": time.time() - t0})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arrays = dict(logr=logr.float().numpy(), conf=conf.float().numpy())
    # Only the run shown in the MNIST map figure stores its coverage map.
    if dict(k=k, n=n, beta=beta, seed=seed) == MNIST_MAP:
        arrays.update(mnist_map(mu, var, y))
    np.savez_compressed(path.replace(".json", ".npz"), **arrays)
    with open(path, "w") as f:
        json.dump(out, f)
    print(name, {kk: round(out[kk], 4) for kk in ("H", "kl_p_q", "kl_q_p", "mi", "rec")}, out["active"], f"{out['time']:.0f}s", flush=True)


# Coverage map and the median code of each digit.
def mnist_map(mu, var, y):
    medians = torch.stack([mu[y == d].median(0).values for d in range(10)])
    return dict(map=cv.ratio_map(mu, var, res=MNIST_MAP_RES), digit_medians=medians.numpy())


def run_synth(sep, n, k, beta, seed, steps, force=False):
    name = f"sep{sep:g}_n{n}_k{k}_b{beta:g}_s{seed}"
    path = os.path.join(RESULTS, "synth", name + ".json")
    if os.path.exists(path) and not force:
        return
    t0 = time.time()
    x = vae.clusters(n, sep, SYN_SPREAD, seed)
    xh = vae.clusters(10000, sep, SYN_SPREAD, seed + 1000)
    model = vae.train_vae(x, k, beta=beta, sx=SYN_SX, steps=steps, seed=seed, hidden=SYN_HIDDEN, sigmoid=False, dev=torch.device("cpu"))
    mu, var = vae.encode(model, x)
    out, zp, logr = evaluate(model, x, mu, var, SYN_SX, seed)
    xd = decode(model, zp).double().numpy()
    # A decoded draw is off the data when its true density is below the first percentile of fresh data.
    thr = np.quantile(vae.clusters_logpdf(xh.numpy(), sep, SYN_SPREAD), 0.01)
    off = vae.clusters_logpdf(xd, sep, SYN_SPREAD) < thr
    hole = (logr < math.log(TAU)).numpy()
    out["off_data"] = float(off.mean())
    out["off_in"] = float(off[hole].mean()) if hole.any() else None
    out["off_out"] = float(off[~hole].mean()) if (~hole).any() else None
    out.update({"sep": sep, "beta": beta, "seed": seed, "time": time.time() - t0})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if seed == 0 and n == SYN_MAP_N:
        np.savez_compressed(path.replace(".json", ".npz"), map=cv.ratio_map(mu, var))
    with open(path, "w") as f:
        json.dump(out, f)
    print(name, {kk: round(out[kk], 4) for kk in ("H", "off_data", "kl_p_q", "kl_q_p", "mi")}, f"{out['time']:.0f}s", flush=True)


# Configurations of each sweep; every one is run for every seed.
SWEEPS = {
    "mnist_k": [dict(k=k, n=60000, beta=1.0) for k in (2, 3, 4, 6, 8, 16, 32)],
    "mnist_n": [dict(k=k, n=n, beta=1.0) for k in (2, 4) for n in (500, 2000, 6000, 20000, 60000)],
    "mnist_beta": [dict(k=8, n=60000, beta=b) for b in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)],
    "mnist_beta_k2": [dict(k=2, n=60000, beta=b) for b in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)],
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
        xtr, ytr = vae.mnist(True)
        xte, _ = vae.mnist(False)
        clf = vae.load_classifier(os.path.join(RESULTS, "classifier.pt"))
        for seed in a.seeds:
            for c in SWEEPS[a.sweep]:
                run_mnist(c["k"], c["n"], c["beta"], seed, a.steps or MNIST_STEPS, clf, xtr, ytr, xte, a.force)
    else:
        for seed in a.seeds:
            for c in SWEEPS[a.sweep]:
                run_synth(c["sep"], c["n"], c["k"], c["beta"], seed, a.steps or SYN_STEPS, a.force)


if __name__ == "__main__":
    main()
