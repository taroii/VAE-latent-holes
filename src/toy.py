import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap, LogNorm

from . import coverage as cv
from . import figures as style

SIGMA = 0.3
TAU = 0.5
RADIUS = 1.5
SPREAD = 0.3
N_CLUSTERS = 3


def centers2d():
    return cv.cluster_centers(N_CLUSTERS, 2, RADIUS)


def H_random(n, k, sigma, tau, seed, m):
    mu = cv.random_means(n, k, sigma, seed)
    z = cv.sample_prior(m, k, 10_000 + seed)
    return cv.hole_fraction(cv.log_ratio(z, mu, torch.full((k,), sigma ** 2)), tau)


def H_cluster(n, seed, m):
    mu = cv.clustered_means(n, centers2d(), SPREAD, seed)
    z = cv.sample_prior(m, 2, 10_000 + seed)
    return cv.hole_fraction(cv.log_ratio(z, mu, torch.full((2,), SIGMA ** 2)), TAU)


def check_A(n_draws=4_000_000, seed=0):
    rows = []
    cases = [(1, 0.5, [0.7]), (2, 0.5, [0.5, 0.3]), (2, 0.3, [0.0, 0.0]), (3, 0.6, [1.0, -0.5, 0.2])]
    rng = np.random.default_rng(seed)
    for k, s, z in cases:
        z = np.array(z)
        mu = rng.standard_normal((n_draws, k)) * np.sqrt(1 - s ** 2)
        logk = -0.5 * (k * np.log(2 * np.pi * s ** 2) + ((z - mu) ** 2).sum(1) / s ** 2)
        logp = -0.5 * (k * np.log(2 * np.pi) + (z ** 2).sum())
        rows.append({"k": k, "sigma": s, "z": z.tolist(),
                     "simulated": float(np.mean(np.exp(2 * (logk - logp)))),
                     "A": cv.A_iso(z, s)})
    return rows


def pred_table(sets=12, m=3000):
    rows = []
    for k, n in [(2, 100), (2, 1000), (4, 1000), (4, 10000), (8, 1000), (8, 10000)]:
        sim = np.mean([H_random(n, k, SIGMA, TAU, s, m) for s in range(sets)])
        rows.append({"k": k, "N": n, "simulated": float(sim), "predicted": cv.predicted_H_iso(n, k, SIGMA, TAU)})
    strict = {"k": 8, "N": 10000, "tau": 0.1,
              "simulated": float(np.mean([H_random(10000, 8, SIGMA, 0.1, s, m) for s in range(sets)])),
              "predicted": cv.predicted_H_iso(10000, 8, SIGMA, 0.1)}
    return rows, strict


def h_vs_n(ns, sets=8, m=6000):
    rnd = [float(np.mean([H_random(n, 2, SIGMA, TAU, s, m) for s in range(sets)])) for n in ns]
    clu = [float(np.mean([H_cluster(n, s, m) for s in range(sets)])) for n in ns]
    floor = cv.structural_floor(centers2d(), SPREAD, SIGMA, TAU)
    return rnd, clu, floor


def fig_holes_2d(path, seed=0):
    style.apply()
    grid = np.linspace(-3.2, 3.2, 321)
    gx, gy = np.meshgrid(grid, grid)
    zg = torch.tensor(np.stack([gx.ravel(), gy.ravel()], 1))
    var = torch.full((2,), SIGMA ** 2)
    cases = [
        ("Finite-sample holes", 200, cv.random_means(200, 2, SIGMA, seed), "means spread like the prior"),
        ("Structural holes", 5000, cv.clustered_means(5000, centers2d(), SPREAD, seed), "means in three clusters"),
    ]
    cmap = LinearSegmentedColormap.from_list("cov", ["#ffffff", "#b9d6f7", style.BLUE, "#123f73"])
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6))
    out = {}
    for ax, (head, n, mu, desc) in zip(axes, cases):
        r = np.exp(cv.log_ratio(zg, mu, var).numpy()).reshape(gx.shape)
        h = cv.hole_fraction(cv.log_ratio(cv.sample_prior(20000, 2, 99), mu, var), TAU)
        out[head] = h
        im = ax.pcolormesh(gx, gy, np.clip(r, 0.01, 3), cmap=cmap, norm=LogNorm(0.01, 3), shading="auto", rasterized=True)
        ax.contour(gx, gy, r, levels=[TAU], colors=style.ORANGE, linewidths=2)
        show = mu[:200].numpy()
        ax.scatter(show[:, 0], show[:, 1], s=4, c="#222222", alpha=0.7, lw=0)
        for rad in (1, 2, 3):
            ax.add_patch(plt.Circle((0, 0), rad, fill=False, ls=(0, (3, 3)), lw=0.8, color="#555555"))
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_xlim(-3.2, 3.2)
        ax.set_ylim(-3.2, 3.2)
        ax.set_xlabel("z1")
        ax.set_ylabel("z2")
        style.title(ax, head, f"N = {n:,} training codes, {desc}\nHole fraction H = {h:.0%} of prior draws")
    fig.subplots_adjust(top=0.82, wspace=0.18, right=0.86)
    cax = fig.add_axes([0.88, 0.12, 0.018, 0.68])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([0.01, 0.1, 1])
    cb.set_ticklabels(["0.01", "0.1", "1"])
    cb.outline.set_visible(False)
    cb.set_label("coverage ratio r(z) = q_agg(z) / p(z)", color=style.MUTED)
    fig.text(0.125, -0.01, f"Orange line: hole boundary r(z) = {TAU}; pale areas outside it are holes.  Dots: encoder means "
             f"(up to 200 shown).  Dashed circles: prior radius 1, 2, 3.  Encoder sd {SIGMA}.", color=style.MUTED, fontsize=9.5)
    style.save(fig, path)
    return out


def fig_h_vs_n(path, ns, rnd, clu, floor):
    style.apply()
    fig, ax = plt.subplots(figsize=(10, 5.2))
    dense = np.logspace(np.log10(ns[0]), np.log10(ns[-1]), 80)
    ax.plot(dense, [cv.predicted_H_iso(n, 2, SIGMA, TAU) for n in dense], color=style.BLUE)
    ax.scatter(ns, rnd, color=style.BLUE, edgecolor="white", zorder=3, s=55)
    ax.plot(ns, clu, color=style.ORANGE)
    ax.scatter(ns, clu, color=style.ORANGE, edgecolor="white", zorder=3, s=55)
    ax.axhline(floor, color=style.ORANGE, ls="--", lw=1.6)
    ax.set_xscale("log")
    ax.set_ylim(0, 0.72)
    style.pct(ax)
    ax.set_xlabel("training-set size N (log scale)")
    ax.set_ylabel("hole fraction H")
    ax.text(1.02, floor, f"clustered means\nlevels off at {floor:.0%}", transform=ax.get_yaxis_transform(), va="center", color=style.TEXT)
    ax.text(1.02, rnd[-1] + 0.03, "means spread like the prior\nfalls toward 0", transform=ax.get_yaxis_transform(), va="center", color=style.TEXT)
    ax.text(0.35, 0.2, "line: prediction from N_eff\ndots: simulation", transform=ax.transAxes, color=style.MUTED, fontsize=10)
    style.title(ax, "More data closes finite-sample holes, not structural ones",
                f"k = 2, encoder sd {SIGMA}, cutoff {TAU}; simulated toy model, not a trained VAE")
    style.save(fig, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--figures", default="figures")
    a = p.parse_args()
    os.makedirs(a.results, exist_ok=True)
    os.makedirs(a.figures, exist_ok=True)
    ns = [30, 100, 300, 1000, 3000, 10000, 30000]
    rnd, clu, floor = h_vs_n(ns)
    fig_h_vs_n(os.path.join(a.figures, "fig2_H_vs_N.png"), ns, rnd, clu, floor)
    h2d = fig_holes_2d(os.path.join(a.figures, "fig1_holes_2d.png"))
    rows, strict = pred_table()
    res = {"h_vs_n": {"N": ns, "random": rnd, "clustered": clu, "floor": floor},
           "fig1": h2d, "pred_table": rows, "pred_strict": strict, "check_A": check_A()}
    with open(os.path.join(a.results, "toy.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
