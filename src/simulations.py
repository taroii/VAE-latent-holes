# Simulations of Settings A and B: Figure 1, Tables 1 to 3, and the numbers quoted with them.
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from . import coverage as cv
from . import figures as fg

RESULTS = "results"
SIGMA = 0.3
TAU = 0.5
RADIUS = 1.5
SPREAD = 0.3
CENTERS = cv.cluster_centers(RADIUS)
NS = [30, 100, 300, 1000, 3000, 10000, 30000]
FIG1_SEED = 7


# Hole fraction averaged over independent draws of the means.
def simulate_h(setting, n, k=2, tau=TAU, sets=12, m=3000):
    h = 0.0
    for seed in range(sets):
        if setting == "A":
            mu = cv.setting_a_means(n, k, SIGMA, seed)
        else:
            mu = cv.setting_b_means(n, CENTERS, SPREAD, seed)
        logr = cv.log_ratio(cv.sample_prior(m, k, 10_000 + seed), mu, torch.full((k,), SIGMA ** 2))
        h += cv.hole_fraction(logr, tau)
    return h / sets


# Everything here uses one numpy stream, so changing sets, m or NS changes every later draw.
def figure1_data(sets=8, m=6000, m_limit=400000):
    rng = np.random.default_rng(FIG1_SEED)
    var = torch.full((2,), SIGMA ** 2)
    means = {"A": lambda n: rng.normal(0, np.sqrt(1 - SIGMA ** 2), (n, 2)),
             "B": lambda n: CENTERS[rng.integers(0, len(CENTERS), n)] + rng.normal(0, SPREAD, (n, 2))}
    maps = {"A": cv.ratio_map(means["A"](200), var, fg.LIM, 240), "B": cv.ratio_map(means["B"](5000), var, fg.LIM, 240)}
    h = {"A": [], "B": []}
    for setting in "AB":
        for n in NS:
            total = 0.0
            for _ in range(sets):
                mu = means[setting](n)
                total += cv.hole_fraction(cv.log_ratio(rng.normal(size=(m, 2)), mu, var), TAU)
            h[setting].append(total / sets)
    limit = cv.structural_limit(rng.normal(size=(m_limit, 2)), CENTERS, SPREAD, SIGMA, TAU)
    data = {"N": NS, "setting_a": h["A"], "setting_b": h["B"], "eq5": [cv.eq5_iso(n, 2, SIGMA, TAU) for n in NS], "limit": limit}
    return data, maps


def figure1(data, maps, name):
    with plt.rc_context({"font.size": 11}):
        fig, axes = plt.subplots(1, 4, figsize=(9.0, 2.6), gridspec_kw={"width_ratios": [1, 1, 0.2, 1.22], "wspace": 0.34})
        axes[2].axis("off")
        for ax, setting in zip(axes, "AB"):
            im = fg.coverage_map(ax, maps[setting])
            ax.set_title(f"Setting {setting}", loc="left", fontsize=11)
        fg.ratio_colorbar(fig, im, cax=axes[1].inset_axes([1.04, 0.0, 0.04, 1.0]))
        ax = axes[3]
        n_fine = np.logspace(np.log10(NS[0]), np.log10(NS[-1]), 40)
        ax.plot(n_fine, [cv.eq5_iso(n, 2, SIGMA, TAU) for n in n_fine], color=fg.BLUE)
        ax.scatter(NS, data["setting_a"], s=30, color=fg.BLUE, edgecolor="white", linewidth=1.2, zorder=3, label="Setting A")
        ax.axhline(data["limit"], color=fg.ORANGE)
        ax.scatter(NS, data["setting_b"], s=30, color=fg.ORANGE, edgecolor="white", linewidth=1.2, zorder=3, label="Setting B")
        ax.set_xscale("log")
        ax.set_xlim(25, 32000)
        ax.set_ylim(0, 0.72)
        ax.set_xlabel("training-set size $N$")
        ax.set_ylabel("hole fraction")
        ax.yaxis.set_major_formatter(fg.PercentFormatter(1, decimals=0))
        ax.spines["left"].set_visible(False)
        ax.tick_params(length=0)
        ax.set_box_aspect(1 / 1.22)
        ax.legend(fontsize=10, loc="center right")
        fg.save(fig, name)


# Monte Carlo second moment of one kernel term against the closed form of Proposition 1.
def check_prop1(n_draws=4_000_000, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for k, s, z in [(1, 0.5, [0.7]), (2, 0.5, [0.5, 0.3]), (2, 0.3, [0.0, 0.0]), (3, 0.6, [1.0, -0.5, 0.2])]:
        z = np.array(z)
        mu = rng.standard_normal((n_draws, k)) * np.sqrt(1 - s ** 2)
        logk = -0.5 * (k * np.log(2 * np.pi * s ** 2) + ((z - mu) ** 2).sum(1) / s ** 2)
        logp = -0.5 * (k * np.log(2 * np.pi) + (z ** 2).sum())
        rows.append({"k": k, "sigma": s, "z": z.tolist(),
                     "second_moment_simulated": float(np.mean(np.exp(2 * (logk - logp)))),
                     "n_over_neff": float(np.exp(cv.log_n_over_neff(z[None], np.full(k, s ** 2))[0]))})
    return rows


# Monte Carlo mean and variance of one kernel term against Proposition 2.
def check_prop2(n_draws=4_000_000, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s, z in [(0.3, [0.0, 1.2]), (0.3, [0.0, 0.0]), (0.5, [1.0, -0.6])]:
        z = np.array(z)
        mu = CENTERS[rng.integers(0, len(CENTERS), n_draws)] + SPREAD * rng.normal(size=(n_draws, 2))
        c = np.exp(-((z - mu) ** 2).sum(1) / (2 * s * s) + (z ** 2).sum() / 2) / (s * s)
        r_inf, var = cv.prop2_moments(z, CENTERS, SPREAD, s)
        rows.append({"sigma": s, "z": z.tolist(), "mean_simulated": float(c.mean()), "r_inf": r_inf,
                     "variance_simulated": float(c.var()), "variance_eq7": var})
    return rows


# Table 1, plus one row at tau = 0.1.
def eq5_table():
    cases = [(k, n, TAU) for k, n in [(2, 100), (2, 1000), (4, 1000), (4, 10000), (8, 1000), (8, 10000)]] + [(8, 10000, 0.1)]
    return [{"k": k, "N": n, "tau": tau, "simulated": simulate_h("A", n, k, tau), "eq5": cv.eq5_iso(n, k, SIGMA, tau)}
            for k, n, tau in cases]


# Settings A and B at small N, where both have many holes.
def calibration(n=30, sets=400):
    return {"N": n, "sets": sets, "setting_a": simulate_h("A", n, sets=sets), "setting_b": simulate_h("B", n, sets=sets)}


def chebyshev(n=100, k=2):
    return {"k": k, "sigma": SIGMA, "N": n, "tau": TAU, "bound": cv.chebyshev_bound(n, k, SIGMA, TAU),
            "simulated": simulate_h("A", n, k)}


def main():
    fg.apply()
    os.makedirs(RESULTS, exist_ok=True)
    data, maps = figure1_data()
    figure1(data, maps, "fig1_settings.png")
    res = {"figure1": data, "prop1": check_prop1(), "prop2": check_prop2(), "eq5_table": eq5_table(),
           "calibration": calibration(), "chebyshev": chebyshev()}
    with open(os.path.join(RESULTS, "simulations.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
