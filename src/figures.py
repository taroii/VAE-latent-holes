# Draws Figures 2 to 7 and writes results/summary.json and results/paper_numbers.md from the per-run files.
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

RESULTS = "results"
FIGURES = "figures"
TAU = 0.5
M_PRIOR = 20000
MIN_DRAWS = 100
WIDTH = 8.5
FONT = 14
LIM = 3.2

INK = "#191919"
MUTED = "#555555"
GRID = "#e7e7e7"
BLUE = "#257de0"
ORANGE = "#f47230"
GRAY = "#8a8a8a"
K_SHADES = {2: "#84b9f3", 3: BLUE, 4: "#0e3d7e"}
CMAP = LinearSegmentedColormap.from_list("cov", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])

# Runs are grouped by GROUP and the MEAN fields are averaged over seeds.
GROUP = ("k", "N", "beta", "sep")
MEAN = ("H", "setting_a_reference", "eq5", "excess", "kl_q_p", "kl_p_q", "mi", "rec", "active", "sigma_mean",
        "conf_in", "conf_out", "conf_data", "off_data", "off_in", "off_out",
        "heldout_H_train", "heldout_H_held", "heldout_corr")


def apply():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": FONT,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
        "text.color": INK,
        "axes.edgecolor": "#c2c2c2",
        "axes.labelcolor": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
        "lines.linewidth": 1.8,
    })


def save(fig, name):
    os.makedirs(FIGURES, exist_ok=True)
    fig.savefig(os.path.join(FIGURES, name))
    plt.close(fig)


# One flat row per run, with derived quantities. Confidences over fewer than MIN_DRAWS draws are dropped.
def flat(r):
    h, ref, eq5, sig = r["H"], r["setting_a_reference"], r["eq5"], r["sigma_j"]
    out = {a: r[a] for a in ("k", "N", "beta", "seed", "kl_q_p", "kl_p_q", "mi", "rec", "active")}
    out.update(H=h, setting_a_reference=ref, eq5=eq5, excess=h - ref, gap=abs(ref - eq5),
               outside=round((1 - h) * M_PRIOR), sigma_mean=float(np.mean(sig)), sigma_min=min(sig), sigma_max=max(sig))
    if "sep" in r:
        out.update({a: r[a] for a in ("sep", "off_data", "off_in", "off_out")})
    else:
        out.update(heldout_H_train=r["heldout"]["H_train"], heldout_H_held=r["heldout"]["H_held"],
                   heldout_corr=r["heldout"]["corr_logr"], conf_data=r["conf_data"],
                   conf_in=r["conf_in"] if M_PRIOR - out["outside"] >= MIN_DRAWS else None,
                   conf_out=r["conf_out"] if out["outside"] >= MIN_DRAWS else None)
    return out


def load(kind):
    rows = []
    for f in sorted(glob.glob(os.path.join(RESULTS, kind, "*.json"))):
        with open(f) as fh:
            rows.append(flat(json.load(fh)))
    return rows


# Rows matching every key=value given.
def pick(rows, **where):
    return [r for r in rows if all(abs(r[a] - b) < 1e-9 for a, b in where.items())]


# Mean over seeds against xkey, with a band from the smallest to the largest seed.
def line(ax, rows, xkey, key, color, label=None, ls="-", marker="o", **where):
    sel = pick(rows, **where)
    xs = sorted({r[xkey] for r in sel})
    vals = [[r[key] for r in sel if r[xkey] == x and r.get(key) is not None] for x in xs]
    xs, vals = zip(*[(x, v) for x, v in zip(xs, vals) if v])
    mean = [np.mean(v) for v in vals]
    ax.plot(xs, mean, color=color, ls=ls, marker=marker, ms=6, mec="white", mew=1, label=label)
    ax.fill_between(xs, [min(v) for v in vals], [max(v) for v in vals], color=color, alpha=0.15, lw=0)
    return xs, mean


def percent_axis(ax):
    ax.set_ylim(-0.03, 1.03)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def log2_axis(ax, xs, label):
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{x:g}" for x in xs])
    ax.minorticks_off()
    ax.set_xlabel(label)


def panel_labels(axes):
    for ax, letter in zip(axes, "abcdefgh"):
        ax.set_title(f"({letter})", loc="left", fontweight="bold", fontsize=FONT)


# Map of log10 r(z) with the hole boundary r = TAU in orange.
def coverage_map(ax, log_r, lim=LIM, lw=1.5):
    g = np.linspace(-lim, lim, log_r.shape[0])
    log10_r = log_r / np.log(10)
    im = ax.pcolormesh(g, g, np.clip(log10_r, -2, 0.5), cmap=CMAP, vmin=-2, vmax=0.5, shading="auto", rasterized=True)
    ax.contour(g, g, log10_r, levels=[np.log10(TAU)], colors=[ORANGE], linewidths=lw, linestyles="solid")
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xticks([-2, 0, 2])
    ax.set_yticks([-2, 0, 2])
    ax.set_xlabel("$z_1$")
    ax.set_ylabel("$z_2$", labelpad=-2)
    return im


def ratio_colorbar(fig, im, **where):
    cb = fig.colorbar(im, ticks=[-2, -1, 0], **where)
    cb.ax.set_yticklabels(["0.01", "0.1", "1"])
    cb.outline.set_visible(False)
    cb.ax.set_title("$r(z)$", fontsize=plt.rcParams["font.size"] - 1, color=MUTED, pad=5)


def fig_trained(mnist, synth, name):
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.4), sharey=True, layout="constrained")
    ax = axes[0]
    ks, _ = line(ax, mnist, "k", "H", BLUE, "trained VAE", N=60000, beta=1.0)
    line(ax, mnist, "k", "setting_a_reference", ORANGE, "Setting A reference", N=60000, beta=1.0)
    line(ax, mnist, "k", "eq5", GRAY, "Eq. (5)", ls="--", marker=None, N=60000, beta=1.0)
    log2_axis(ax, ks, "latent dimension k")
    ax.set_ylabel("hole fraction H")
    percent_axis(ax)
    ax = axes[1]
    for k, ls in ((2, "-"), (4, "--")):
        for key, color in (("H", BLUE), ("setting_a_reference", ORANGE)):
            ns, mean = line(ax, mnist, "N", key, color, ls=ls, k=k, beta=1.0)
            ax.text(ns[-1] * 1.25, mean[-1], f"k = {k}", va="center", fontsize=FONT - 2)
    ax.set_xscale("log")
    ax.set_xlim(350, 5e5)
    ax.set_xlabel("training-set size N")
    ax = axes[2]
    line(ax, synth, "N", "H", BLUE, sep=2.0)
    line(ax, synth, "N", "setting_a_reference", ORANGE, sep=2.0)
    ax.set_xscale("log")
    ax.set_xlabel("training-set size N")
    panel_labels(axes)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    save(fig, name)


def fig_separation(synth, name, seps=(0, 2, 3)):
    fig = plt.figure(figsize=(WIDTH, 6.6), layout="constrained")
    gs = fig.add_gridspec(2, 6)
    top = [fig.add_subplot(gs[0, 2 * i:2 * i + 2]) for i in range(3)]
    for ax, sep in zip(top, seps):
        im = coverage_map(ax, np.load(os.path.join(RESULTS, "synth", f"sep{sep:g}_n10000_k2_b1_s0.npz"))["map"])
    ratio_colorbar(fig, im, ax=top, shrink=0.75, pad=0.02)
    ax = fig.add_subplot(gs[1, 0:3])
    line(ax, synth, "sep", "H", BLUE, "trained VAE", N=10000)
    line(ax, synth, "sep", "setting_a_reference", ORANGE, "Setting A reference", N=10000)
    ax.set_xlabel("separation")
    ax.set_ylabel("hole fraction H")
    percent_axis(ax)
    ax.legend(loc="upper left")
    ax2 = fig.add_subplot(gs[1, 3:6])
    line(ax2, synth, "sep", "off_data", BLUE, N=10000)
    ax2.set_xlabel("separation")
    ax2.set_ylabel("decoded draws off the data")
    percent_axis(ax2)
    panel_labels(top + [ax, ax2])
    save(fig, name)


def fig_confidence(mnist, name):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.6), layout="constrained")
    ax = axes[0]
    # Mean confidence in bins of log10 r, pooled over seeds.
    edges = np.arange(-10, 1.6, 0.5)
    for k, color in K_SHADES.items():
        runs = [np.load(os.path.join(RESULTS, "mnist", f"k{k}_n60000_b1_s{s}.npz")) for s in (0, 1, 2)]
        log10_r = np.maximum(np.concatenate([d["logr"] for d in runs]) / np.log(10), -9.99)
        conf = np.concatenate([d["conf"] for d in runs])
        which = np.digitize(log10_r, edges) - 1
        keep = [b for b in range(len(edges) - 1) if (which == b).sum() >= MIN_DRAWS]
        ax.plot([edges[b] + 0.25 for b in keep], [conf[which == b].mean() for b in keep],
                color=color, marker="o", ms=5, mec="white", mew=1, label=f"k = {k}")
    ax.set_xlabel("$\\log_{10}\\, r(z)$")
    ax.set_ylabel("classifier confidence")
    ax.legend(loc="upper left")
    ax = axes[1]
    ks, _ = line(ax, mnist, "k", "conf_in", BLUE, "inside holes", N=60000, beta=1.0)
    line(ax, mnist, "k", "conf_out", BLUE, "outside holes", ls="--", marker="s", N=60000, beta=1.0)
    line(ax, mnist, "k", "conf_data", GRAY, "decoded training codes", ls=":", marker="^", N=60000, beta=1.0)
    log2_axis(ax, ks, "latent dimension k")
    ax.set_ylabel("classifier confidence")
    ax.legend(loc="center right", fontsize=FONT - 2)
    panel_labels(axes)
    save(fig, name)


def fig_beta(mnist, k, name):
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.4), layout="constrained")
    ax = axes[0]
    bs, _ = line(ax, mnist, "beta", "mi", BLUE, "$I(x; z)$", k=k, N=60000)
    line(ax, mnist, "beta", "kl_q_p", BLUE, "KL$(q_{\\mathrm{agg}}\\,\\|\\,p)$", ls="--", marker="s", k=k, N=60000)
    ax.set_ylabel("nats")
    ax.legend(fontsize=FONT - 2)
    ax = axes[1]
    line(ax, mnist, "beta", "kl_p_q", BLUE, k=k, N=60000)
    ax.set_yscale("log")
    ax.set_ylabel("KL$(p\\,\\|\\,q_{\\mathrm{agg}})$, nats")
    ax = axes[2]
    line(ax, mnist, "beta", "H", BLUE, "trained VAE", k=k, N=60000)
    line(ax, mnist, "beta", "setting_a_reference", ORANGE, "Setting A reference", k=k, N=60000)
    ax.set_ylabel("hole fraction H")
    percent_axis(ax)
    for ax in axes:
        log2_axis(ax, bs, "β")
    panel_labels(axes)
    fig.legend(*axes[2].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    save(fig, name)


def fig_mnist_map(name):
    d = np.load(os.path.join(RESULTS, "mnist", "k2_n60000_b1_s0.npz"))
    fig, ax = plt.subplots(figsize=(WIDTH / 2, WIDTH / 2), layout="constrained")
    im = coverage_map(ax, d["map"], lw=0.7)
    for digit, (x, y) in enumerate(d["digit_medians"]):
        ax.text(x, y, str(digit), fontsize=FONT - 3, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec="none", alpha=0.85))
    ratio_colorbar(fig, im, ax=ax, shrink=0.75, pad=0.02)
    save(fig, name)


# Seed averages for every configuration, plus the extremes over seeds that the paper quotes.
def summary(mnist, synth):
    out = {}
    for kind, rows in (("mnist", mnist), ("synth", synth)):
        groups = {}
        for r in rows:
            groups.setdefault(tuple(r[a] for a in GROUP if a in r), []).append(r)
        out[kind] = []
        for _, g in sorted(groups.items()):
            d = {a: g[0][a] for a in GROUP if a in g[0]}
            d["seeds"] = len(g)
            for key in MEAN:
                v = [r[key] for r in g if r.get(key) is not None]
                if v:
                    d[key] = round(float(np.mean(v)), 4)
            d.update(sigma_min=round(min(r["sigma_min"] for r in g), 4), sigma_max=round(max(r["sigma_max"] for r in g), 4),
                     outside_min=min(r["outside"] for r in g), outside_max=max(r["outside"] for r in g),
                     mi_max=round(max(r["mi"] for r in g), 4), gap_max=round(max(r["gap"] for r in g), 4),
                     excess_min=round(min(r["excess"] for r in g), 5))
            out[kind].append(d)
    with open(os.path.join(RESULTS, "summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


# Markdown helpers for paper_numbers.md.
def pc(x, d=1):
    return "–" if x is None else f"{100 * x:.{d}f}%"


def num(x, d=1):
    return "–" if x is None else f"{x:.{d}f}"


def span(values, fmt=pc, **kw):
    return f"{fmt(min(values), **kw)} to {fmt(max(values), **kw)}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def claims(rows):
    return table(["Quantity", "Paper says", "Repo says", "Differs"],
                 [[q, paper, repo, "" if ok else "**DIFFERS**"] for q, paper, repo, ok in rows])


# True when every value, scaled and rounded to d decimals, equals the number printed in the paper.
def rounds(values, paper, scale=100, d=0):
    return all(round(scale * v, d) == p for v, p in zip(values, paper))


# True when every rounded value lies in the range printed in the paper.
def within(values, lo, hi, scale=100, d=0):
    return all(lo <= round(scale * v, d) <= hi for v in values)


# Each numbers_* function returns one section: the data table and the paper's claims checked against it.
def numbers_simulations(sim):
    f1, cal, ch = sim["figure1"], sim["calibration"], sim["chebyshev"]
    eq5 = {(r["k"], r["N"], r["tau"]): r for r in sim["eq5_table"]}
    diff = lambda k, n, tau=0.5: eq5[k, n, tau]["eq5"] - eq5[k, n, tau]["simulated"]
    low_k = [abs(diff(*key)) for key in eq5 if key[0] <= 4]
    strict = eq5[8, 10000, 0.1]
    b_gap = max(abs(h - f1["limit"]) for h in f1["setting_b"])
    excess = cal["setting_b"] - cal["setting_a"]
    rows = [
        ("Limit of Setting B, Eq. (8)", "62% (61.9%)", pc(f1["limit"]), rounds([f1["limit"]], [61.9], d=1)),
        ("Setting B simulated H over N = 30 … 30000", "within 3 points of the limit",
         f"{span(f1['setting_b'])}, at most {100 * b_gap:.1f} points from the limit", b_gap <= 0.03),
        ("Setting A, N = 10000, simulated H at k = 4 and k = 8", "3%, 57%",
         f"{pc(eq5[4, 10000, 0.5]['simulated'])}, {pc(eq5[8, 10000, 0.5]['simulated'])}",
         rounds([eq5[4, 10000, 0.5]["simulated"], eq5[8, 10000, 0.5]["simulated"]], [3, 57])),
        ("Eq. (5) minus simulation, k ≤ 4", "within 1 point", f"at most {100 * max(low_k):.1f} points", max(low_k) <= 0.01),
        ("Eq. (5) minus simulation, k = 8 (N = 1000, N = 10000)", "6 points high",
         f"{100 * diff(8, 1000):.1f}, {100 * diff(8, 10000):.1f} points", rounds([diff(8, 1000), diff(8, 10000)], [6, 6])),
        ("Eq. (5) against simulation at τ = 0.1, k = 8, N = 10000", "45% against 25%",
         f"{pc(strict['eq5'])} against {pc(strict['simulated'])}", rounds([strict["eq5"], strict["simulated"]], [45, 25])),
        (f"N = {cal['N']}, {cal['sets']} sets: H in Setting B, H in Setting A, excess, limit", "64.0%, 27.5%, 36.5 points, 61.9%",
         f"{pc(cal['setting_b'])}, {pc(cal['setting_a'])}, {100 * excess:.1f} points, {pc(f1['limit'])}",
         rounds([cal["setting_b"], cal["setting_a"], excess, f1["limit"]], [64.0, 27.5, 36.5, 61.9], d=1)),
        ("Chebyshev bound of Appendix B and simulated H (k = 2, σ = 0.3, N = 100)", "0.56 against 0.09",
         f"{ch['bound']:.2f} against {ch['simulated']:.2f}", rounds([ch["bound"], ch["simulated"]], [56, 9])),
    ]
    return ["## A. Simulations", claims(rows), "Table 1 (Eq. (5) against simulation, Setting A, σ = 0.3)",
            table(["k", "N", "τ", "H simulated", "H from Eq. (5)"],
                  [[r["k"], r["N"], r["tau"], pc(r["simulated"]), pc(r["eq5"])] for r in sim["eq5_table"]]),
            "Table 2 (check of Proposition 1)",
            table(["k", "σ", "z", "E[c₁²] simulated", "N / N_eff(z)"],
                  [[r["k"], r["sigma"], r["z"], num(r["second_moment_simulated"], 3), num(r["n_over_neff"], 3)] for r in sim["prop1"]]),
            "Table 3 (check of Proposition 2)",
            table(["σ", "z", "E[c₁] simulated", "r_∞(z)", "Var[c₁] simulated", "V(z)"],
                  [[r["sigma"], r["z"], f"{r['mean_simulated']:.4g}", f"{r['r_inf']:.4g}", f"{r['variance_simulated']:.4g}",
                    f"{r['variance_eq7']:.4g}"] for r in sim["prop2"]])]


def numbers_mnist_k(mnist):
    rows = pick(mnist, N=60000, beta=1.0)
    by_k = {r["k"]: r for r in rows}
    low, high = [by_k[k] for k in (2, 3, 4)], [r for r in rows if r["k"] >= 8]
    upto16 = [r for r in rows if r["k"] <= 16]
    saturated = [r[a] for r in rows if r["k"] >= 6 for a in ("H", "setting_a_reference", "eq5")]
    data = table(["k", "trained H", "Setting A reference", "Eq. (5)", "excess (points)", "mean σ_j", "min σ_j", "max σ_j",
                  "active coordinates", "confidence inside holes", "confidence outside holes",
                  "confidence on decoded training codes", "prior draws outside holes (of 20000, range over seeds)"],
                 [[r["k"], pc(r["H"]), pc(r["setting_a_reference"]), pc(r["eq5"]), num(100 * r["excess"]), num(r["sigma_mean"], 3),
                   num(r["sigma_min"], 3), num(r["sigma_max"], 3), num(r["active"]), num(r.get("conf_in"), 3),
                   num(r.get("conf_out"), 3), num(r["conf_data"], 3), f"{r['outside_min']} to {r['outside_max']}"] for r in rows])
    gap = max(r["gap_max"] for r in mnist)
    mi = max(r["mi_max"] for r in mnist)
    lowest = min(r["excess_min"] for r in mnist)
    checks = [
        ("Trained H at k = 2, 3, 4, 6", "41%, 68%, 91%, 99.6%", ", ".join(pc(by_k[k]["H"]) for k in (2, 3, 4, 6)),
         rounds([by_k[k]["H"] for k in (2, 3, 4)], [41, 68, 91]) and rounds([by_k[6]["H"]], [99.6], d=1)),
        ("Setting A reference at k = 2, 3, 4, 6", "3%, 38%, 81%, 99%",
         ", ".join(pc(by_k[k]["setting_a_reference"]) for k in (2, 3, 4, 6)),
         rounds([by_k[k]["setting_a_reference"] for k in (2, 3, 4, 6)], [3, 38, 81, 99])),
        ("Excess at k = 2 and k = 3", "38 and 30 points", f"{100 * by_k[2]['excess']:.1f} and {100 * by_k[3]['excess']:.1f} points",
         rounds([by_k[2]["excess"], by_k[3]["excess"]], [38, 30])),
        ("Mean σ_j at k = 2 and k = 8", "0.025 and 0.06", f"{by_k[2]['sigma_mean']:.3f} and {by_k[8]['sigma_mean']:.3f}",
         rounds([by_k[2]["sigma_mean"]], [0.025], 1, 3) and rounds([by_k[8]["sigma_mean"]], [0.06], 1, 2)),
        ("σ_j over coordinates and seeds, k ≤ 16", "between 0.02 and 0.22",
         f"{min(r['sigma_min'] for r in upto16):.3f} to {max(r['sigma_max'] for r in upto16):.3f}",
         within([r["sigma_min"] for r in upto16] + [r["sigma_max"] for r in upto16], 0.02, 0.22, 1, 2)),
        ("Active coordinates at k = 32", "about 20 of 32", num(by_k[32]["active"]), rounds([by_k[32]["active"]], [20], 1)),
        ("Confidence inside holes, k = 2, 3, 4", "0.84 to 0.88", span([r["conf_in"] for r in low], num, d=3),
         within([r["conf_in"] for r in low], 0.84, 0.88, 1, 2)),
        ("Confidence outside holes, k = 2, 3, 4", "0.95 to 0.97", span([r["conf_out"] for r in low], num, d=3),
         within([r["conf_out"] for r in low], 0.95, 0.97, 1, 2)),
        ("Trained H, reference and Eq. (5), k ≥ 6", "between 99% and 100%", span(saturated), within(saturated, 99, 100)),
        ("Prior draws outside holes, k ≥ 8", "at most 14 of 20000", f"at most {max(r['outside_max'] for r in high)}",
         max(r["outside_max"] for r in high) == 14),
        ("Confidence inside holes, k ≥ 8", "0.80", span([r["conf_in"] for r in high], num, d=3),
         within([r["conf_in"] for r in high], 0.80, 0.80, 1, 2)),
        ("Confidence on decoded training codes, k ≥ 8", "0.98", span([r["conf_data"] for r in high], num, d=3),
         within([r["conf_data"] for r in high], 0.98, 0.98, 1, 2)),
        ("Largest gap between simulated reference and Eq. (5), every MNIST run", "7.1 points", f"{100 * gap:.1f} points",
         rounds([gap], [7.1], d=1)),
        ("Largest mutual information estimate against log N", "11.02 against 11.00", f"{mi:.2f} against {np.log(60000):.2f}",
         rounds([mi], [11.02], 1, 2)),
        ("Smallest trained H minus reference over every MNIST run", "no trained VAE below its reference",
         f"{100 * lowest:.3f} points ({round(lowest * M_PRIOR)} prior draws)", lowest >= 0),
    ]
    return ["## B. MNIST against k (N = 60000, β = 1)", data, claims(checks)]


def numbers_mnist_n(mnist):
    rows = [r for k in (2, 4) for r in pick(mnist, k=k, beta=1.0)]
    k2 = pick(mnist, k=2, beta=1.0)
    big = [r for r in k2 if r["N"] >= 6000]
    data = table(["k", "N", "trained H", "Setting A reference", "excess (points)", "mean σ_j"],
                 [[r["k"], r["N"], pc(r["H"]), pc(r["setting_a_reference"]), num(100 * r["excess"]), num(r["sigma_mean"], 3)]
                  for r in rows])
    checks = [
        ("k = 2, trained H at N = 500 and N = 60000", "98% and 41%", f"{pc(k2[0]['H'])} and {pc(k2[-1]['H'])}",
         rounds([k2[0]["H"], k2[-1]["H"]], [98, 41])),
        ("k = 2, reference at N = 500 and N = 60000", "74% and 3%",
         f"{pc(k2[0]['setting_a_reference'])} and {pc(k2[-1]['setting_a_reference'])}",
         rounds([k2[0]["setting_a_reference"], k2[-1]["setting_a_reference"]], [74, 3])),
        ("k = 2, excess for every N ≥ 6000", "between 38 and 42 points",
         span([100 * r["excess"] for r in big], num) + " points", within([r["excess"] for r in big], 38, 42)),
        ("k = 2, mean σ_j at every N", "between 0.02 and 0.025", span([r["sigma_mean"] for r in k2], num, d=3),
         within([r["sigma_mean"] for r in k2], 0.02, 0.025, 1, 3)),
    ]
    return ["## C. MNIST against N (k = 2 and k = 4)", data, claims(checks)]


def numbers_synth(synth):
    by_n, by_sep = pick(synth, sep=2.0), pick(synth, N=10000)
    sep = {r["sep"]: r for r in by_sep}
    plateau = [r["H"] for r in by_n if r["N"] >= 1000]
    off = [r["off_data"] for r in by_sep]
    checks_n = [
        ("Trained H at N = 100", "34%", pc(by_n[0]["H"]), rounds([by_n[0]["H"]], [34])),
        ("Trained H for every N from 1000 to 30000", "between 24% and 25%", span(plateau), within(plateau, 24, 25)),
        ("Reference at N = 30000", "0.1%", pc(by_n[-1]["setting_a_reference"], 2),
         rounds([by_n[-1]["setting_a_reference"]], [0.1], d=1)),
    ]
    checks_sep = [
        ("Trained H at d = 0 and d = 3", "0.04% and 36%", f"{pc(sep[0]['H'], 2)} and {pc(sep[3]['H'])}",
         rounds([sep[0]["H"]], [0.04], d=2) and rounds([sep[3]["H"]], [36])),
        ("Share decoded off the data, d = 0 and d = 3", "0.5% and 24%", f"{pc(off[0])} and {pc(off[-1])}",
         rounds([off[0]], [0.5], d=1) and rounds([off[-1]], [24])),
        ("d = 2: off the data inside holes, outside holes", "61% against 0.2%",
         f"{pc(sep[2]['off_in'])} against {pc(sep[2]['off_out'])}",
         rounds([sep[2]["off_in"]], [61]) and rounds([sep[2]["off_out"]], [0.2], d=1)),
    ]
    return ["## D. Synthetic against N (d = 2)",
            table(["N", "trained H", "Setting A reference"], [[r["N"], pc(r["H"]), pc(r["setting_a_reference"], 2)] for r in by_n]),
            claims(checks_n),
            "## E. Synthetic against separation d (N = 10000)",
            table(["d", "trained H", "Setting A reference", "off the data", "off the data inside holes", "off the data outside holes"],
                  [[f"{r['sep']:g}", pc(r["H"], 2), pc(r["setting_a_reference"], 2), pc(r["off_data"]), pc(r.get("off_in")),
                    pc(r["off_out"])] for r in by_sep]),
            claims(checks_sep)]


def beta_table(rows):
    return table(["β", "KL(q_agg‖p)", "KL(p‖q_agg)", "mutual information", "trained H", "Setting A reference", "excess (points)",
                  "reconstruction loss", "mean σ_j", "active coordinates"],
                 [[f"{r['beta']:g}", num(r["kl_q_p"]), num(r["kl_p_q"]), num(r["mi"]), pc(r["H"]), pc(r["setting_a_reference"]),
                   num(100 * r["excess"]), num(r["rec"]), num(r["sigma_mean"], 3), num(r["active"])] for r in rows])


# Values at the two ends of the beta sweep.
def ends(b, key, fmt=num, **kw):
    return f"{fmt(b[0.5][key], **kw)} to {fmt(b[32][key], **kw)}"


def numbers_beta(mnist):
    rows, rows2 = pick(mnist, k=8, N=60000), pick(mnist, k=2, N=60000)
    b, b2 = {r["beta"]: r for r in rows}, {r["beta"]: r for r in rows2}
    low, high = [r for r in rows if r["beta"] <= 4], [r for r in rows if r["beta"] >= 8]
    mi_gap = max(abs(r["mi"] - 11.0) for r in rows if r["beta"] <= 8)
    both = lambda d, key: [d[0.5][key], d[32][key]]
    checks = [
        ("KL(q_agg‖p) at β = 0.5, 4, 32", "17.1, 6.5, 0.2", ", ".join(num(b[x]["kl_q_p"]) for x in (0.5, 4, 32)),
         rounds([b[x]["kl_q_p"] for x in (0.5, 4, 32)], [17.1, 6.5, 0.2], 1, 1)),
        ("KL(p‖q_agg) at β = 0.5, 1, 2, 4", "above 23 nats, 326 at β = 0.5", ", ".join(num(r["kl_p_q"]) for r in low),
         min(r["kl_p_q"] for r in low) > 23 and rounds([b[0.5]["kl_p_q"]], [326], 1)),
        ("Trained H for β ≤ 4", "between 97% and 100%", span([r["H"] for r in low]), within([r["H"] for r in low], 97, 100)),
        ("Trained H minus reference for β ≥ 8", "17 to 38 points", span([100 * r["excess"] for r in high], num) + " points",
         rounds([min(r["excess"] for r in high), max(r["excess"] for r in high)], [17, 38])),
        ("Reconstruction loss, β = 0.5 to 32", "118 to 320 nats", ends(b, "rec"), rounds(both(b, "rec"), [118, 320], 1)),
        ("Mutual information for β ≤ 8", "within 0.7 nats of 11.0", f"within {mi_gap:.2f} nats", round(mi_gap, 1) <= 0.7),
        ("Mutual information at β = 32", "5.2", num(b[32]["mi"]), rounds([b[32]["mi"]], [5.2], 1, 1)),
        ("Active coordinates (of 8) at β = 8, 16, 32", "collapse begins at β ≥ 16", ", ".join(num(b[x]["active"]) for x in (8, 16, 32)),
         b[8]["active"] == 8 and b[16]["active"] < 8),
    ]
    checks2 = [
        ("Trained H, β = 0.5 to 32", "50% to 12%", ends(b2, "H", pc), rounds(both(b2, "H"), [50, 12])),
        ("Setting A reference, β = 0.5 to 32", "4.2% to 0.1%", ends(b2, "setting_a_reference", pc),
         rounds(both(b2, "setting_a_reference"), [4.2, 0.1], d=1)),
        ("Mean σ_j, β = 0.5 to 32", "0.021 to 0.171", ends(b2, "sigma_mean", d=3), rounds(both(b2, "sigma_mean"), [0.021, 0.171], 1, 3)),
        ("Mutual information, β = 0.5 to 32", "9.0 to 3.9 nats", ends(b2, "mi"), rounds(both(b2, "mi"), [9.0, 3.9], 1, 1)),
        ("Reconstruction loss, β = 0.5 to 32", "319 to 385 nats", ends(b2, "rec"), rounds(both(b2, "rec"), [319, 385], 1)),
        ("KL(q_agg‖p), β = 0.5 to 32", "1.2 to 0.1 nats", ends(b2, "kl_q_p"), rounds(both(b2, "kl_q_p"), [1.2, 0.1], 1, 1)),
        ("KL(p‖q_agg), β = 0.5 to 32", "1.3 to 0.1 nats", ends(b2, "kl_p_q"), rounds(both(b2, "kl_p_q"), [1.3, 0.1], 1, 1)),
        ("β = 1: trained H and KL(q_agg‖p)", "41% and 0.7 nats", f"{pc(b2[1]['H'])} and {num(b2[1]['kl_q_p'])}",
         rounds([b2[1]["H"]], [41]) and rounds([b2[1]["kl_q_p"]], [0.7], 1, 1)),
    ]
    return ["## F. β sweeps (N = 60000)", "k = 8", beta_table(rows), claims(checks), "k = 2", beta_table(rows2), claims(checks2)]


def numbers_heldout(mnist):
    rows = pick(mnist, N=60000, beta=1.0)
    one = {r["k"]: r for r in rows}
    checks = [
        ("k = 2: H from training inputs against held-out inputs", "51% against 52%",
         f"{pc(one[2]['heldout_H_train'])} against {pc(one[2]['heldout_H_held'])}",
         rounds([one[2]["heldout_H_train"], one[2]["heldout_H_held"]], [51, 52])),
        ("Correlation of log r at k = 2 and k = 32", "0.47 and 0.94",
         f"{one[2]['heldout_corr']:.2f} and {one[32]['heldout_corr']:.2f}",
         rounds([one[2]["heldout_corr"], one[32]["heldout_corr"]], [0.47, 0.94], 1, 2)),
    ]
    data = table(["k", "H from 10000 training inputs", "H from 10000 held-out inputs", "correlation of log r"],
                 [[r["k"], pc(r["heldout_H_train"]), pc(r["heldout_H_held"]), num(r["heldout_corr"], 2)] for r in rows])
    return ["## G. Held-out check (MNIST, N = 60000, β = 1)", data, claims(checks)]


def paper_numbers():
    with open(os.path.join(RESULTS, "summary.json")) as f:
        s = json.load(f)
    with open(os.path.join(RESULTS, "simulations.json")) as f:
        sim = json.load(f)
    parts = ["# Numbers quoted in the paper",
             "Written by `python -m src.figures` from `results/summary.json` and `results/simulations.json`. "
             "Values are means over seeds. A row is marked DIFFERS when the repo value does not match the paper "
             "after rounding to the precision the paper uses."]
    parts += numbers_simulations(sim) + numbers_mnist_k(s["mnist"]) + numbers_mnist_n(s["mnist"]) + numbers_synth(s["synth"])
    parts += numbers_beta(s["mnist"]) + numbers_heldout(s["mnist"])
    text = "\n\n".join(parts) + "\n"
    with open(os.path.join(RESULTS, "paper_numbers.md"), "w") as f:
        f.write(text)
    return text.count("**DIFFERS**")


def main():
    apply()
    mnist, synth = load("mnist"), load("synth")
    fig_trained(mnist, synth, "fig2_trained.png")
    fig_separation(synth, "fig3_separation.png")
    fig_confidence(mnist, "fig4_confidence.png")
    fig_beta(mnist, 8, "fig5_beta.png")
    fig_mnist_map("fig6_mnist_map.png")
    fig_beta(mnist, 2, "fig7_beta_k2.png")
    summary(mnist, synth)
    print("rows that differ from the paper:", paper_numbers())


if __name__ == "__main__":
    main()
