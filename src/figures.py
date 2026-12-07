import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
SERIES = [BLUE, ORANGE, AQUA]


def apply():
    plt.rcParams.update({
        "figure.dpi": 100,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.size": 11,
        "axes.edgecolor": "#bbbbbb",
        "axes.labelcolor": MUTED,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlecolor": TEXT,
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
        "lines.linewidth": 2,
        "lines.markersize": 7,
    })


def title(ax, head, sub=None):
    ax.set_title(head, pad=10 + 15 * (sub.count("\n") + 1) if sub else 8)
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, color=MUTED, fontsize=10, va="bottom")


def pct(ax, axis="y"):
    from matplotlib.ticker import PercentFormatter
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(PercentFormatter(1.0, decimals=0))


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)


def load(kind):
    import glob
    import json
    rows = []
    for f in sorted(glob.glob(f"results/{kind}/*.json")):
        with open(f) as fh:
            rows.append(json.load(fh))
    return rows


def pick(rows, **kw):
    return [r for r in rows if all(abs(r.get(a, -1) - b) < 1e-9 for a, b in kw.items())]


def agg(rows, key, xs, xkey, **kw):
    import numpy as np
    m, lo, hi = [], [], []
    for x in xs:
        v = [get(r, key) for r in pick(rows, **{xkey: x}, **kw)]
        v = [a for a in v if a is not None]
        m.append(np.mean(v) if v else np.nan)
        lo.append(np.min(v) if v else np.nan)
        hi.append(np.max(v) if v else np.nan)
    return np.array(m), np.array(lo), np.array(hi)


def get(r, key):
    for part in key.split("/"):
        r = r.get(part) if isinstance(r, dict) else None
    return r


def line(ax, xs, rows, key, xkey, color, label, ls="-", marker="o", **kw):
    m, lo, hi = agg(rows, key, xs, xkey, **kw)
    ax.plot(xs, m, color=color, ls=ls, label=label)
    if marker:
        ax.scatter(xs, m, color=color, edgecolor="white", zorder=3, s=45)
    if ls in ("-", ":") and marker:
        ax.fill_between(xs, lo, hi, color=color, alpha=0.15, lw=0)
    return m


def coverage_map(ax, mu, var, lim=3.2, res=241, lw=1.8):
    import numpy as np
    import torch
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    from . import coverage as cv
    g = np.linspace(-lim, lim, res)
    gx, gy = np.meshgrid(g, g)
    r = np.exp(cv.log_ratio(torch.tensor(np.stack([gx.ravel(), gy.ravel()], 1)), mu, var).numpy()).reshape(gx.shape)
    cmap = LinearSegmentedColormap.from_list("cov", ["#ffffff", "#b9d6f7", BLUE, "#123f73"])
    im = ax.pcolormesh(gx, gy, np.clip(r, 0.01, 3), cmap=cmap, norm=LogNorm(0.01, 3), shading="auto", rasterized=True)
    ax.contour(gx, gy, r, levels=[0.5], colors=ORANGE, linewidths=lw)
    for rad in (1, 2, 3):
        ax.add_patch(plt.Circle((0, 0), rad, fill=False, ls=(0, (3, 3)), lw=0.7, color="#555555"))
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("z1")
    ax.set_ylabel("z2")
    return im


def fig_mnist(path):
    import numpy as np
    import torch
    from . import vae
    rows = load("mnist")
    fig = plt.figure(figsize=(17, 5.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.15, 1.15], wspace=0.32)
    ax = fig.add_subplot(gs[0])
    model = vae.VAE(784, 2)
    model.load_state_dict(torch.load("results/mnist/k2_n60000_b1_s0.pt", map_location="cpu"))
    model.eval()
    xtr, ytr = vae.mnist(True)
    x = xtr[torch.randperm(60000, generator=torch.Generator().manual_seed(0))]
    y = ytr[torch.randperm(60000, generator=torch.Generator().manual_seed(0))]
    mu, var = vae.encode(model, x)
    im = coverage_map(ax, mu, var, res=401, lw=0.9)
    show = torch.randperm(60000, generator=torch.Generator().manual_seed(1))[:1500]
    ax.scatter(mu[show, 0], mu[show, 1], s=1.5, c="#222222", alpha=0.5, lw=0)
    for d in range(10):
        c = mu[y == d].median(0).values
        ax.text(float(c[0]), float(c[1]), str(d), fontsize=10, fontweight="bold", color=TEXT, ha="center", va="center",
                bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec="none", alpha=0.85))
    r0 = pick(rows, k=2, N=60000, beta=1.0, seed=0)[0]
    style_sub = f"k = 2, N = 60,000, seed 0; H = {r0['H_0.5']:.0%} for this model\nnumbers: median code of each digit"
    title(ax, "MNIST codes leave gaps", style_sub)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_ticks([0.01, 0.1, 1])
    cb.set_ticklabels(["0.01", "0.1", "1"])
    cb.outline.set_visible(False)

    ax = fig.add_subplot(gs[1])
    ks = [2, 3, 4, 6, 8, 16, 32]
    line(ax, ks, rows, "H_0.5", "k", BLUE, "trained VAE", N=60000, beta=1.0)
    line(ax, ks, rows, "matched_random/H_0.5", "k", ORANGE, "random means, same encoder sd", ls="--", N=60000, beta=1.0)
    line(ax, ks, rows, "pred_gamma/H_0.5", "k", AQUA, "prediction from N_eff", ls=":", marker=None, N=60000, beta=1.0)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_ylim(-0.02, 1.04)
    pct(ax)
    ax.set_xlabel("latent dimension k")
    ax.set_ylabel("hole fraction H")
    ax.legend(loc="lower right", fontsize=9.5)
    title(ax, "Holes grow with latent dimension", "N = 60,000, beta = 1; band: range over 3 seeds")

    ax = fig.add_subplot(gs[2])
    ns = [500, 2000, 6000, 20000, 60000]
    for k, ls in [(2, "-"), (4, ":")]:
        m = line(ax, ns, rows, "H_0.5", "N", BLUE, "trained VAE" if k == 2 else None, ls=ls, k=k, beta=1.0)
        r = line(ax, ns, rows, "matched_random/H_0.5", "N", ORANGE, "random means, same encoder sd" if k == 2 else None, ls="--" if k == 2 else ":", k=k, beta=1.0)
        ax.text(ns[-1] * 1.15, m[-1], f"k = {k}", color=TEXT, va="center", fontsize=10)
        ax.text(ns[-1] * 1.15, r[-1], f"k = {k}", color=TEXT, va="center", fontsize=10)
    ax.set_xscale("log")
    ax.set_xlim(350, 110000)
    ax.set_ylim(-0.02, 1.04)
    pct(ax)
    ax.set_xlabel("training-set size N (log scale)")
    ax.set_ylabel("hole fraction H")
    ax.legend(loc="lower left", fontsize=9.5)
    title(ax, "More data does not close MNIST holes", "beta = 1; band: range over 3 seeds")
    save(fig, path)


def fig_synth(path):
    import numpy as np
    import torch
    from . import vae
    from .experiments import SYN_HIDDEN, SYN_SPREAD
    rows = load("synth")
    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.9], hspace=0.45, wspace=0.3)
    for i, sep in enumerate([0.0, 1.0, 3.0]):
        ax = fig.add_subplot(gs[0, i])
        model = vae.VAE(2, 2, SYN_HIDDEN, sigmoid=False)
        model.load_state_dict(torch.load(f"results/synth/sep{sep:g}_n10000_k2_b1_s0.pt", map_location="cpu"))
        model.eval()
        x, lab = vae.clusters(10000, sep, SYN_SPREAD, 0)
        mu, var = vae.encode(model, x)
        coverage_map(ax, mu, var)
        for c in range(3):
            pts = mu[lab == c][:150]
            ax.scatter(pts[:, 0], pts[:, 1], s=3, c="#222222", alpha=0.6, lw=0)
        r = pick(rows, sep=sep, N=10000, k=2, beta=1.0, seed=0)[0]
        title(ax, f"Cluster separation {sep:g}", f"trained VAE, N = 10,000; H = {r['H_0.5']:.0%}")
    seps = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
    ax = fig.add_subplot(gs[1, 0:2])
    line(ax, seps, rows, "H_0.5", "sep", BLUE, "hole fraction H (gaps in latent space)", N=10000, k=2, beta=1.0)
    line(ax, seps, rows, "off_data", "sep", ORANGE, "decoded prior draws that land off the data", N=10000, k=2, beta=1.0)
    ax.set_ylim(-0.02, 0.7)
    pct(ax)
    ax.set_xlabel(f"distance of cluster centers from origin (cluster sd {SYN_SPREAD})")
    ax.set_ylabel("share of prior draws")
    ax.legend(loc="upper left", fontsize=10)
    title(ax, "Separated data leaves holes", "3 clusters in 2-D, k = 2, N = 10,000; band: range over 3 seeds")
    ax = fig.add_subplot(gs[1, 2])
    ns = [100, 300, 1000, 3000, 10000, 30000]
    line(ax, ns, rows, "H_0.5", "N", BLUE, "trained VAE", sep=2.0, k=2, beta=1.0)
    line(ax, ns, rows, "matched_random/H_0.5", "N", ORANGE, "random means, same sd", ls="--", sep=2.0, k=2, beta=1.0)
    ax.set_xscale("log")
    ax.set_ylim(-0.02, 0.7)
    pct(ax)
    ax.set_xlabel("training-set size N (log scale)")
    ax.set_ylabel("hole fraction H")
    ax.legend(loc="upper right", fontsize=9.5)
    title(ax, "A floor that data cannot remove", "separation 2")
    save(fig, path)


def fig_confidence(path):
    import numpy as np
    rows = load("mnist")
    for r in rows:
        if (1 - r["H_0.5"]) * 20000 < 100:
            r["conf_out"] = None
        if r["H_0.5"] * 20000 < 100:
            r["conf_in"] = None
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw=dict(wspace=0.28))
    ax = axes[0]
    for k, c in [(2, BLUE), (3, ORANGE), (4, AQUA)]:
        lr, cf = [], []
        for s in (0, 1, 2):
            f = f"results/mnist/k{k}_n60000_b1_s{s}.npz"
            d = np.load(f)
            lr.append(d["logr"])
            cf.append(d["conf"])
        lr, cf = np.maximum(np.concatenate(lr) / np.log(10), -9.99), np.concatenate(cf)
        edges = np.arange(-10, 1.6, 0.5)
        mid, val = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (lr >= a) & (lr < b)
            if m.sum() >= 100:
                mid.append((a + b) / 2)
                val.append(cf[m].mean())
        ax.plot(mid, val, color=c, label=f"k = {k}")
        ax.scatter(mid, val, color=c, edgecolor="white", s=35, zorder=3)
    ax.axvline(np.log10(0.5), color=MUTED, ls=":", lw=1.2)
    ax.text(np.log10(0.5) - 0.15, 0.95, "hole boundary", color=MUTED, fontsize=9, ha="right", transform=ax.get_xaxis_transform())
    ax.set_xlabel("log10 coverage ratio r(z) at the prior draw")
    ax.set_ylabel("classifier confidence on decoded image")
    ax.legend(loc="upper left", fontsize=10)
    title(ax, "Decoded quality falls with coverage", "MNIST, N = 60,000, beta = 1; 3 seeds pooled")
    ax = axes[1]
    ks = [2, 3, 4, 6, 8, 16, 32]
    line(ax, ks, rows, "conf_data", "k", BLUE, "decoded training codes", N=60000, beta=1.0)
    line(ax, ks, rows, "conf_out", "k", AQUA, "decoded prior draws outside holes", N=60000, beta=1.0)
    line(ax, ks, rows, "conf_in", "k", ORANGE, "decoded prior draws inside holes", N=60000, beta=1.0)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("latent dimension k")
    ax.set_ylabel("mean classifier confidence")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.6), fontsize=9.5)
    title(ax, "Prior draws inside holes decode worst", "groups with at least 100 of 20,000 draws")
    save(fig, path)


def beta_axis(ax, bs):
    ax.set_xscale("log", base=2)
    ax.set_xticks(bs)
    ax.set_xticklabels([f"{b:g}" for b in bs])
    ax.minorticks_off()
    ax.set_xlabel("KL weight beta")


def fig_beta(path):
    rows = load("mnist")
    bs = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw=dict(wspace=0.3))
    ax = axes[0]
    line(ax, bs, rows, "mi", "beta", BLUE, "I(x; z)", k=8, N=60000)
    line(ax, bs, rows, "kl_q_p", "beta", ORANGE, "KL(q_agg || p)", k=8, N=60000)
    beta_axis(ax, bs)
    ax.set_ylabel("nats")
    ax.legend(fontsize=10)
    title(ax, "What the objective penalizes", "the two parts of the averaged KL term")
    ax = axes[1]
    line(ax, bs, rows, "kl_p_q", "beta", AQUA, "KL(p || q_agg)", k=8, N=60000)
    beta_axis(ax, bs)
    ax.set_yscale("log")
    ax.set_ylabel("nats (log scale)")
    title(ax, "The hole-detecting direction", "not part of the objective")
    ax = axes[2]
    line(ax, bs, rows, "H_0.5", "beta", BLUE, "trained VAE", k=8, N=60000)
    line(ax, bs, rows, "matched_random/H_0.5", "beta", ORANGE, "random means, same sd", ls="--", k=8, N=60000)
    beta_axis(ax, bs)
    ax.set_ylim(-0.02, 1.04)
    pct(ax)
    ax.set_ylabel("hole fraction H")
    ax.legend(loc="lower left", fontsize=10)
    title(ax, "Hole fraction", "MNIST, k = 8, N = 60,000; band: 3 seeds")
    save(fig, path)


def summary():
    import json
    import numpy as np
    out = {}
    for kind in ("mnist", "synth"):
        rows = load(kind)
        keys = ("k", "N", "beta", "sep")
        groups = {}
        for r in rows:
            g = tuple((a, r[a]) for a in keys if a in r)
            groups.setdefault(g, []).append(r)
        res = []
        for g, rs in sorted(groups.items()):
            d = dict(g)
            d["seeds"] = len(rs)
            for key in ("H_0.5", "H_0.1", "matched_random/H_0.5", "pred_gamma/H_0.5", "kl_p_q", "kl_q_p", "mi", "avg_kl", "rec",
                        "active", "conf_in", "conf_out", "conf_data", "off_data", "off_in", "off_out",
                        "heldout/H_0.5_train", "heldout/H_0.5_held", "heldout/corr_logr"):
                v = [get(r, key) for r in rs if get(r, key) is not None]
                if v:
                    d[key] = round(float(np.mean(v)), 4)
            d["sigma_j"] = [round(float(s), 3) for s in np.mean([r["sigma_j"] for r in rs], 0)]
            res.append(d)
        out[kind] = res
    with open("results/summary.json", "w") as f:
        json.dump(out, f, indent=1)
    return out


def main():
    import os
    apply()
    os.makedirs("figures", exist_ok=True)
    fig_mnist("figures/fig3_mnist.png")
    fig_synth("figures/fig4_synthetic.png")
    fig_confidence("figures/fig5_confidence.png")
    fig_beta("figures/fig6_beta.png")
    summary()


if __name__ == "__main__":
    main()
