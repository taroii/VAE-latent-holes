# Coverage ratio r(z) = q_agg(z) / p(z), hole fractions, and the closed forms of the paper.
import math

import numpy as np
import torch
from scipy import special, stats

LOG2PI = math.log(2 * math.pi)


def as_tensor(a):
    if isinstance(a, torch.Tensor):
        return a.detach().to("cpu", torch.float64)
    return torch.as_tensor(np.asarray(a), dtype=torch.float64)


def log_prior(z):
    z = as_tensor(z)
    return -0.5 * (z.shape[1] * LOG2PI + (z ** 2).sum(1))


# log q_agg(z) for a mixture of N diagonal Gaussians; the quadratic is expanded so each chunk is two matrix products.
def log_qagg(z, mu, var, chunk=512):
    z, mu, var = as_tensor(z), as_tensor(mu), as_tensor(var)
    n, k = mu.shape
    if var.dim() == 1:
        var = var.expand(n, k)
    inv = 1.0 / var
    a = (mu * inv).T.contiguous()
    b = inv.T.contiguous()
    c = -0.5 * (k * LOG2PI + torch.log(var).sum(1) + (mu ** 2 * inv).sum(1))
    out = torch.empty(z.shape[0], dtype=torch.float64)
    for s in range(0, z.shape[0], chunk):
        zc = z[s:s + chunk]
        logk = c + zc @ a - 0.5 * (zc ** 2) @ b
        out[s:s + chunk] = torch.logsumexp(logk, 1) - math.log(n)
    return out


def log_ratio(z, mu, var):
    return log_qagg(z, mu, var) - log_prior(z)


# log r on a square grid, for the two-dimensional maps.
def ratio_map(mu, var, lim=3.2, res=241):
    g = np.linspace(-lim, lim, res)
    gx, gy = np.meshgrid(g, g)
    return log_ratio(np.stack([gx.ravel(), gy.ravel()], 1), mu, var).reshape(res, res).numpy().astype(np.float32)


def sample_prior(m, k, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(m, k, generator=g, dtype=torch.float64)


def sample_qagg(m, mu, var, seed):
    mu, var = as_tensor(mu), as_tensor(var)
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, mu.shape[0], (m,), generator=g)
    sd = var.sqrt() if var.dim() == 2 else var.sqrt().expand_as(mu)
    eps = torch.randn(m, mu.shape[1], generator=g, dtype=torch.float64)
    return mu[idx] + sd[idx] * eps


# Share of draws with r(z) < tau.
def hole_fraction(logr, tau):
    return float((as_tensor(logr) < math.log(tau)).double().mean())


# Average over inputs of KL(q(z|x) || p).
def mean_kl_to_prior(mu, var):
    mu, var = as_tensor(mu), as_tensor(var)
    return float((0.5 * (mu ** 2 + var - 1 - torch.log(var))).sum(1).mean())


# H and KL(p || q_agg) from prior draws, KL(q_agg || p) from q_agg draws, and I(x; z) as their ELBO-surgery difference.
def coverage_stats(mu, var, tau, m_prior=20000, m_agg=20000, seed=0):
    mu = as_tensor(mu)
    k = mu.shape[1]
    zp = sample_prior(m_prior, k, seed)
    logr_p = log_ratio(zp, mu, var)
    zq = sample_qagg(m_agg, mu, var, seed + 1)
    logr_q = log_ratio(zq, mu, var)
    avg_kl = mean_kl_to_prior(mu, var)
    kl_qp = float(logr_q.mean())
    out = {"H": hole_fraction(logr_p, tau), "kl_p_q": float(-logr_p.mean()), "kl_q_p": kl_qp, "mi": avg_kl - kl_qp}
    return out, zp, logr_p


# Proposition 1: log of N / N_eff(z) in Setting A with per-coordinate variances sig2.
def log_n_over_neff(z, sig2):
    z = np.asarray(z, dtype=np.float64)
    sig2 = np.asarray(sig2, dtype=np.float64)
    return (-0.5 * np.log(sig2 * (2 - sig2)) + z ** 2 * (1 - sig2) / (2 - sig2)).sum(1)


# Isotropic case: it depends on z only through |z|^2, so it is evaluated on chi-square quantiles.
def log_n_over_neff_iso(k, sigma, grid):
    u = stats.chi2.ppf((np.arange(grid) + 0.5) / grid, k)
    s2 = sigma ** 2
    return -0.5 * k * np.log(s2 * (2 - s2)) + u * (1 - s2) / (2 - s2)


# Eq. (5): r(z) as a gamma variable with mean 1 and shape N / (a - 1), where a = N / N_eff(z).
def gamma_hole_prob(n_train, log_a, tau):
    am1 = np.expm1(np.asarray(log_a, dtype=np.float64))
    with np.errstate(divide="ignore", over="ignore"):
        n = np.where(am1 > 0, n_train / np.maximum(am1, 1e-300), np.inf)
    p = np.zeros_like(n)
    fin = np.isfinite(n)
    p[fin] = special.gammainc(n[fin], tau * n[fin])
    return p


# Eq. (5) averaged over the prior.
def eq5_iso(n_train, k, sigma, tau, grid=20000):
    return float(gamma_hole_prob(n_train, log_n_over_neff_iso(k, sigma, grid), tau).mean())


def eq5_diag(n_train, sig2, tau, m=20000, seed=0):
    sig2 = np.clip(np.asarray(sig2, dtype=np.float64), 1e-8, 1.0)
    z = np.random.default_rng(seed).standard_normal((m, len(sig2)))
    return float(gamma_hole_prob(n_train, log_n_over_neff(z, sig2), tau).mean())


# Appendix B bound on H.
def chebyshev_bound(n_train, k, sigma, tau, grid=20000):
    inv_neff = np.exp(log_n_over_neff_iso(k, sigma, grid)) / n_train
    return float(np.minimum(1.0, inv_neff / (1 - tau) ** 2).mean())


# Setting A: means drawn from N(0, 1 - sigma^2), so q_agg matches the prior in expectation.
def setting_a_means(n, k, sigma, seed):
    g = torch.Generator().manual_seed(seed)
    sd = torch.sqrt(torch.clamp(1 - as_tensor(sigma) ** 2, min=0.0))
    return torch.randn(n, k, generator=g, dtype=torch.float64) * sd


# c centers equally spaced on a circle.
def cluster_centers(radius, c=3):
    ang = np.pi / 2 + 2 * np.pi * np.arange(c) / c
    return np.stack([radius * np.cos(ang), radius * np.sin(ang)], 1)


# Setting B: means drawn from the cluster mixture.
def setting_b_means(n, centers, spread, seed):
    g = torch.Generator().manual_seed(seed)
    centers = as_tensor(centers)
    idx = torch.randint(0, centers.shape[0], (n,), generator=g)
    return centers[idx] + spread * torch.randn(n, centers.shape[1], generator=g, dtype=torch.float64)


# Proposition 2: r_inf(z) and the variance V(z) of one kernel term.
def prop2_moments(z, centers, spread, sigma):
    z = np.asarray(z, dtype=np.float64)
    k = len(z)

    def g(v):
        v = spread ** 2 + v
        return np.mean((2 * np.pi * v) ** (-k / 2) * np.exp(-((z - centers) ** 2).sum(1) / (2 * v)))

    p = (2 * np.pi) ** (-k / 2) * np.exp(-(z ** 2).sum() / 2)
    r_inf = g(sigma ** 2) / p
    return float(r_inf), float(g(sigma ** 2 / 2) / ((4 * np.pi * sigma ** 2) ** (k / 2) * p ** 2) - r_inf ** 2)


# Eq. (8): hole fraction of the N -> infinity limit of Setting B.
def structural_limit(z, centers, spread, sigma, tau):
    v = torch.full((centers.shape[1],), spread ** 2 + sigma ** 2, dtype=torch.float64)
    return hole_fraction(log_ratio(z, centers, v), tau)
