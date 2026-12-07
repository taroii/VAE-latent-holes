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


def hole_fraction(logr, tau):
    return float((as_tensor(logr) < math.log(tau)).double().mean())


def mean_kl_to_prior(mu, var):
    mu, var = as_tensor(mu), as_tensor(var)
    return float((0.5 * (mu ** 2 + var - 1 - torch.log(var))).sum(1).mean())


def coverage_stats(mu, var, taus=(0.5, 0.1), m_prior=20000, m_agg=20000, seed=0):
    mu = as_tensor(mu)
    k = mu.shape[1]
    zp = sample_prior(m_prior, k, seed)
    logr_p = log_ratio(zp, mu, var)
    zq = sample_qagg(m_agg, mu, var, seed + 1)
    logr_q = log_ratio(zq, mu, var)
    avg_kl = mean_kl_to_prior(mu, var)
    kl_qp = float(logr_q.mean())
    out = {
        "kl_p_q": float(-logr_p.mean()),
        "kl_q_p": kl_qp,
        "avg_kl": avg_kl,
        "mi": avg_kl - kl_qp,
        "log_n": math.log(mu.shape[0]),
    }
    for t in taus:
        out[f"H_{t}"] = hole_fraction(logr_p, t)
    return out, zp, logr_p


def log_A_diag(z, sig2):
    z = np.asarray(z, dtype=np.float64)
    sig2 = np.asarray(sig2, dtype=np.float64)
    return (-0.5 * np.log(sig2 * (2 - sig2)) + z ** 2 * (1 - sig2) / (2 - sig2)).sum(1)


def gamma_hole_prob(n_train, logA, tau):
    am1 = np.expm1(np.asarray(logA, dtype=np.float64))
    with np.errstate(divide="ignore", over="ignore"):
        n = np.where(am1 > 0, n_train / np.maximum(am1, 1e-300), np.inf)
    p = np.zeros_like(n)
    fin = np.isfinite(n)
    p[fin] = special.gammainc(n[fin], tau * n[fin])
    return p


def predicted_H_iso(n_train, k, sigma, tau, grid=20000):
    s = stats.chi2.ppf((np.arange(grid) + 0.5) / grid, k)
    s2 = sigma ** 2
    logA = -0.5 * k * np.log(s2 * (2 - s2)) + s * (1 - s2) / (2 - s2)
    return float(gamma_hole_prob(n_train, logA, tau).mean())


def predicted_H_diag(n_train, sig2, tau, m=20000, seed=0):
    sig2 = np.clip(np.asarray(sig2, dtype=np.float64), 1e-8, 1.0)
    z = np.random.default_rng(seed).standard_normal((m, len(sig2)))
    return float(gamma_hole_prob(n_train, log_A_diag(z, sig2), tau).mean())


def A_iso(z, sigma):
    z = np.atleast_1d(np.asarray(z, dtype=np.float64))
    return float(np.exp(log_A_diag(z[None], np.full(len(z), sigma ** 2))[0]))


def random_means(n, k, sigma, seed):
    g = torch.Generator().manual_seed(seed)
    sd = torch.sqrt(torch.clamp(1 - as_tensor(sigma) ** 2, min=0.0))
    return torch.randn(n, k, generator=g, dtype=torch.float64) * sd


def cluster_centers(c, k, radius):
    ang = np.pi / 2 + 2 * np.pi * np.arange(c) / c
    m = np.zeros((c, k))
    m[:, 0] = radius * np.cos(ang)
    m[:, 1] = radius * np.sin(ang)
    return m


def clustered_means(n, centers, spread, seed):
    g = torch.Generator().manual_seed(seed)
    centers = as_tensor(centers)
    idx = torch.randint(0, centers.shape[0], (n,), generator=g)
    return centers[idx] + spread * torch.randn(n, centers.shape[1], generator=g, dtype=torch.float64)


def structural_floor(centers, spread, sigma, tau, m=200000, seed=0):
    centers = as_tensor(centers)
    k = centers.shape[1]
    z = sample_prior(m, k, seed)
    v = torch.full((k,), spread ** 2 + sigma ** 2, dtype=torch.float64)
    logr = log_qagg(z, centers, v, chunk=8192) - log_prior(z)
    return hole_fraction(logr, tau)
