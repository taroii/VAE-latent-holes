# Data, models and training. Run as a module to train the MNIST classifier.
import argparse
import math
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .coverage import cluster_centers

DATA_DIR = os.environ.get("HOLES_DATA", "data")


def mnist(train=True):
    from torchvision import datasets
    ds = datasets.MNIST(DATA_DIR, train=train, download=True)
    x = ds.data.reshape(-1, 784).float() / 255.0
    return x, ds.targets.clone()


# Indices of a seeded random subset.
def subset(total, n, seed):
    return torch.randperm(total, generator=torch.Generator().manual_seed(seed))[:n]


# Synthetic data: c Gaussian clusters on a circle of radius sep.
def clusters(n, sep, spread, seed, c=3):
    rng = np.random.default_rng(seed)
    lab = rng.integers(0, c, n)
    x = cluster_centers(sep, c)[lab] + spread * rng.standard_normal((n, 2))
    return torch.tensor(x, dtype=torch.float32)


# Log density of that mixture.
def clusters_logpdf(x, sep, spread, c=3):
    x = np.asarray(x, dtype=np.float64)
    m = cluster_centers(sep, c)
    d2 = ((x[:, None, :] - m[None]) ** 2).sum(-1)
    logk = -d2 / (2 * spread ** 2) - np.log(2 * np.pi * spread ** 2)
    mx = logk.max(1, keepdims=True)
    return (mx[:, 0] + np.log(np.exp(logk - mx).sum(1))) - math.log(c)


def mlp(sizes):
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*layers)


class VAE(nn.Module):
    def __init__(self, x_dim, k, hidden=(512, 256), sigmoid=True):
        super().__init__()
        self.k = k
        self.enc = mlp([x_dim, *hidden])
        self.mu = nn.Linear(hidden[-1], k)
        self.logvar = nn.Linear(hidden[-1], k)
        self.dec = nn.Sequential(mlp([k, *hidden[::-1]]), nn.Linear(hidden[0], x_dim))
        self.sigmoid = sigmoid

    def encode(self, x):
        h = self.enc(x)
        return self.mu(h), self.logvar(h)

    def decode(self, z):
        out = self.dec(z)
        return torch.sigmoid(out) if self.sigmoid else out

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        return self.decode(z), mu, logvar


# Per-example reconstruction loss (Gaussian decoder with fixed standard deviation sx) and KL term, in nats.
def vae_terms(model, x, sx):
    xh, mu, logvar = model(x)
    rec = ((x - xh) ** 2).sum(1) / (2 * sx ** 2)
    kl = 0.5 * (mu ** 2 + logvar.exp() - 1 - logvar).sum(1)
    return rec, kl


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x.reshape(-1, 1, 28, 28))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def device():
    if os.environ.get("HOLES_DEVICE"):
        return torch.device(os.environ["HOLES_DEVICE"])
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# Fixed number of steps, minibatches drawn with replacement, cosine learning-rate schedule.
def train_vae(x, k, beta=1.0, sx=0.2, steps=20000, batch=128, lr=1e-3, seed=0, hidden=(512, 256), sigmoid=True, dev=None):
    dev = dev or device()
    set_seed(seed)
    model = VAE(x.shape[1], k, hidden, sigmoid).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    xd = x.to(dev)
    n = xd.shape[0]
    g = torch.Generator(device="cpu").manual_seed(seed)
    model.train()
    for _ in range(steps):
        idx = torch.randint(0, n, (min(batch, n),), generator=g).to(dev)
        rec, kl = vae_terms(model, xd[idx], sx)
        loss = (rec + beta * kl).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    return model.cpu()


# Posterior means and variances for every input.
@torch.no_grad()
def encode(model, x, batch=4096):
    mus, vs = [], []
    for s in range(0, x.shape[0], batch):
        mu, logvar = model.encode(x[s:s + batch])
        mus.append(mu)
        vs.append(logvar.exp())
    return torch.cat(mus).double(), torch.cat(vs).double()


# Encoder noise is seeded inside fork_rng so the global generator is left untouched.
@torch.no_grad()
def reconstruction_loss(model, x, sx, batch=4096):
    rec = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        for s in range(0, x.shape[0], batch):
            rec.append(vae_terms(model, x[s:s + batch], sx)[0])
    return float(torch.cat(rec).mean())


def train_classifier(epochs=4, seed=0):
    dev = device()
    set_seed(seed)
    x, y = mnist(True)
    xt, yt = mnist(False)
    model = Classifier().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    xd, yd = x.to(dev), y.to(dev)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(x.shape[0], device=dev)
        for s in range(0, x.shape[0], 128):
            i = perm[s:s + 128]
            loss = F.cross_entropy(model(xd[i]), yd[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        acc = float((model(xt.to(dev)).argmax(1).cpu() == yt).float().mean())
    return model.cpu(), acc


def load_classifier(path="results/classifier.pt"):
    model = Classifier()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/classifier.pt")
    p.add_argument("--epochs", type=int, default=4)
    a = p.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    model, acc = train_classifier(a.epochs)
    torch.save(model.state_dict(), a.out)
    print(f"test accuracy {acc:.4f}")


if __name__ == "__main__":
    main()
