"""Recovered models and fixed-randomness scores. No original project writes."""
import hashlib
import random
import numpy as np
import torch
from torch import nn


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


class Encoder(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc_mu = nn.Linear(128, latent_dim)
        self.fc_logvar = nn.Linear(128, latent_dim)

    def forward(self, x):
        h = torch.relu(self.fc1(x))
        return self.fc_mu(h), self.fc_logvar(h)


class Decoder(nn.Module):
    def __init__(self, latent_dim, output_dim):
        super().__init__()
        self.fc1 = nn.Linear(latent_dim, 128)
        self.fc2 = nn.Linear(128, output_dim)

    def forward(self, z):
        return self.fc2(torch.relu(self.fc1(z)))


class VAE(nn.Module):
    def __init__(self, input_dim=11, latent_dim=20):
        super().__init__()
        self.encoder = Encoder(input_dim, latent_dim)
        self.decoder = Decoder(latent_dim, input_dim)

    def reparameterize(self, mu, logvar):
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def forward(self, x):
        mu, logvar = self.encoder(x)
        return self.decoder(self.reparameterize(mu, logvar)), mu, logvar


class SimpleDDPM(nn.Module):
    def __init__(self, dim=3, steps=1000):
        super().__init__()
        self.steps = steps
        self.net = nn.Sequential(nn.Linear(dim * 2, 64), nn.ReLU(), nn.Linear(64, dim))

    def forward(self, x, t):
        emb = (t.unsqueeze(-1) / self.steps).repeat(1, x.shape[1])
        return self.net(torch.cat([x, emb], dim=1))


def diffusion_schedule():
    return torch.cumprod(1 - torch.linspace(1e-4, .02, 1000), dim=0)


def vae_objective(pred, x, mu, logvar):
    mse = nn.functional.mse_loss(pred, x)
    kl = -.5 * torch.sum(1 + logvar - mu.square() - logvar.exp()) / len(x)
    return 4500 * mse + kl, mse, kl


@torch.no_grad()
def fixed_scores(model, x, kind, score_seed=314159, feature_scale=None):
    """One deterministic function shared by calibration/test; no cohort statistics.

    Common random numbers are frozen before accessing either split. Retains the
    original max-local-Z / one-step-x0-MAE formula, not its batch-dependent RNG.
    x is already standardized using TRAIN-ONLY mean and scale.
    For positive affine scales the original-unit local Z equals standardized Z.
    """
    model.eval()
    g = torch.Generator(device='cpu').manual_seed(score_seed)
    x = torch.as_tensor(x, dtype=torch.float32)
    if kind == 'vae':
        if feature_scale is None:
            raise ValueError('Train-fitted feature scales are required for the original-unit epsilon.')
        epsilon = torch.as_tensor(1e-8 / np.asarray(feature_scale), dtype=torch.float32)
        center_eps = torch.randn(1, 20, generator=g)
        neighbors_eps = .1 * torch.randn(100, 20, generator=g)
        result, component = [], []
        for row in x:
            mu, logvar = model.encoder(row[None])
            z0 = mu + torch.exp(.5 * logvar) * center_eps
            recon = model.decoder(z0 + neighbors_eps)
            # Convert the original-unit numerical guard to standardized units.
            z = torch.abs(row - recon.mean(0)) / (recon.std(0, unbiased=False) + epsilon)
            component.append(z.numpy())
            result.append(z.max().item())
        return np.asarray(result), np.asarray(component)
    if kind == 'ddpm':
        t = torch.randint(0, 1000, (20,), generator=g)
        eps = torch.randn(20, 3, generator=g)
        a = diffusion_schedule()[t, None]
        result, component = [], []
        for row in x:
            xt = a.sqrt() * row + (1 - a).sqrt() * eps
            estimate = (xt - (1 - a).sqrt() * model(xt, t)) / a.sqrt()
            per_feature = torch.abs(estimate - row).mean(0)
            component.append(per_feature.numpy())
            result.append(per_feature.mean().item())
        return np.asarray(result), np.asarray(component)
    raise ValueError(kind)


def rank_pvalues(calibration_scores, scores):
    cal = np.asarray(calibration_scores, dtype=np.float64)
    values = np.asarray(scores, dtype=np.float64)
    if cal.ndim != 1 or len(cal) == 0 or not np.isfinite(cal).all() or not np.isfinite(values).all():
        raise ValueError('Calibration and scores must be nonempty/finite.')
    return (1 + len(cal) - np.searchsorted(np.sort(cal), values, side='left')) / (len(cal) + 1)


def tensor_digest(state):
    h = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        h.update(key.encode())
        h.update(str(tuple(tensor.shape)).encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
