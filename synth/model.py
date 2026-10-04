"""The generative model: a variational autoencoder over the encoded table, trained with or without DP-SGD.

Each row is a vector of category codes (one per column). The encoder network squeezes a row into a small latent
vector; the decoder turns a latent vector back into one probability distribution per column. To generate, draw
latent vectors from a standard normal and sample every column from the decoder's distributions.

With epsilon set, training uses DP-SGD through Opacus: every row's gradient is clipped to a fixed norm and Gaussian
noise is added to the sum, with Poisson-sampled batches, and an accountant tracks the (epsilon, delta) spent.
"""
from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class TabularVAE(nn.Module):
    def __init__(self, cards: list[int], latent: int = 24, hidden: int = 256) -> None:
        super().__init__()
        self.cards, self.latent = cards, latent
        self.encoder = nn.Sequential(nn.Linear(sum(cards), hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.to_mu, self.to_logvar = nn.Linear(hidden, latent), nn.Linear(hidden, latent)
        self.decoder = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, sum(cards)))

    def one_hot(self, codes: torch.Tensor) -> torch.Tensor:
        return torch.cat([F.one_hot(codes[:, j], n).float() for j, n in enumerate(self.cards)], dim=1)

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        """Per-row loss: reconstruction cross-entropy summed over columns + KL divergence to the prior."""
        h = self.encoder(self.one_hot(codes))
        mu, logvar = self.to_mu(h), self.to_logvar(h).clamp(-8, 8)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        logits = self.decoder(z)
        loss = torch.zeros(len(codes), device=codes.device)
        start = 0
        for j, n in enumerate(self.cards):
            loss = loss + F.cross_entropy(logits[:, start:start + n], codes[:, j], reduction="none")
            start += n
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
        return loss + kl

    @torch.no_grad()
    def sample(self, n: int, generator: torch.Generator) -> np.ndarray:
        z = torch.randn(n, self.latent, generator=generator)
        logits = self.decoder(z)
        cols, start = [], 0
        for size in self.cards:
            probs = F.softmax(logits[:, start:start + size], dim=1)
            cols.append(torch.multinomial(probs, 1, generator=generator))
            start += size
        return torch.cat(cols, dim=1).numpy()


def train(codes: np.ndarray, cards: list[int], *, epochs: int = 30, batch_size: int = 256, lr: float = 2e-3,
          epsilon: float | None = None, delta: float = 1e-5, max_grad_norm: float = 1.0, seed: int = 0,
          progress: Callable[[int, int, float], None] | None = None) -> tuple[TabularVAE, dict[str, Any]]:
    """Returns the trained model and what the training cost in privacy terms."""
    torch.manual_seed(seed)
    model = TabularVAE(cards)
    optimizer: Any = torch.optim.Adam(model.parameters(), lr=lr)
    data = torch.utils.data.TensorDataset(torch.as_tensor(codes))
    loader: Any = torch.utils.data.DataLoader(data, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    net: Any = model
    engine = None
    if epsilon is not None:
        from opacus import PrivacyEngine
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            engine = PrivacyEngine(accountant="rdp")
            net, optimizer, loader = engine.make_private_with_epsilon(
                module=model, optimizer=optimizer, data_loader=loader, epochs=epochs, target_epsilon=epsilon, target_delta=delta,
                max_grad_norm=max_grad_norm)
    net.train()
    for epoch in range(epochs):
        total, seen = 0.0, 0
        for (batch,) in loader:
            if len(batch) == 0:                      # Poisson sampling can produce an empty batch
                continue
            optimizer.zero_grad()
            loss = net(batch).mean()
            loss.backward()
            optimizer.step()
            total, seen = total + loss.item() * len(batch), seen + len(batch)
        if progress:
            progress(epoch + 1, epochs, total / max(seen, 1))
    model.eval()
    privacy: dict[str, Any] = {"dp_training": epsilon is not None, "epochs": epochs, "batch_size": batch_size, "rows": int(len(codes))}
    if engine is not None:
        privacy.update(epsilon_spent=round(float(engine.get_epsilon(delta)), 4), delta=delta, max_grad_norm=max_grad_norm,
                       noise_multiplier=round(float(optimizer.noise_multiplier), 4), accountant="RDP (Opacus)",
                       sample_rate=round(batch_size / len(codes), 6))
    return model, privacy
