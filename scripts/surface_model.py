#!/usr/bin/env python3
"""Grid-to-grid baseline model for next-day total variance forecasting."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class ResidualBlock2D(nn.Module):
    def __init__(self, channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(num_groups=8 if channels >= 8 else 1, num_channels=channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(num_groups=8 if channels >= 8 else 1, num_channels=channels)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        gamma: torch.Tensor | None = None,
        beta: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = x
        if gamma is not None and beta is not None:
            h = h * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        h = self.conv1(h)
        h = self.norm1(h)
        h = F.gelu(h)
        h = self.dropout(h)
        h = self.conv2(h)
        h = self.norm2(h)
        h = h + x
        h = F.gelu(h)
        return h


class GridDeltaConvNet(nn.Module):
    """2D ConvNet baseline:
    - stack L surfaces as channels
    - add broadcast context channels
    - inject context+ticker embedding via FiLM in residual blocks
    - predict delta grid, then add to last surface
    """

    def __init__(
        self,
        lookback: int,
        context_dim: int,
        n_tickers: int,
        k_size: int,
        m_size: int,
        k_coords: np.ndarray | list[float] | None = None,
        tau_coords: np.ndarray | list[float] | None = None,
        aux_channels: int = 0,
        emb_dim: int = 6,
        hidden_channels: int = 64,
        n_blocks: int = 6,
        context_map_channels: int = 2,
        context_hidden: int = 64,
        dropout: float = 0.05,
        use_film: bool = True,
    ) -> None:
        super().__init__()
        self.lookback = lookback
        self.k_size = k_size
        self.m_size = m_size
        self.aux_channels = aux_channels
        self.hidden_channels = hidden_channels
        self.n_blocks = n_blocks
        self.context_map_channels = context_map_channels
        self.use_film = use_film

        if k_coords is None:
            k_arr = np.linspace(-1.0, 1.0, num=k_size, dtype=np.float32)
        else:
            k_arr = np.asarray(k_coords, dtype=np.float32)
            if k_arr.shape != (k_size,):
                raise ValueError(f"Expected k_coords shape ({k_size},), got {k_arr.shape}")
            k_min = float(np.min(k_arr))
            k_max = float(np.max(k_arr))
            denom = max(k_max - k_min, 1e-8)
            k_arr = (2.0 * (k_arr - k_min) / denom - 1.0).astype(np.float32)

        if tau_coords is None:
            tau_arr = np.linspace(-1.0, 1.0, num=m_size, dtype=np.float32)
        else:
            tau_arr = np.asarray(tau_coords, dtype=np.float32)
            if tau_arr.shape != (m_size,):
                raise ValueError(f"Expected tau_coords shape ({m_size},), got {tau_arr.shape}")
            tau_min = float(np.min(tau_arr))
            tau_max = float(np.max(tau_arr))
            denom = max(tau_max - tau_min, 1e-8)
            tau_arr = (2.0 * (tau_arr - tau_min) / denom - 1.0).astype(np.float32)

        self.register_buffer("k_coord_map", torch.from_numpy(k_arr).view(1, 1, k_size, 1), persistent=False)
        self.register_buffer("tau_coord_map", torch.from_numpy(tau_arr).view(1, 1, 1, m_size), persistent=False)

        self.ticker_emb = nn.Embedding(num_embeddings=n_tickers, embedding_dim=emb_dim)
        ctx_in = context_dim + emb_dim
        self.context_encoder = nn.Sequential(
            nn.Linear(ctx_in, context_hidden),
            nn.GELU(),
            nn.Linear(context_hidden, context_hidden),
            nn.GELU(),
        )
        self.context_to_maps = (
            nn.Linear(context_hidden, context_map_channels) if context_map_channels > 0 else None
        )
        self.context_to_film = (
            nn.Linear(context_hidden, n_blocks * 2 * hidden_channels) if use_film else None
        )

        in_channels = lookback + aux_channels + context_map_channels + 2
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=8 if hidden_channels >= 8 else 1, num_channels=hidden_channels),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [ResidualBlock2D(hidden_channels, dropout=dropout) for _ in range(n_blocks)]
        )
        self.head = nn.Conv2d(hidden_channels, 1, kernel_size=1)

    def forward(
        self,
        x_hist: torch.Tensor,  # [B, L, K, M]
        context: torch.Tensor,  # [B, C]
        ticker_id: torch.Tensor,  # [B]
        aux_maps: torch.Tensor | None = None,  # [B, A, K, M]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, l, k, m = x_hist.shape
        if l != self.lookback:
            raise ValueError(f"Expected lookback={self.lookback}, got {l}")
        if k != self.k_size or m != self.m_size:
            raise ValueError(f"Expected grid=({self.k_size},{self.m_size}), got ({k},{m})")
        if aux_maps is None:
            if self.aux_channels:
                aux_maps = x_hist.new_zeros((b, self.aux_channels, k, m))
        else:
            if aux_maps.shape[1] != self.aux_channels:
                raise ValueError(f"Expected aux_channels={self.aux_channels}, got {aux_maps.shape[1]}")
            if aux_maps.shape[2] != k or aux_maps.shape[3] != m:
                raise ValueError(f"Expected aux grid=({k},{m}), got ({aux_maps.shape[2]},{aux_maps.shape[3]})")

        emb = self.ticker_emb(ticker_id)
        ctx = torch.cat([context, emb], dim=1)
        ctx_h = self.context_encoder(ctx)

        x = x_hist
        if aux_maps is not None and self.aux_channels:
            x = torch.cat([x, aux_maps], dim=1)
        if self.context_to_maps is not None:
            c_map = self.context_to_maps(ctx_h)[:, :, None, None].expand(-1, -1, k, m)
            x = torch.cat([x, c_map], dim=1)

        k_coord = self.k_coord_map.expand(b, -1, -1, m)
        tau_coord = self.tau_coord_map.expand(b, -1, k, -1)
        x = torch.cat([x, k_coord, tau_coord], dim=1)

        h = self.stem(x)

        film_gamma = film_beta = None
        if self.context_to_film is not None:
            film = self.context_to_film(ctx_h).view(b, self.n_blocks, 2, self.hidden_channels)
            film_gamma = film[:, :, 0, :]
            film_beta = film[:, :, 1, :]

        for i, block in enumerate(self.blocks):
            if film_gamma is not None and film_beta is not None:
                h = block(h, gamma=film_gamma[:, i, :], beta=film_beta[:, i, :])
            else:
                h = block(h)

        delta = self.head(h).squeeze(1)  # [B, K, M]
        last_surface = x_hist[:, -1, :, :]
        pred_raw = last_surface + delta
        return delta, pred_raw
