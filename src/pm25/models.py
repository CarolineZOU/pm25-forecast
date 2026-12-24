"""Forecasting models. Every model maps a window of past days to next-day PM2.5 per city."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from torch import nn

from .data import FEATURES, Samples

PM25 = FEATURES.index("PM2.5")


def persistence(s: Samples) -> np.ndarray:
    """Tomorrow equals today. Any useful model has to beat this."""
    return s.X[:, -1, :, PM25]


class Climatology:
    """Average PM2.5 for the calendar month, learned from the training years."""

    def fit(self, train: Samples) -> "Climatology":
        months = train.target_dates.month.to_numpy()
        self.table = np.stack([train.y[months == m].mean(axis=0) for m in range(1, 13)])
        return self

    def predict(self, s: Samples) -> np.ndarray:
        return self.table[s.target_dates.month.to_numpy() - 1]


def tabular(s: Samples, city: int, neighbours: bool) -> np.ndarray:
    """Flatten one city's window, optionally with the other cities' windows."""
    block = s.X if neighbours else s.X[:, :, [city]]
    return np.column_stack([block.reshape(len(block), -1), s.season])


class PerCity:
    """One regressor per city, trained on log PM2.5 to limit the pull of extreme haze days."""

    def __init__(self, make, neighbours: bool):
        self.make, self.neighbours = make, neighbours

    def fit(self, train: Samples) -> "PerCity":
        self.models = [self.make().fit(tabular(train, c, self.neighbours), np.log1p(train.y[:, c]))
                       for c in range(train.y.shape[1])]
        # Undo the low bias that comes from averaging in log space.
        raw = self._raw(train)
        self.scale = train.y.sum(axis=0) / raw.sum(axis=0)
        return self

    def _raw(self, s: Samples) -> np.ndarray:
        return np.column_stack([np.expm1(m.predict(tabular(s, c, self.neighbours)))
                                for c, m in enumerate(self.models)])

    def predict(self, s: Samples) -> np.ndarray:
        return np.clip(self._raw(s) * self.scale, 0, None)


def boosting(leaves: int, rate: float, neighbours: bool = True, seed: int = 0) -> PerCity:
    return PerCity(lambda: HistGradientBoostingRegressor(
        max_leaf_nodes=leaves, learning_rate=rate, max_iter=200, min_samples_leaf=30,
        l2_regularization=1.0, early_stopping=False, random_state=seed), neighbours)


def city_graph(distance_km: np.ndarray, scale_km: float = 200.0) -> np.ndarray:
    """Row-normalised city graph: closer cities get larger weights, and each city keeps a self-loop."""
    weights = np.exp(-(distance_km / scale_km) ** 2)
    return weights / weights.sum(axis=1, keepdims=True)


class GraphGRU(nn.Module):
    """Graph convolution across cities on each day, then a GRU across days."""

    def __init__(self, n_features: int, adjacency: np.ndarray, hidden: int = 32, dropout: float = 0.2):
        super().__init__()
        self.register_buffer("A", torch.tensor(adjacency, dtype=torch.float32))
        self.own, self.near = nn.Linear(n_features, hidden), nn.Linear(n_features, hidden, bias=False)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden + 2 + adjacency.shape[0], 1)

    def forward(self, x: torch.Tensor, season: torch.Tensor) -> torch.Tensor:
        n, days, cities, _ = x.shape
        mixed = torch.einsum("ij,ntjf->ntif", self.A, x)
        h = torch.relu(self.own(x) + self.near(mixed))
        h = h.permute(0, 2, 1, 3).reshape(n * cities, days, -1)
        last = self.drop(self.gru(h)[0][:, -1]).reshape(n, cities, -1)
        one_hot = torch.eye(cities).expand(n, -1, -1)
        return self.head(torch.cat([last, season[:, None].expand(-1, cities, -1), one_hot], -1)).squeeze(-1)


class GraphForecaster:
    """Trains GraphGRU with early stopping on the validation year."""

    def __init__(self, adjacency: np.ndarray, hidden: int = 32, rate: float = 2e-3, seed: int = 0):
        self.adjacency, self.hidden, self.rate, self.seed = adjacency, hidden, rate, seed

    def _inputs(self, s: Samples):
        x = (s.X - self.mean) / self.std
        return torch.tensor(x, dtype=torch.float32), torch.tensor(s.season, dtype=torch.float32)

    def fit(self, train: Samples, valid: Samples, epochs: int = 120, patience: int = 12) -> "GraphForecaster":
        torch.manual_seed(self.seed)
        self.mean, self.std = train.X.mean(axis=(0, 1)), train.X.std(axis=(0, 1)) + 1e-9
        x, season = self._inputs(train)
        y = torch.tensor(np.log1p(train.y), dtype=torch.float32)
        self.net = GraphGRU(x.shape[-1], self.adjacency, self.hidden)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.rate, weight_decay=1e-4)
        best, best_state, waited = np.inf, None, 0
        self.scale = np.ones(train.y.shape[1])
        for _ in range(epochs):
            self.net.train()
            for idx in torch.randperm(len(x)).split(64):
                opt.zero_grad()
                nn.functional.mse_loss(self.net(x[idx], season[idx]), y[idx]).backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
            score = float(np.mean((self.predict(valid) - valid.y) ** 2))
            if score < best - 1e-3:
                best, waited = score, 0
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                waited += 1
                if waited >= patience:
                    break
        self.net.load_state_dict(best_state)
        self.scale = train.y.sum(axis=0) / self.predict(train).sum(axis=0)
        return self

    def predict(self, s: Samples) -> np.ndarray:
        self.net.eval()
        with torch.no_grad():
            return np.clip(np.expm1(self.net(*self._inputs(s)).numpy()) * self.scale, 0, None)
