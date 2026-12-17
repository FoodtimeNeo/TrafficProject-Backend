"""PyTorch tabular classifiers used in the road-risk comparison.

Two conventional deep tabular models are provided:

- a three-layer MLP baseline;
- an FT-Transformer-style feature-tokenizer + CLS-token transformer.

The wrappers expose the same ``fit`` / ``predict_proba`` interface as the
tabular baselines in the comparison scripts, standardize features with a
train-only scaler, and save a self-contained bundle (architecture parameters,
scaler, and state dict) for inference-speed benchmarking.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


class TorchTabularClassifier:
    kind = "base"

    def __init__(
        self,
        n_features: int,
        model: nn.Module,
        params: dict,
        *,
        epochs: int = 15,
        batch_size: int = 1024,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        patience: int = 5,
        dropout: float = 0.1,
        seed: int = 42,
        threads: int = 8,
    ) -> None:
        self.n_features = n_features
        self.model = model
        self.params = params
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.patience = patience
        self.dropout = dropout
        self.seed = seed
        self.threads = threads
        self.scaler: StandardScaler | None = None
        self.best_epoch = 0
        self.best_val_auc = 0.0

    def _forward_scaled(self, x_scaled: np.ndarray) -> np.ndarray:
        x = torch.tensor(x_scaled, dtype=torch.float32)
        self.model.eval()
        with torch.inference_mode():
            logits = self.model(x)
            probability = torch.softmax(logits, dim=1)[:, 1]
        return probability.cpu().numpy()

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        torch.set_num_threads(self.threads)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.scaler = StandardScaler().fit(X_train)
        x_train = torch.tensor(self.scaler.transform(X_train), dtype=torch.float32)
        y_train_t = torch.tensor(np.asarray(y_train), dtype=torch.long)
        x_val = None
        if X_val is not None:
            x_val = self.scaler.transform(X_val)
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        criterion = nn.CrossEntropyLoss()
        best_state = None
        best_auc = -1.0
        best_epoch = 0
        bad_epochs = 0
        n = len(x_train)
        indices = torch.arange(n)
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            permutation = indices[torch.randperm(n)]
            for start in range(0, n, self.batch_size):
                batch_idx = permutation[start : start + self.batch_size]
                logits = self.model(x_train[batch_idx])
                loss = criterion(logits, y_train_t[batch_idx])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            if x_val is not None:
                val_score = self._forward_scaled(x_val)
                auc = float(roc_auc_score(y_val, val_score))
                if auc > best_auc + 1e-6:
                    best_auc = auc
                    best_epoch = epoch
                    best_state = {
                        name: tensor.detach().cpu().clone()
                        for name, tensor in self.model.state_dict().items()
                    }
                    bad_epochs = 0
                else:
                    bad_epochs += 1
                print(
                    f"{self.kind} epoch {epoch}/{self.epochs} "
                    f"val_auc={auc:.5f} best={best_auc:.5f}",
                    flush=True,
                )
                if bad_epochs >= self.patience:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.best_epoch = best_epoch
        self.best_val_auc = max(best_auc, 0.0)
        return self

    def predict_proba(self, X):
        if self.scaler is None:
            raise RuntimeError("model is not fitted or loaded")
        score = self._forward_scaled(self.scaler.transform(X))
        return np.column_stack([1.0 - score, score])

    def save(self, path: str | Path) -> None:
        torch.save(
            {
                "kind": self.kind,
                "n_features": self.n_features,
                "params": self.params,
                "scaler": self.scaler,
                "state_dict": self.model.state_dict(),
            },
            path,
        )


class MLPClassifier(TorchTabularClassifier):
    kind = "mlp"

    def __init__(
        self,
        n_features: int,
        hidden_sizes: tuple[int, ...] = (256, 128),
        dropout: float = 0.1,
        **kwargs,
    ) -> None:
        layers: list[nn.Module] = [nn.BatchNorm1d(n_features)]
        previous = n_features
        for size in hidden_sizes:
            layers.extend(
                [
                    nn.Linear(previous, size),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            previous = size
        layers.append(nn.Linear(previous, 2))
        model = nn.Sequential(*layers)
        super().__init__(
            n_features=n_features,
            model=model,
            params={"hidden_sizes": list(hidden_sizes), "dropout": dropout},
            dropout=dropout,
            **kwargs,
        )


class FTTransformerClassifier(TorchTabularClassifier):
    kind = "ftt"

    def __init__(
        self,
        n_features: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        d_ff: int = 128,
        dropout: float = 0.1,
        **kwargs,
    ) -> None:
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")

        class Network(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.n_features = n_features
                self.d_model = d_model
                self.tokenizer = nn.Linear(n_features, n_features * d_model)
                self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
                self.position = nn.Parameter(torch.randn(1, n_features + 1, d_model))
                layer = nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=n_heads,
                    dim_feedforward=d_ff,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
                self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 2))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                batch = x.shape[0]
                tokens = self.tokenizer(x).view(batch, self.n_features, self.d_model)
                tokens = torch.cat([self.cls_token.expand(batch, -1, -1), tokens], dim=1)
                output = self.encoder(tokens + self.position)
                return self.head(output[:, 0])

        super().__init__(
            n_features=n_features,
            model=Network(),
            params={
                "d_model": d_model,
                "n_heads": n_heads,
                "n_layers": n_layers,
                "d_ff": d_ff,
                "dropout": dropout,
            },
            dropout=dropout,
            **kwargs,
        )


def load_torch_tabular_model(path: str | Path):
    bundle = torch.load(path, map_location="cpu", weights_only=False)
    kind = bundle["kind"]
    params = bundle["params"]
    if kind == "mlp":
        model = MLPClassifier(
            n_features=bundle["n_features"],
            hidden_sizes=tuple(params["hidden_sizes"]),
            dropout=params["dropout"],
        )
    elif kind == "ftt":
        model = FTTransformerClassifier(
            n_features=bundle["n_features"],
            d_model=params["d_model"],
            n_heads=params["n_heads"],
            n_layers=params["n_layers"],
            d_ff=params["d_ff"],
            dropout=params["dropout"],
        )
    else:
        raise ValueError(f"unknown torch tabular kind: {kind}")
    model.scaler = bundle["scaler"]
    model.model.load_state_dict(bundle["state_dict"])
    model.model.eval()
    return model
