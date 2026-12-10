"""Baseline models.

1. BDT regression (point estimate of nmpi), as in the M.Sc. thesis, which used a
   TMVA BDT on (Nch, <pT>). Here: scikit-learn's histogram gradient boosting.
2. MLP classifier with a softmax over nmpi = 0 ... K_MAX-1. It directly gives a
   discrete posterior p(nmpi | x) and is the sanity check for the normalizing flow:
   with a 1D discrete target, a well-trained flow should match it.
"""

import copy

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from torch import nn


def train_bdt(x_train, y_train, seed=0):
    model = HistGradientBoostingRegressor(
        loss="squared_error", max_iter=500, learning_rate=0.1, max_leaf_nodes=31,
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, random_state=seed)
    model.fit(x_train, y_train)
    return model


class MLPClassifier(nn.Module):
    def __init__(self, n_features, n_classes, hidden=128, n_layers=3):
        super().__init__()
        layers, d = [], n_features
        for _ in range(n_layers):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        layers.append(nn.Linear(d, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)  # logits


def train_classifier(x_train, y_train, x_val, y_val, n_classes, epochs=40, batch_size=4096,
                     lr=2e-3, patience=5, seed=0, verbose=True):
    """Minimise the cross-entropy (= NLL of the discrete posterior), early stopping on val."""
    torch.manual_seed(seed)
    model = MLPClassifier(x_train.shape[1], n_classes)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()
    xt, yt = torch.from_numpy(x_train), torch.from_numpy(y_train)
    xv, yv = torch.from_numpy(x_val), torch.from_numpy(y_val)

    best, best_state, bad = np.inf, None, 0
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), batch_size):
            b = perm[i:i + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(xt[b]), yt[b])
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(xv), yv).item()
        if verbose:
            print(f"  epoch {epoch + 1:3d}  val NLL = {val:.4f}", flush=True)
        if val < best - 1e-4:
            best, best_state, bad = val, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def classifier_pmf(model, x, batch_size=65536):
    model.eval()
    out = [torch.softmax(model(torch.from_numpy(x[i:i + batch_size])), dim=1)
           for i in range(0, len(x), batch_size)]
    return torch.cat(out).numpy().astype(np.float64)
