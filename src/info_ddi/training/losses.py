"""
losses.py — loss functions and training utilities.

Extracted verbatim from CELL 4 and CELL 9 of info-ddi.ipynb.

Classes
-------
EarlyStopping
    Patience-based early stopping that caches the best model state.
FocalLoss
    Ablation: focal loss instead of BCEWithLogitsLoss.
"""

import copy
import warnings

import torch
import torch.nn as nn

try:
    from torchmetrics.classification import (
        MulticlassF1Score, MulticlassAUROC,
        MulticlassAccuracy, MulticlassAveragePrecision,
    )
    HAS_TORCHMETRICS = True
except ImportError:
    HAS_TORCHMETRICS = False

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")


class EarlyStopping:
    """Patience-based early stopping.

    Call the instance after each validation step. When no improvement is
    seen for *patience* consecutive calls, ``early_stop`` is set to True
    and the best model weights are preserved in ``best_state``.

    Args:
        patience (int): Number of epochs without improvement before stopping.
    """

    def __init__(self, patience=15):
        self.patience = patience
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_state = None

    def __call__(self, val_metric, model):
        if self.best_score is None or val_metric > self.best_score:
            self.best_score = val_metric
            self.best_state = copy.deepcopy(model.state_dict())
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True


class FocalLoss(nn.Module):
    """Focal Loss for binary classification (ablation).

    Reduces the relative loss for well-classified examples and focuses
    training on hard, misclassified examples.

    Args:
        alpha (float): Weighting factor for the positive class.
        gamma (float): Focusing parameter.
    """

    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.bce = nn.BCEWithLogitsLoss(reduction='none')

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        return focal_loss.mean()
