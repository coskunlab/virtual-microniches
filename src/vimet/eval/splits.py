"""Held-out splits. Every split returns indices; nothing here touches model code.

- modality_split: train on one modality, evaluate on another (e.g. lipid -> protein).
- group_kfold: K folds over channel *groups* (see channels.py), so redundant channels never straddle
  train and test.
- pixel_holdout: spatially blocked pixel mask (blocks of `block` x `block` MSI pixels), so a held-out
  pixel's immediate neighbours are mostly held out too and simple interpolation cannot trivially win.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class ChannelSplit:
    name: str
    train: np.ndarray   # channel indices used as model input
    test: np.ndarray    # channel indices to predict


def modality_split(channels: pd.DataFrame, train_mod: str, test_mod: str, exclude=()) -> ChannelSplit:
    """`exclude`: channel names never used as targets (leakage rule: same quantity as a guide channel)."""
    tr = channels.index[channels.modality == train_mod].to_numpy()
    te = channels.index[(channels.modality == test_mod) & ~channels.name.isin(exclude)].to_numpy()
    return ChannelSplit(f"{train_mod}_to_{test_mod}", tr, te)


def group_kfold(channels: pd.DataFrame, k: int = 5, modality: str | None = None, seed: int = 0,
                exclude=()) -> list:
    """K channel splits within `modality` (all channels if None); whole groups go to one fold."""
    ch = channels if modality is None else channels[channels.modality == modality]
    groups = ch.group.unique()
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    folds = []
    for f in range(k):
        test_groups = set(groups[f::k])
        te = ch.index[ch.group.isin(test_groups) & ~ch.name.isin(exclude)].to_numpy()
        tr = ch.index[~ch.group.isin(test_groups)].to_numpy()
        folds.append(ChannelSplit(f"{modality or 'all'}_fold{f}", tr, te))
    return folds


def pixel_holdout(rc: np.ndarray, frac: float = 0.2, block: int = 4, seed: int = 0) -> np.ndarray:
    """Boolean (n_pixels,) True = held out. Whole block x block tiles are held out together."""
    rng = np.random.default_rng(seed)
    tiles = rc // block
    keys = tiles[:, 0] * 100000 + tiles[:, 1]
    uniq = np.unique(keys)
    held = rng.choice(uniq, size=int(round(frac * len(uniq))), replace=False)
    return np.isin(keys, held)
