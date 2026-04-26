import os
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class CUBOfflineFeatureDataset(Dataset):
    """
    Dataset for offline diffusion features.

    Expected CSV columns:
    - feature_path: absolute or relative path to .pt/.npy feature file
    - label: integer class id in [0, num_classes - 1]
    """

    def __init__(self, csv_path: str, root_dir: str = "") -> None:
        self.csv_path = csv_path
        self.root_dir = root_dir
        self.meta = pd.read_csv(csv_path)

        required_columns = {"feature_path", "label"}
        missing = required_columns - set(self.meta.columns)
        if missing:
            raise ValueError(f"Missing required columns in {csv_path}: {missing}")

    def __len__(self) -> int:
        return len(self.meta)

    def _resolve_path(self, raw_path: str) -> str:
        if os.path.isabs(raw_path):
            return raw_path
        return os.path.join(self.root_dir, raw_path) if self.root_dir else raw_path

    def _load_feature(self, feature_path: str) -> torch.Tensor:
        if feature_path.endswith(".pt"):
            feat = torch.load(feature_path, map_location="cpu")
            if not torch.is_tensor(feat):
                feat = torch.tensor(feat)
            feat = feat.float()
        elif feature_path.endswith(".npy"):
            feat = torch.from_numpy(np.load(feature_path)).float()
        else:
            raise ValueError(f"Unsupported feature format: {feature_path}")

        # Enforce [N, D] to match bag-like processing.
        if feat.ndim == 1:
            feat = feat.unsqueeze(0)
        elif feat.ndim > 2:
            feat = feat.reshape(feat.shape[0], -1)

        return feat

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.meta.iloc[idx]
        feature_path = self._resolve_path(str(row["feature_path"]))
        label = int(row["label"])

        feat = self._load_feature(feature_path)
        return torch.tensor(label, dtype=torch.long), feat
