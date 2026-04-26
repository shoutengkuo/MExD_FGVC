import os
from typing import Dict, Optional, Tuple

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class CUBImageDataset(Dataset):
    """
    CUB-200-2011 image dataset with official split support.

    Returns:
        image_tensor: transformed image tensor
        rel_image_path: relative path in CUB images folder
        label: 0-based class id
    """

    def __init__(
        self,
        cub_root: str,
        split: str = "all",
        image_size: int = 256,
    ) -> None:
        self.cub_root = cub_root
        self.images_dir = os.path.join(cub_root, "images")
        self.split = split
        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                # DDPM expects inputs in [-1, 1].
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )

        id_to_rel_path = self._read_key_value_txt(os.path.join(cub_root, "images.txt"))
        id_to_label = self._read_id_int_txt(os.path.join(cub_root, "image_class_labels.txt"), minus_one=True)
        id_to_split = self._read_id_int_txt(os.path.join(cub_root, "train_test_split.txt"), minus_one=False)

        self.samples = []
        for image_id in sorted(id_to_rel_path.keys()):
            if image_id not in id_to_label or image_id not in id_to_split:
                continue
            is_train = id_to_split[image_id] == 1
            if split == "train" and not is_train:
                continue
            if split == "val" and is_train:
                continue

            rel_path = id_to_rel_path[image_id]
            image_path = os.path.join(self.images_dir, rel_path)
            self.samples.append((image_path, rel_path, id_to_label[image_id]))

    def _read_key_value_txt(self, path: str) -> Dict[int, str]:
        mapping: Dict[int, str] = {}
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                key, value = line.split(" ", 1)
                mapping[int(key)] = value
        return mapping

    def _read_id_int_txt(self, path: str, minus_one: bool) -> Dict[int, int]:
        mapping: Dict[int, int] = {}
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                key, value = line.split()
                mapping[int(key)] = int(value) - 1 if minus_one else int(value)
        return mapping

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str, int]:
        image_path, rel_path, label = self.samples[idx]
        image = Image.open(image_path).convert("RGB")
        image_tensor = self.transform(image)
        return image_tensor, rel_path, label
