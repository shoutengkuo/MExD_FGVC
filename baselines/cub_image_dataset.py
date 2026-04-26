import os
from typing import Dict, Tuple

from PIL import Image
from torch.utils.data import Dataset


class CUBImageClassificationDataset(Dataset):
    def __init__(self, cub_root: str, split: str, transform=None):
        if split not in {"train", "val"}:
            raise ValueError("split must be 'train' or 'val'")
        self.cub_root = cub_root
        self.images_dir = os.path.join(cub_root, "images")
        self.transform = transform
        self.split = split

        id_to_image = self._read_key_value_txt(os.path.join(cub_root, "images.txt"))
        id_to_split = self._read_id_int_txt(os.path.join(cub_root, "train_test_split.txt"), minus_one=False)
        id_to_label = self._read_id_int_txt(os.path.join(cub_root, "image_class_labels.txt"), minus_one=True)

        self.samples = []
        for image_id in sorted(id_to_image.keys()):
            if image_id not in id_to_split or image_id not in id_to_label:
                continue
            is_train = id_to_split[image_id] == 1
            if split == "train" and not is_train:
                continue
            if split == "val" and is_train:
                continue
            rel_path = id_to_image[image_id]
            self.samples.append((os.path.join(self.images_dir, rel_path), id_to_label[image_id]))

    def _read_key_value_txt(self, path: str) -> Dict[int, str]:
        mapping: Dict[int, str] = {}
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                k, v = line.split(" ", 1)
                mapping[int(k)] = v
        return mapping

    def _read_id_int_txt(self, path: str, minus_one: bool) -> Dict[int, int]:
        mapping: Dict[int, int] = {}
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                k, v = line.split()
                mapping[int(k)] = int(v) - 1 if minus_one else int(v)
        return mapping

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[object, int]:
        image_path, label = self.samples[idx]
        img = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label
