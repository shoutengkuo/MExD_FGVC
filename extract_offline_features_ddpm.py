import argparse
import os
import sys
from typing import List

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cub_image_loader import CUBImageDataset


def parse_int_list(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def ensure_parent(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def flatten_activations_to_tokens(
    activations: List[torch.Tensor], token_grid: int, upsample_mode: str = "bilinear"
) -> torch.Tensor:
    """
    Convert per-layer activations to MIL tokens.
    Input activations are list of tensors [1, C, H, W].
    Output tokens shape: [token_grid*token_grid, C_total].
    """
    resized = []
    for feat in activations:
        if feat.ndim != 4:
            raise ValueError(f"Expected [1,C,H,W], got {tuple(feat.shape)}")
        f = F.interpolate(feat, size=(token_grid, token_grid), mode=upsample_mode, align_corners=False)
        resized.append(f[0])  # [C, G, G]

    merged = torch.cat(resized, dim=0)  # [C_total, G, G]
    tokens = merged.permute(1, 2, 0).reshape(token_grid * token_grid, -1).contiguous()
    return tokens


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract offline CUB features from DDPM U-Net blocks.")
    parser.add_argument("--ddpm_repo", type=str, default="../ddpm-segmentation-master")
    parser.add_argument("--cub_root", type=str, default="data/CUB_200_2011")
    parser.add_argument("--output_root", type=str, default="data/CUB_200_2011/offline_features")
    parser.add_argument("--split", type=str, default="all", choices=["all", "train", "val"])
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--save_ext", type=str, default=".pt", choices=[".pt", ".npy"])
    parser.add_argument("--token_grid", type=int, default=16, help="16 -> 256 tokens per image.")
    parser.add_argument("--steps", type=str, default="50,150,250")
    parser.add_argument("--blocks", type=str, default="5,6,7,8,12")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--use_fp16", action="store_true")
    parser.add_argument("--input_activations", action="store_true")
    parser.add_argument("--max_images", type=int, default=-1)
    args = parser.parse_args()

    ddpm_repo = os.path.abspath(args.ddpm_repo)
    if ddpm_repo not in sys.path:
        sys.path.insert(0, ddpm_repo)

    from src.feature_extractors import create_feature_extractor
    from guided_diffusion.guided_diffusion.script_util import model_and_diffusion_defaults

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    steps = parse_int_list(args.steps)
    blocks = parse_int_list(args.blocks)

    model_cfg = model_and_diffusion_defaults()
    model_cfg["use_fp16"] = args.use_fp16

    feature_extractor = create_feature_extractor(
        model_type="ddpm",
        steps=steps,
        blocks=blocks,
        model_path=args.model_path,
        input_activations=args.input_activations,
        **model_cfg,
    )
    feature_extractor = feature_extractor.to(device)
    feature_extractor.eval()

    dataset = CUBImageDataset(cub_root=args.cub_root, split=args.split, image_size=args.image_size)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True
    )

    processed = 0
    with torch.no_grad():
        for images, rel_paths, _labels in loader:
            images = images.to(device, non_blocking=True)
            for idx in range(images.shape[0]):
                img = images[idx : idx + 1]
                rel_path = rel_paths[idx]
                acts = feature_extractor(img)
                tokens = flatten_activations_to_tokens(acts, token_grid=args.token_grid).cpu()

                stem, _ = os.path.splitext(rel_path)
                out_path = os.path.join(args.output_root, stem + args.save_ext)
                ensure_parent(out_path)

                if args.save_ext == ".pt":
                    torch.save(tokens, out_path)
                else:
                    import numpy as np

                    np.save(out_path, tokens.numpy())

                processed += 1
                if processed % 50 == 0:
                    print(f"Extracted features for {processed} images...")
                if args.max_images > 0 and processed >= args.max_images:
                    print(f"Reached max_images={args.max_images}. Stop.")
                    print(f"Output root: {args.output_root}")
                    return

    print(f"Done. Extracted features for {processed} images.")
    print(f"Output root: {args.output_root}")


if __name__ == "__main__":
    main()
