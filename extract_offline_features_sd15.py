import argparse
import os
from typing import Dict, List

import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler, StableDiffusionPipeline

from cub_image_loader import CUBImageDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Offline feature extraction with SD1.5 VAE + UNet hooks")
    parser.add_argument("--model_id", type=str, default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--cub_root", type=str, default="data/CUB_200_2011")
    parser.add_argument("--output_root", type=str, default="data/CUB_200_2011/offline_features_sd15")
    parser.add_argument("--split", type=str, default="train", choices=["train", "val", "all"])
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--timestep", type=int, default=100)
    parser.add_argument("--save_mode", type=str, default="concat", choices=["concat", "dict"])
    parser.add_argument(
        "--hook_targets",
        type=str,
        default="mid,up0,up1",
        help="Comma-separated targets from: mid,up0,up1,up2,up3",
    )
    parser.add_argument("--token_grid", type=int, default=16, help="16 -> 256 tokens.")
    parser.add_argument("--save_ext", type=str, default=".pt", choices=[".pt", ".npy"])
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--max_images", type=int, default=-1)
    return parser.parse_args()


def _resolve_hook_modules(unet, hook_targets: List[str]):
    modules = {}
    for name in hook_targets:
        key = name.strip().lower()
        if key == "mid":
            modules["mid"] = unet.mid_block
        elif key.startswith("up"):
            idx = int(key[2:])
            modules[f"up{idx}"] = unet.up_blocks[idx]
        else:
            raise ValueError(f"Unknown hook target: {name}")
    return modules


def _feature_to_tokens(feat: torch.Tensor, token_grid: int) -> torch.Tensor:
    # Expected feature map shape [B, C, H, W], B=1
    if feat.ndim != 4:
        raise ValueError(f"Expected [B,C,H,W], got {tuple(feat.shape)}")
    feat = F.interpolate(feat, size=(token_grid, token_grid), mode="bilinear", align_corners=False)
    feat = feat[0].permute(1, 2, 0).reshape(token_grid * token_grid, -1).contiguous()  # [N, C]
    return feat


def _save_tensor(path: str, tensor: torch.Tensor, ext: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if ext == ".pt":
        torch.save(tensor, path)
    else:
        import numpy as np

        np.save(path, tensor.cpu().numpy())


def main() -> None:
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = device.type == "cuda"

    print("Loading Stable Diffusion pipeline...")
    pipe = StableDiffusionPipeline.from_pretrained(
        args.model_id,
        torch_dtype=torch.float16 if use_fp16 else torch.float32,
    ).to(device)

    vae = pipe.vae.eval()
    unet = pipe.unet.eval()
    for p in vae.parameters():
        p.requires_grad = False
    for p in unet.parameters():
        p.requires_grad = False

    # Use DDPM scheduler for explicit forward noising x0 -> xt.
    scheduler = DDPMScheduler.from_pretrained(args.model_id, subfolder="scheduler")
    # NOTE: diffusers schedulers are not torch modules and do not support `.to(device)`.

    # Empty-text conditioning for UNet.
    with torch.no_grad():
        text_inputs = pipe.tokenizer(
            [""],
            padding="max_length",
            max_length=pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        text_ids = text_inputs.input_ids.to(device)
        text_emb = pipe.text_encoder(text_ids)[0]

    dataset = CUBImageDataset(cub_root=args.cub_root, split=args.split, image_size=args.image_size)
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.num_workers)

    hook_targets = [x for x in args.hook_targets.split(",") if x.strip()]
    hook_modules = _resolve_hook_modules(unet, hook_targets)

    captured: Dict[str, torch.Tensor] = {}

    def make_hook(name: str):
        def _hook(_module, _inputs, output):
            # Some modules can return tuple; we keep the primary tensor.
            if isinstance(output, (tuple, list)):
                out = output[0]
            else:
                out = output
            captured[name] = out.detach()

        return _hook

    hooks = [m.register_forward_hook(make_hook(n)) for n, m in hook_modules.items()]

    processed = 0
    with torch.no_grad():
        for images, rel_paths, _labels in loader:
            images = images.to(device)  # already in [-1,1] from cub_image_loader

            # 1) VAE encode image -> x0 in latent space
            if use_fp16:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    latents = vae.encode(images).latent_dist.sample()
            else:
                latents = vae.encode(images).latent_dist.sample()
            latents = latents * vae.config.scaling_factor

            # 2) Manually add Gaussian noise x0 -> xt at timestep t
            noise = torch.randn_like(latents)
            t = torch.tensor([args.timestep], device=device, dtype=torch.long)
            noisy_latents = scheduler.add_noise(latents, noise, t)

            # 3) UNet forward with hooks capturing middle/up features
            captured.clear()
            if use_fp16:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    _ = unet(noisy_latents, t, encoder_hidden_states=text_emb).sample
            else:
                _ = unet(noisy_latents, t, encoder_hidden_states=text_emb).sample

            # 4) Flatten captured feature maps to token form
            token_dict = {}
            for name, feat in captured.items():
                token_dict[name] = _feature_to_tokens(feat.float(), token_grid=args.token_grid).cpu()

            rel_path = rel_paths[0]
            stem, _ = os.path.splitext(rel_path)
            out_base = os.path.join(args.output_root, stem)

            if args.save_mode == "dict":
                out_path = out_base + args.save_ext
                if args.save_ext == ".pt":
                    os.makedirs(os.path.dirname(out_path), exist_ok=True)
                    torch.save(token_dict, out_path)
                else:
                    import numpy as np

                    os.makedirs(os.path.dirname(out_path), exist_ok=True)
                    np.save(out_path, {k: v.numpy() for k, v in token_dict.items()}, allow_pickle=True)
            else:
                concat_tokens = torch.cat([token_dict[k] for k in sorted(token_dict.keys())], dim=1)
                _save_tensor(out_base + args.save_ext, concat_tokens, args.save_ext)

            processed += 1
            if processed % 20 == 0:
                print(f"Processed {processed} images...")
            if args.max_images > 0 and processed >= args.max_images:
                break

    for h in hooks:
        h.remove()

    print(f"Done. Extracted features for {processed} images.")
    print(f"Saved to: {args.output_root}")


if __name__ == "__main__":
    main()
