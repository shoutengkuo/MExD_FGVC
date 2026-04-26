import torch
from diffusers import StableDiffusionPipeline


def main() -> None:
    # 1. Model id for automatic download/caching from Hugging Face.
    model_id = "runwayml/stable-diffusion-v1-5"

    print("正在載入預訓練模型...")

    # For 8GB VRAM, use fp16 on CUDA when available.
    if torch.cuda.is_available():
        pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
        )
        pipe = pipe.to("cuda")
    else:
        print("未偵測到 CUDA，改用 CPU + float32 載入（速度會較慢）")
        pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float32,
        )
        pipe = pipe.to("cpu")

    # 2. Only keep VAE and UNet for feature extraction.
    vae = pipe.vae
    unet = pipe.unet

    # 3. Freeze weights (feature extraction only).
    vae.eval()
    unet.eval()
    for param in vae.parameters():
        param.requires_grad = False
    for param in unet.parameters():
        param.requires_grad = False

    print("模型載入完成，準備提取特徵！")
    print(f"Device: {next(unet.parameters()).device}")
    print(f"VAE dtype: {next(vae.parameters()).dtype}")
    print(f"UNet dtype: {next(unet.parameters()).dtype}")


if __name__ == "__main__":
    main()
