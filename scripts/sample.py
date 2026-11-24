"""Genera la galería: N parches por patrón (por defecto 200 x 5 = 1.000 imágenes).

Uso:
    python scripts/sample.py --config configs/default.yaml
    python scripts/sample.py --config configs/default.yaml --steps 10   # menos pasos -> más rápido

Además mide throughput (img/s) y VRAM pico de inferencia para el informe.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from diffusers import UNet2DModel
from torchvision.utils import save_image
from tqdm import tqdm

from luad_gen.model import build_vae, decode, denormalize, flow_matching_sample, load_latent_norm
from luad_gen.utils import get_device, load_config, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--guidance", type=float, default=None, help="escala de CFG (1 = sin guía)")
    ap.add_argument("--n_per_class", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    sc, dc, mc = cfg["sample"], cfg["data"], cfg["model"]
    steps = args.steps or sc["num_steps"]
    guidance = args.guidance if args.guidance is not None else sc["guidance_scale"]
    if args.n_per_class:
        sc["n_per_class"] = args.n_per_class
    out = Path(args.out or sc["output_dir"])
    set_seed(cfg["seed"])
    device = get_device()

    vae = build_vae(mc["vae"], device)
    ckpt = args.checkpoint or sc["checkpoint"]
    unet = UNet2DModel.from_pretrained(ckpt).to(device).eval()
    norm = load_latent_norm(ckpt)
    print("Normalización por canal:", "sí" if norm else "no")
    if device.type == "cuda":
        unet = unet.half()
        vae = vae.half()
        torch.cuda.reset_peak_memory_stats()

    n_cls, lat = len(dc["classes"]), dc["image_size"] // 8
    total, t_total = 0, 0.0
    for ci, cname in enumerate(dc["classes"]):
        (out / cname).mkdir(parents=True, exist_ok=True)
        done = 0
        for _ in tqdm(range(0, sc["n_per_class"], sc["batch_size"]), desc=cname):
            b = min(sc["batch_size"], sc["n_per_class"] - done)
            y = torch.full((b,), ci, device=device, dtype=torch.long)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t = time.time()
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                z = flow_matching_sample(unet, y, (b, 4, lat, lat), steps, guidance, n_cls)
                imgs = decode(vae, denormalize(z, norm), mc["latent_scale"]) * 0.5 + 0.5
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_total += time.time() - t
            for k in range(b):
                save_image(imgs[k].float(), out / cname / f"{cname}_{done + k:04d}.png")
            done += b
            total += b

    prof = {
        "steps": steps,
        "guidance": guidance,
        "images": total,
        "throughput_img_s": total / t_total,
        "vram_peak_gb": torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
    }
    print(json.dumps(prof, indent=2))
    Path("results").mkdir(exist_ok=True)
    (Path("results") / f"sampling_profile_{steps}steps_g{guidance:g}.json").write_text(json.dumps(prof, indent=2))


if __name__ == "__main__":
    main()
