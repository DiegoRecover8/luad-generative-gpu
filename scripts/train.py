"""Entrenamiento del generador condicionado (Latent Flow Matching).

Uso:
    python scripts/train.py --config configs/default.yaml
    python scripts/train.py --config configs/default.yaml --max_steps 200   # prueba rápida

Técnicas de GPU del enunciado aplicadas aquí:
  * Mixed precision (fp16/bf16)  -> torch.autocast + GradScaler
  * Gradient accumulation        -> batch efectivo grande en GPUs de 16 GB
  * EMA de los pesos             -> calidad visual más estable
  * Registro de VRAM pico y tiempo por paso -> sección de profiling del informe
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.utils import save_image
from tqdm import tqdm

from luad_gen.data import LUADPatches
from luad_gen.model import build_unet, build_vae, decode, encode, flow_matching_loss, flow_matching_sample
from luad_gen.utils import get_device, load_config, save_config, set_seed


@torch.no_grad()
def ema_update(ema, model, decay):
    for pe, p in zip(ema.parameters(), model.parameters()):
        pe.mul_(decay).add_(p.detach(), alpha=1 - decay)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--output_dir", default=None, help="p. ej. una carpeta de Google Drive")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.max_steps:
        cfg["train"]["max_steps"] = args.max_steps
    if args.output_dir:
        cfg["train"]["output_dir"] = args.output_dir
    set_seed(cfg["seed"])
    device = get_device()
    tc, mc, dc = cfg["train"], cfg["model"], cfg["data"]
    out = Path(tc["output_dir"])
    save_config(cfg, out)

    # ---------------- datos (muestreo balanceado por clase)
    ds = LUADPatches(Path(dc["processed_dir"]) / "train", dc["classes"], dc["image_size"])
    print("Parches por clase:", ds.class_counts())
    sampler = WeightedRandomSampler(ds.sample_weights(dc.get("class_balance", "sqrt")),
                                    num_samples=len(ds), replacement=True)
    dl = DataLoader(ds, batch_size=tc["batch_size"], sampler=sampler, num_workers=dc["num_workers"],
                    pin_memory=device.type == "cuda", drop_last=True, persistent_workers=dc["num_workers"] > 0)

    # ---------------- modelo
    n_cls = len(dc["classes"])
    vae = build_vae(mc["vae"], device)
    unet = build_unet(cfg, n_cls).to(device)
    ema = copy.deepcopy(unet).eval().requires_grad_(False)
    print(f"Parámetros UNet: {sum(p.numel() for p in unet.parameters()) / 1e6:.1f} M")

    opt = torch.optim.AdamW(unet.parameters(), lr=tc["lr"], weight_decay=0.0)
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(tc["mixed_precision"])
    use_amp = amp_dtype is not None and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    # ---------------- bucle
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    step, accum = 0, tc["grad_accum_steps"]
    pbar = tqdm(total=tc["max_steps"])
    t0 = time.time()
    data_iter = iter(dl)
    while step < tc["max_steps"]:
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            try:
                x, y = next(data_iter)
            except StopIteration:
                data_iter = iter(dl)
                x, y = next(data_iter)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            # Classifier-free guidance: a veces se "olvida" la clase -> clase nula
            drop = torch.rand(y.shape[0], device=device) < mc["class_dropout"]
            y = torch.where(drop, torch.full_like(y, n_cls), y)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                z0 = encode(vae, x, mc["latent_scale"])
                loss = flow_matching_loss(unet, z0, y) / accum
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        ema_update(ema, unet, tc["ema_decay"])
        step += 1
        pbar.update(1)
        pbar.set_postfix(loss=f"{loss.item() * accum:.4f}")

        if step % tc["sample_every"] == 0 or step == tc["max_steps"]:
            yy = torch.arange(n_cls, device=device).repeat_interleave(4)
            z = flow_matching_sample(ema, yy, (len(yy), 4, dc["image_size"] // 8, dc["image_size"] // 8),
                                     steps=20, guidance=2.0, null_id=n_cls)
            imgs = decode(vae, z, mc["latent_scale"]) * 0.5 + 0.5
            save_image(imgs, out / f"samples_{step:06d}.png", nrow=4)
        if step % tc["save_every"] == 0 or step == tc["max_steps"]:
            tag = "final" if step == tc["max_steps"] else f"step_{step:06d}"
            ema.save_pretrained(out / tag)

    elapsed = time.time() - t0
    vram = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else float("nan")
    msg = f"steps={step} tiempo={elapsed / 60:.1f} min  s/step={elapsed / step:.3f}  VRAM_pico={vram:.2f} GB"
    print(msg)
    (out / "train_profile.txt").write_text(msg + "\n")


if __name__ == "__main__":
    main()
