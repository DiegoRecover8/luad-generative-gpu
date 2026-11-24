"""Entrenamiento del generador condicionado (Latent Flow Matching) sobre latentes precalculados.

Requisito: haber ejecutado antes `python scripts/encode_latents.py` (una sola vez).

Uso:
    python scripts/train.py --config configs/default.yaml --max_steps 200            # prueba rápida
    python scripts/train.py --config configs/default.yaml --output_dir RUTA --resume  # continúa si se cortó

Técnicas de GPU aplicadas (sección de profiling del informe):
  * Latentes residentes en GPU     -> sin E/S de disco ni CPU en el bucle (ver encode_latents.py)
  * Mixed precision (fp16/bf16)    -> torch.autocast + GradScaler (Tensor Cores)
  * Gradient accumulation          -> batch efectivo grande sin agotar los 16 GB
  * cuDNN benchmark                -> elige el algoritmo de convolución más rápido para esta GPU
  * EMA de los pesos (con warm-up) -> muestras más estables
  * Registro de img/s, s/paso y VRAM pico; reanudación desde el último estado guardado
"""
from __future__ import annotations

import argparse
import copy
import csv
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from torchvision.utils import save_image
from tqdm import tqdm

from luad_gen.data import LatentBank
from luad_gen.model import (build_unet, build_vae, decode, denormalize, flow_matching_loss,
                            flow_matching_sample, save_latent_norm)
from luad_gen.utils import get_device, load_config, save_config, set_seed


@torch.no_grad()
def ema_update(ema, model, decay):
    for pe, p in zip(ema.parameters(), model.parameters()):
        pe.mul_(decay).add_(p.detach(), alpha=1 - decay)


def lr_at(step: int, tc: dict) -> float:
    """LR constante y, desde `lr_decay_start`, bajada lineal hasta `lr_min` en `max_steps`.

    Bajar el LR al final ayuda a afinar el detalle fino: con LR alto los pesos "rebotan" alrededor
    del óptimo. Si `lr_decay_start` es null, el LR es constante (como en el primer tramo de 30k pasos).
    """
    start, base = tc.get("lr_decay_start"), tc["lr"]
    if start is None or step < start or tc["max_steps"] <= start:
        return base
    frac = min(1.0, (step - start) / (tc["max_steps"] - start))
    return base + (tc.get("lr_min", 0.1 * base) - base) * frac


def ema_decay_at(step: int, max_decay: float) -> float:
    """Warm-up de la EMA: al principio promedia pocos pasos y va subiendo hasta `max_decay`.

    Sin esto, con decay=0.9999 la EMA tras 200 pasos sigue siendo un 98 % la red aleatoria inicial
    (0.9999^200 ≈ 0.98) y las muestras parecen ruido aunque la red sí esté aprendiendo.
    """
    return min(max_decay, (1 + step) / (10 + step))


@torch.no_grad()
def save_samples(model, vae, path, n_cls, lat, device, scale, norm=None):
    yy = torch.arange(n_cls, device=device).repeat_interleave(4)  # una fila por clase
    z = flow_matching_sample(model, yy, (len(yy), 4, lat, lat), steps=20, guidance=2.0, null_id=n_cls)
    z = denormalize(z, norm)
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        imgs = decode(vae, z, scale) * 0.5 + 0.5
    save_image(imgs.float(), path, nrow=4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--output_dir", default=None, help="p. ej. una carpeta de Google Drive")
    ap.add_argument("--resume", action="store_true", help="continúa desde output_dir/train_state.pt")
    ap.add_argument("--lr_decay_start", type=int, default=None, help="paso desde el que baja el LR")
    ap.add_argument("--t_sampling", choices=["uniform", "logit_normal"], default=None)
    ap.add_argument("--save_every", type=int, default=None, help="pasos entre guardados (estado + snapshot EMA)")
    ap.add_argument("--time_limit_min", type=float, default=None,
                    help="para limpiamente (guardando estado) al superar estos minutos; útil en Kaggle (12 h)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.max_steps:
        cfg["train"]["max_steps"] = args.max_steps
    if args.output_dir:
        cfg["train"]["output_dir"] = args.output_dir
    if args.lr_decay_start is not None:
        cfg["train"]["lr_decay_start"] = args.lr_decay_start
    if args.t_sampling is not None:
        cfg["model"]["t_sampling"] = args.t_sampling
    if args.save_every is not None:
        cfg["train"]["save_every"] = args.save_every
    tc, mc, dc = cfg["train"], cfg["model"], cfg["data"]
    set_seed(cfg["seed"], deterministic=tc.get("deterministic", False))
    device = get_device()
    out = Path(tc["output_dir"])
    save_config(cfg, out)

    # ---------------- datos: latentes en GPU
    bank = LatentBank(dc["latent_cache"], device, dc.get("class_balance", "sqrt"), mc.get("latent_norm", "none"))
    print(f"Latentes: {len(bank)} parches x {bank.n_orient} orientaciones | por clase: {bank.counts} | "
          f"balance: {dc.get('class_balance', 'sqrt')} | t: {mc.get('t_sampling', 'uniform')}")
    if bank.norm is not None:
        print("Normalización por canal  media:", [round(v, 3) for v in bank.norm["shift"]],
              " desv.:", [round(v, 3) for v in bank.norm["scale"]])
    save_latent_norm(bank.norm, out)

    # ---------------- modelo
    n_cls, lat = len(dc["classes"]), dc["image_size"] // 8
    vae = build_vae(mc["vae"], device)  # solo para decodificar las muestras de control
    unet = build_unet(cfg, n_cls).to(device)
    ema = copy.deepcopy(unet).eval().requires_grad_(False)
    print(f"Parámetros UNet: {sum(p.numel() for p in unet.parameters()) / 1e6:.1f} M")

    opt = torch.optim.AdamW(unet.parameters(), lr=tc["lr"], weight_decay=0.0)
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(tc["mixed_precision"])
    use_amp = amp_dtype is not None and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    step = 0
    state_path = out / "train_state.pt"
    if args.resume and state_path.exists():
        st = torch.load(state_path, map_location=device, weights_only=False)
        unet.load_state_dict(st["unet"])
        ema.load_state_dict(st["ema"])
        opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"])
        step = st["step"]
        # map_location=device también movió los estados del RNG a la GPU, pero PyTorch los exige
        # como ByteTensor en CPU.
        torch.set_rng_state(st["rng_cpu"].to("cpu", torch.uint8))
        if device.type == "cuda" and st.get("rng_cuda") is not None:
            torch.cuda.set_rng_state(st["rng_cuda"].to("cpu", torch.uint8))
        print(f"Reanudando desde el paso {step}")
    elif args.resume:
        print("No hay train_state.pt: se empieza desde cero.")

    def save_state():
        torch.save({
            "unet": unet.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
            "scaler": scaler.state_dict(), "step": step, "rng_cpu": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state() if device.type == "cuda" else None,
        }, str(state_path) + ".tmp")
        Path(str(state_path) + ".tmp").replace(state_path)  # escritura atómica

    # ---------------- bucle
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    accum, bs = tc["grad_accum_steps"], tc["batch_size"]
    log_path = out / "train_log.csv"
    if log_path.exists():  # migra registros de versiones anteriores (sin columna lr)
        lines = log_path.read_text().splitlines()
        if lines and lines[0] == "step,loss,img_per_s,elapsed_s":
            log_path.write_text("\n".join([lines[0] + ",lr"] + [l + "," for l in lines[1:]]) + "\n")
    def log_row(row):
        # Se abre y cierra en cada escritura (+ fsync): en Google Drive montado, los datos que se
        # quedan en un fichero abierto se pierden si Colab se desconecta de golpe (pasó entre 30k y 52k).
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
            f.flush()
            os.fsync(f.fileno())

    if not log_path.exists() or log_path.stat().st_size == 0:
        log_row(["step", "loss", "img_per_s", "elapsed_s", "lr"])
    # La pérdida se acumula EN LA GPU: llamar a .item() en cada paso obliga a la CPU a esperar a la GPU
    # (sincronización) y rompe el solapamiento entre ambas. Solo se lee al registrar.
    start_step, t0, n_since = step, time.time(), 0
    run_loss = torch.zeros((), device=device)
    log_every = tc.get("log_every", 50)
    pbar = tqdm(total=tc["max_steps"], initial=step)
    while step < tc["max_steps"]:
        cur_lr = lr_at(step, tc)
        for g in opt.param_groups:  # tras --resume, el LR guardado en el optimizador se sobrescribe
            g["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            z0, y = bank.sample(bs)
            # Classifier-free guidance: a veces se "olvida" la clase -> clase nula
            drop = torch.rand(y.shape[0], device=device) < mc["class_dropout"]
            y = torch.where(drop, torch.full_like(y, n_cls), y)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                loss = flow_matching_loss(unet, z0, y, mc.get("t_sampling", "uniform")) / accum
            scaler.scale(loss).backward()
            run_loss += loss.detach()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        ema_update(ema, unet, ema_decay_at(step, tc["ema_decay"]))
        step += 1
        n_since += 1
        pbar.update(1)

        if step % log_every == 0 or step == tc["max_steps"]:
            mean_loss = run_loss.item() / n_since
            el = time.time() - t0
            ips = (step - start_step) * bs * accum / el
            log_row([step, f"{mean_loss:.5f}", f"{ips:.1f}", f"{el:.0f}", f"{cur_lr:.2e}"])
            pbar.set_postfix(loss=f"{mean_loss:.4f}", img_s=f"{ips:.0f}")
            run_loss.zero_()
            n_since = 0
        if step % tc["sample_every"] == 0 or step == tc["max_steps"]:
            save_samples(ema, vae, out / f"samples_{step:06d}.png", n_cls, lat, device, mc["latent_scale"], bank.norm)
        out_of_time = args.time_limit_min is not None and (time.time() - t0) / 60 > args.time_limit_min
        if out_of_time and step % tc["save_every"] != 0 and step != tc["max_steps"]:
            save_state()
            ema.save_pretrained(out / "latest")
            save_latent_norm(bank.norm, out / "latest")
            print(f"\nLímite de tiempo ({args.time_limit_min:.0f} min) alcanzado en el paso {step}: estado guardado. "
                  "Vuelve a lanzar con --resume para continuar.")
            break
        if step % tc["save_every"] == 0 or step == tc["max_steps"]:
            save_state()
            with open(out / "train_profile_partial.txt", "a") as f:  # sobrevive a desconexiones
                el = time.time() - t0
                f.write(f"paso={step} s/paso={el / max(step - start_step, 1):.3f} "
                        f"VRAM_pico={torch.cuda.max_memory_allocated() / 1e9 if device.type == 'cuda' else float('nan'):.2f} GB\n")
            tag = "final" if step == tc["max_steps"] else f"step_{step:06d}"
            ema.save_pretrained(out / tag)
            save_latent_norm(bank.norm, out / tag)
            if out_of_time:
                print(f"\nLímite de tiempo alcanzado en el paso {step}: estado guardado. Relanza con --resume.")
                break

    el = time.time() - t0
    done = max(step - start_step, 1)
    vram = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else float("nan")
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)
    msg = (f"gpu={gpu} pasos={done} tiempo={el / 60:.1f} min  s/paso={el / done:.3f}  "
           f"img/s={done * bs * accum / el:.0f}  VRAM_pico={vram:.2f} GB")
    print(msg)
    with open(out / "train_profile.txt", "a") as f:
        f.write(msg + "\n")


if __name__ == "__main__":
    main()
