"""Precalcula los latentes del VAE para todos los parches de entrenamiento (se hace UNA vez).

Por qué (sección de profiling del informe):
  En la prueba de humo cada paso tardaba ~2,5 s: el VAE volvía a codificar 64 imágenes 256×256 en cada
  paso (siempre las mismas). El encoder del VAE va a ~30 img/s en una T4 (medido: con 8 orientaciones y
  una sola lectura de cada PNG la velocidad no cambia, así que el límite es la GPU y no la CPU), es decir,
  ~2,1 s de cada paso. Codificando una sola vez, el entrenamiento solo mueve latentes 32×32×4 que caben
  enteros en la memoria de la GPU y además desaparece la lectura de disco del bucle.

Se guarda la media y la desviación del VAE (no una muestra), así en cada paso se puede volver a
muestrear z = μ + σ·ε, igual que si se codificara de nuevo.

Uso:
    python scripts/encode_latents.py --config configs/default.yaml [--out data/latents_train.pt]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from luad_gen.data import LUADPatches, dihedral
from luad_gen.model import build_vae
from luad_gen.utils import get_device, load_config, set_seed


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default=None)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--orientations", type=int, choices=[1, 8], default=None,
                    help="8 = codificar las 8 simetrías de cada parche girando la IMAGEN (run02)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    dc, mc = cfg["data"], cfg["model"]
    out = Path(args.out or dc["latent_cache"])
    n_or = args.orientations or dc.get("orientations", 1)
    set_seed(cfg["seed"])
    device = get_device()

    ds = LUADPatches(Path(dc["processed_dir"]) / "train", dc["classes"], dc["image_size"], augment=False)
    print("Parches por clase:", ds.class_counts())
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=dc["num_workers"],
                    pin_memory=device.type == "cuda")
    vae = build_vae(mc["vae"], device)
    use_fp16 = device.type == "cuda"

    # Reserva previa (N, O, 4, h, w) en fp16: con 8 orientaciones son ~3,2 GB y así no se duplica la
    # memoria al concatenar.
    lat = dc["image_size"] // 8
    mean_all = torch.empty((len(ds), n_or, 4, lat, lat), dtype=torch.float16)
    std_all = torch.empty_like(mean_all)
    labels = torch.empty(len(ds), dtype=torch.long)
    i = 0
    t0 = time.time()
    for x, y in tqdm(dl, desc=f"codificando x{n_or}"):
        x = x.to(device, non_blocking=True)  # cada PNG se lee UNA vez; los giros se hacen en la GPU
        b = x.shape[0]
        for o in range(n_or):
            xo = dihedral(x, torch.full((b,), o, device=device))
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_fp16):
                dist = vae.encode(xo).latent_dist
            mean_all[i:i + b, o] = dist.mean.half().cpu()
            std_all[i:i + b, o] = dist.std.half().cpu()
        labels[i:i + b] = y
        i += b
    elapsed = time.time() - t0

    if n_or == 1:  # formato run01 (N, 4, h, w)
        mean_all, std_all = mean_all[:, 0], std_all[:, 0]
    bank = {
        "mean": mean_all, "std": std_all, "labels": labels, "orientations": n_or,
        "classes": dc["classes"], "latent_scale": mc["latent_scale"], "vae": mc["vae"],
        "files": [str(p.relative_to(ds.root)) for p, _ in ds.samples],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bank, out)
    mb = (bank["mean"].numel() + bank["std"].numel()) * 2 / 1e6
    n_enc = len(ds) * n_or
    print(f"{len(ds)} parches x {n_or} orientaciones = {n_enc} codificaciones en {elapsed:.0f} s "
          f"({n_enc / elapsed:.0f} img/s) -> {out} ({mb:.0f} MB)")
    if not torch.isfinite(bank["mean"].float()).all():
        sys.exit("ERROR: hay NaN/inf en los latentes (VAE en fp16). Repite con CUDA desactivando autocast.")


if __name__ == "__main__":
    main()
