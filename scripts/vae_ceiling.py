"""Fase 1 (investigación): ¿qué autocodificador tiene el mejor "techo" de calidad para H&E?

Para cada VAE candidato se codifican y decodifican los MISMOS parches reales del holdout (sin
generador) y se guardan como si fueran una galería, para evaluarlos después con evaluate.py.
El resultado de cada VAE es la mejor calidad que podría alcanzar un generador en su espacio latente:
si el techo no supera los objetivos del enunciado, ningún entrenamiento con ese VAE los superará.

Además se mide, para decidir si un VAE es viable en una T4:
  * PSNR medio de la reconstrucción (nitidez píxel a píxel; más alto es mejor),
  * velocidad de codificación y decodificación (img/s) y VRAM pico,
  * canales del latente y media/desviación por canal (para fijar la normalización si se elige).

Candidatos (los que no se puedan descargar, p. ej. por ser modelos con acceso restringido en
Hugging Face sin HF_TOKEN, se omiten con un aviso y el resto continúa):
  sd_ema  stabilityai/sd-vae-ft-ema                       4 canales (el actual de run01/run02)
  sd_mse  stabilityai/sd-vae-ft-mse                       4 canales
  sdxl    madebyollin/sdxl-vae-fp16-fix                   4 canales
  flux    black-forest-labs/FLUX.1-schnell  (vae)        16 canales
  sd3     stabilityai/stable-diffusion-3-medium-diffusers (vae)  16 canales (acceso restringido)

Uso:
    python scripts/vae_ceiling.py --config configs/run02.yaml --vaes sd_ema sd_mse sdxl flux sd3
    python scripts/evaluate.py --config configs/run02.yaml --fake_dir outputs/vae_ceiling/flux --tag techo_flux
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from torch.utils.data import DataLoader, Subset
from torchvision.utils import save_image
from tqdm import tqdm

from luad_gen.data import LUADPatches
from luad_gen.utils import get_device, load_config, set_seed

CANDIDATES = {
    "sd_ema": ("stabilityai/sd-vae-ft-ema", None),
    "sd_mse": ("stabilityai/sd-vae-ft-mse", None),
    "sdxl": ("madebyollin/sdxl-vae-fp16-fix", None),
    "flux": ("black-forest-labs/FLUX.1-schnell", "vae"),
    "sd3": ("stabilityai/stable-diffusion-3-medium-diffusers", "vae"),
}


def load_vae(repo: str, subfolder: str | None, device):
    from diffusers import AutoencoderKL

    kw = {"subfolder": subfolder} if subfolder else {}
    vae = AutoencoderKL.from_pretrained(repo, **kw).to(device).eval()
    vae.requires_grad_(False)
    return vae


def psnr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """PSNR por imagen, con imágenes en [0, 1]."""
    mse = ((a - b) ** 2).flatten(1).mean(1).clamp_min(1e-10)
    return 10 * torch.log10(1.0 / mse)


@torch.no_grad()
def roundtrip(vae, x: torch.Tensor, device, use_fp16: bool):
    """Codifica (media del posterior) y decodifica. Si FP16 da NaN/inf, repite el lote en FP32."""
    def run(fp16: bool):
        with torch.autocast(device.type, dtype=torch.float16, enabled=fp16):
            z = vae.encode(x).latent_dist.mean
            rec = vae.decode(z).sample
        return z.float(), rec.float()

    z, rec = run(use_fp16)
    fallback = False
    if use_fp16 and not (torch.isfinite(rec).all() and torch.isfinite(z).all()):
        z, rec = run(False)
        fallback = True
    return z, rec.clamp(-1, 1), fallback


@torch.no_grad()
def time_it(fn, device, reps: int = 3):
    """Tiempo medio de fn() sincronizando la GPU (el trabajo en GPU es asíncrono)."""
    fn()  # calentamiento (cuDNN elige algoritmos)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t = time.time()
    for _ in range(reps):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.time() - t) / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/run02.yaml")
    ap.add_argument("--vaes", nargs="+", default=list(CANDIDATES))
    ap.add_argument("--n_per_class", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--out", default="outputs/vae_ceiling")
    ap.add_argument("--results", default="results/vae_ceiling.json")
    ap.add_argument("--figure", default="report/figures/vae_ceiling_compare.png")
    args = ap.parse_args()

    cfg = load_config(args.config)
    dc = cfg["data"]
    set_seed(cfg["seed"])
    device = get_device()
    use_fp16 = device.type == "cuda"

    # Mismos parches para todos los VAE (mismo muestreo con semilla que vae_recon.py)
    subsets = {}
    for c in dc["classes"]:
        ds = LUADPatches(Path(dc["processed_dir"]) / "holdout", [c], dc["image_size"], augment=False)
        g = torch.Generator().manual_seed(cfg["seed"])
        subsets[c] = Subset(ds, torch.randperm(len(ds), generator=g)[: args.n_per_class].tolist())

    results = {}
    if Path(args.results).exists():
        results = json.loads(Path(args.results).read_text())
    # Columna "real" de la figura: los 2 primeros parches de cada clase (los mismos que verá cada VAE)
    fig_cols = {"real": [next(iter(DataLoader(s, batch_size=2)))[0].float() * 0.5 + 0.5 for s in subsets.values()]}

    for name in args.vaes:
        repo, sub = CANDIDATES[name]
        print(f"\n=== {name}: {repo}{'/' + sub if sub else ''}")
        try:
            vae = load_vae(repo, sub, device)
        except Exception as e:  # modelo restringido, sin red, etc.
            print(f"  OMITIDO: no se pudo cargar ({type(e).__name__}: {str(e)[:200]})")
            results[name] = {"repo": repo, "error": f"{type(e).__name__}: {str(e)[:300]}"}
            continue
        n_params = sum(p.numel() for p in vae.parameters()) / 1e6
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        psnrs, fallbacks, ch_sum, ch_sq, ch_n, fig_imgs = {}, 0, None, None, 0, []
        for c, sub_ds in subsets.items():
            (Path(args.out) / name / c).mkdir(parents=True, exist_ok=True)
            vals, k = [], 0
            for x, _ in tqdm(DataLoader(sub_ds, batch_size=args.batch_size, num_workers=dc["num_workers"]),
                             desc=f"{name}/{c}"):
                x = x.to(device)
                z, rec, fb = roundtrip(vae, x, device, use_fp16)
                fallbacks += int(fb)
                img_r, img_x = rec * 0.5 + 0.5, x.float() * 0.5 + 0.5
                vals.append(psnr(img_r, img_x).cpu())
                zc = z.transpose(0, 1).flatten(1)  # (C, B·H·W)
                ch_sum = zc.sum(1) if ch_sum is None else ch_sum + zc.sum(1)
                ch_sq = (zc ** 2).sum(1) if ch_sq is None else ch_sq + (zc ** 2).sum(1)
                ch_n += zc.shape[1]
                if k == 0:
                    fig_imgs.append(img_r[:2].cpu())
                for j, im in enumerate(img_r):
                    save_image(im, Path(args.out) / name / c / f"{c}_{k + j:04d}.png")
                k += x.shape[0]
            psnrs[c] = float(torch.cat(vals).mean())
        fig_cols[name] = fig_imgs

        # Velocidad con un lote fijo de 16 imágenes
        xb = next(iter(DataLoader(subsets[dc["classes"][0]], batch_size=16)))[0].to(device)
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=use_fp16):
            zb = vae.encode(xb).latent_dist.mean
            t_enc = time_it(lambda: vae.encode(xb).latent_dist.mean, device)
            t_dec = time_it(lambda: vae.decode(zb).sample, device)
        mean = ch_sum / ch_n
        std = (ch_sq / ch_n - mean ** 2).clamp_min(0).sqrt()
        results[name] = {
            "repo": repo, "subfolder": sub, "params_M": round(n_params, 1),
            "latent_channels": int(zb.shape[1]), "latent_hw": list(zb.shape[2:]),
            "psnr_mean": round(sum(psnrs.values()) / len(psnrs), 2),
            "psnr_por_clase": {c: round(v, 2) for c, v in psnrs.items()},
            "encode_img_s": round(16 / t_enc, 1), "decode_img_s": round(16 / t_dec, 1),
            "vram_pico_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else None,
            "lotes_fp32_por_nan": fallbacks,
            "latente_media_por_canal": [round(v, 4) for v in mean.tolist()],
            "latente_desv_por_canal": [round(v, 4) for v in std.tolist()],
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
        }
        r = results[name]
        print(f"  {r['latent_channels']} canales | PSNR {r['psnr_mean']} dB | codifica {r['encode_img_s']} img/s | "
              f"decodifica {r['decode_img_s']} img/s | VRAM {r['vram_pico_gb']} GB | lotes FP32 por NaN: {fallbacks}")
        del vae
        if device.type == "cuda":
            torch.cuda.empty_cache()

    Path(args.results).parent.mkdir(parents=True, exist_ok=True)
    Path(args.results).write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nResultados -> {args.results}")

    # Figura: por clase 2 filas; columnas = real + cada VAE cargado
    cols = [k for k in fig_cols if fig_cols[k]]
    if len(cols) > 1:
        rows = []
        for ci in range(len(subsets)):
            for j in range(2):
                for k in cols:
                    rows.append(fig_cols[k][ci][j])
        Path(args.figure).parent.mkdir(parents=True, exist_ok=True)
        save_image(torch.stack(rows), args.figure, nrow=len(cols), padding=2, pad_value=1.0)
        print(f"Figura (columnas: {', '.join(cols)}) -> {args.figure}")


if __name__ == "__main__":
    main()
