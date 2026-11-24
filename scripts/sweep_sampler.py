"""Compara configuraciones de muestreo SIN reentrenar: pasos de la ODE × escala de guidance.

Todas las configuraciones parten del MISMO ruido inicial, así que las diferencias entre paneles se
deben solo a la configuración. Cada panel: 5 filas (una por clase) × 4 columnas.

Qué mirar:
  * steps 20 -> 50: si los núcleos ganan nitidez, el integrador de Euler con pocos pasos estaba
    emborronando (y hay un compromiso velocidad/calidad que cuantificar en el profiling).
  * guidance 1 -> 3: más guía = patrones más marcados y "típicos", pero menos variedad y, si es
    excesiva, colores saturados. Es el equilibrio precision/recall del informe.

Uso:
    python scripts/sweep_sampler.py --checkpoint RUTA/final
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from diffusers import UNet2DModel
from PIL import Image, ImageDraw
from torchvision.utils import make_grid

from luad_gen.model import build_vae, decode, denormalize, flow_matching_sample, load_latent_norm
from luad_gen.utils import get_device, load_config, set_seed


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--steps", type=int, nargs="+", default=[20, 50])
    ap.add_argument("--guidance", type=float, nargs="+", default=[1.0, 2.0, 3.0])
    ap.add_argument("--out", default="report/figures/sweep_sampler.png")
    args = ap.parse_args()

    cfg = load_config(args.config)
    dc, mc = cfg["data"], cfg["model"]
    set_seed(cfg["seed"])
    device = get_device()
    vae = build_vae(mc["vae"], device)
    ckpt = args.checkpoint or cfg["sample"]["checkpoint"]
    unet = UNet2DModel.from_pretrained(ckpt).to(device).eval()
    norm = load_latent_norm(ckpt)
    n_cls, lat = len(dc["classes"]), dc["image_size"] // 8
    y = torch.arange(n_cls, device=device).repeat_interleave(4)
    use_fp16 = device.type == "cuda"

    panels = []
    for s in args.steps:
        for g in args.guidance:
            torch.manual_seed(cfg["seed"])  # mismo ruido inicial en todos los paneles
            t = time.time()
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_fp16):
                z = flow_matching_sample(unet, y, (len(y), 4, lat, lat), s, g, n_cls)
                imgs = decode(vae, denormalize(z, norm), mc["latent_scale"]).float() * 0.5 + 0.5
            grid = make_grid(imgs, nrow=4, padding=2, pad_value=1.0)
            arr = (grid.permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
            im = Image.fromarray(arr).resize((arr.shape[1] // 2, arr.shape[0] // 2))
            canvas = Image.new("RGB", (im.width, im.height + 24), "white")
            canvas.paste(im, (0, 24))
            ImageDraw.Draw(canvas).text((6, 6), f"pasos={s}  guidance={g:g}  ({time.time() - t:.1f} s)", fill="black")
            panels.append(canvas)
            print(f"pasos={s} guidance={g:g} listo")

    cols = len(args.guidance)
    w, h = panels[0].size
    sheet = Image.new("RGB", (cols * (w + 10), len(args.steps) * (h + 10)), "white")
    for i, p in enumerate(panels):
        sheet.paste(p, ((i % cols) * (w + 10), (i // cols) * (h + 10)))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    print(f"Comparativa -> {args.out}  (filas de paneles: pasos {args.steps}; columnas: guidance {args.guidance})")


if __name__ == "__main__":
    main()
