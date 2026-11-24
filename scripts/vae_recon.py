"""Techo de calidad del VAE: codifica y decodifica parches REALES del holdout (sin generador).

Pregunta que responde: ¿el emborronado de las muestras viene del VAE o del generador?
  * Si las reconstrucciones ya pierden nitidez en los núcleos, ningún generador que trabaje en este
    espacio latente podrá superarlo -> el límite es el VAE.
  * Si las reconstrucciones son nítidas, el margen de mejora está en el generador.
El FID de las reconstrucciones frente a los reales es el MEJOR FID alcanzable con este VAE.

--compare_aug: comprueba si girar/voltear el LATENTE (como hace el entrenamiento de run01) equivale a
girar/voltear la IMAGEN. Con la misma transformación por parche genera dos conjuntos:
    outputs/vae_recon_imgaug : decode(encode(T(x)))   -> aumento en el espacio de la imagen (correcto)
    outputs/vae_recon_lataug : decode(T(encode(x)))   -> aumento en el espacio latente (run01)
Si el FID de `lataug` es claramente peor, el modelo se entrenó con latentes que el decoder no
convierte en tejido realista.

Uso:
    python scripts/vae_recon.py --config configs/default.yaml
    python scripts/vae_recon.py --config configs/default.yaml --compare_aug
    python scripts/evaluate.py --config configs/default.yaml --fake_dir outputs/vae_recon_imgaug --tag techo_imgaug
    python scripts/evaluate.py --config configs/default.yaml --fake_dir outputs/vae_recon_lataug --tag techo_lataug
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from luad_gen.data import LUADPatches, dihedral
from luad_gen.model import build_vae, decode
from luad_gen.utils import get_device, load_config, set_seed


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--n_per_class", type=int, default=200, help="como la galería, para comparar FID en igualdad")
    ap.add_argument("--out", default="outputs/vae_recon")
    ap.add_argument("--figure", default=None)
    ap.add_argument("--compare_aug", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    dc, mc = cfg["data"], cfg["model"]
    set_seed(cfg["seed"])
    device = get_device()
    vae = build_vae(mc["vae"], device)
    use_fp16 = device.type == "cuda"
    scale = mc["latent_scale"]

    def enc(x):
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_fp16):
            return vae.encode(x).latent_dist.mean * scale

    def dec(z):
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_fp16):
            return decode(vae, z, scale).float() * 0.5 + 0.5

    if args.compare_aug:
        outs = {"imgaug": Path("outputs/vae_recon_imgaug"), "lataug": Path("outputs/vae_recon_lataug")}
        figure = Path(args.figure or "report/figures/vae_recon_aug.png")
    else:
        outs = {"plain": Path(args.out)}
        figure = Path(args.figure or "report/figures/vae_recon.png")

    rows = []
    for c in dc["classes"]:
        ds = LUADPatches(Path(dc["processed_dir"]) / "holdout", [c], dc["image_size"], augment=False)
        g = torch.Generator().manual_seed(cfg["seed"])
        idx = torch.randperm(len(ds), generator=g)[: args.n_per_class].tolist()
        for o in outs.values():
            (o / c).mkdir(parents=True, exist_ok=True)
        k = 0
        for x, _ in tqdm(DataLoader(torch.utils.data.Subset(ds, idx), batch_size=32,
                                    num_workers=dc["num_workers"]), desc=c):
            x = x.to(device)
            if args.compare_aug:
                # transformaciones distintas de la identidad (1..7), las mismas para ambos conjuntos
                code = torch.randint(1, 8, (x.shape[0],), generator=g).to(device)
                imgs = {"imgaug": dec(enc(dihedral(x, code))), "lataug": dec(dihedral(enc(x), code))}
                ref = dihedral(x, code).float() * 0.5 + 0.5
            else:
                imgs = {"plain": dec(enc(x))}
                ref = x.float() * 0.5 + 0.5
            if k == 0:
                rows.append(ref[:4])
                rows.extend(v[:4] for v in imgs.values())
            for name, batch in imgs.items():
                for j, img in enumerate(batch):
                    save_image(img, outs[name] / c / f"{c}_{k + j:04d}.png")
            k += x.shape[0]
        print(f"{c}: {k} reconstrucciones")

    figure.parent.mkdir(parents=True, exist_ok=True)
    save_image(torch.cat(rows), figure, nrow=4, padding=2, pad_value=1.0)
    legend = ("real transformado / imagen transformada→VAE / latente transformado→decoder"
              if args.compare_aug else "real / reconstrucción")
    print(f"Figura ({legend}, por clase) -> {figure}")


if __name__ == "__main__":
    main()
