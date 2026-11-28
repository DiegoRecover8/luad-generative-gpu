"""Resumen de la fase 1: techo de cada VAE y sesgo de las métricas con el tamaño de muestra.

Lee results/metrics.csv (evaluate.py) y results/vae_ceiling.json (vae_ceiling.py) y escribe
results/fase1_resumen.md con tablas listas para pegar.

Uso:
    python scripts/summarize_fase1.py
"""
import json
from pathlib import Path

import pandas as pd

m = pd.read_csv("results/metrics.csv")
g = m[m["clase"] == "GLOBAL"].drop_duplicates("tag", keep="last").set_index("tag")
info = json.loads(Path("results/vae_ceiling.json").read_text()) if Path("results/vae_ceiling.json").exists() else {}

lines = ["# Fase 1: resumen", "", "## Techo de cada VAE (reales del holdout reconstruidos, GLOBAL)", "",
         "| VAE | Canales | PSNR (dB) | FID | KID×1000 | Precision | Recall | DCR | Codifica img/s | Decodifica img/s | VRAM |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
for name, r in info.items():
    tag = f"techo_{name}"
    if "error" in r:
        lines.append(f"| {name} | — | — | omitido: {r['error'][:60]} |||||||| ")
        continue
    row = g.loc[tag] if tag in g.index else None
    f = (lambda c, d=1: f"{row[c]:.{d}f}" if row is not None else "—")
    lines.append(f"| {name} | {r['latent_channels']} | {r['psnr_mean']} | {f('FID')} | {f('KIDx1000')} | "
                 f"{f('precision', 3)} | {f('recall', 3)} | {f('DCR_ratio', 2)} | {r['encode_img_s']} | "
                 f"{r['decode_img_s']} | {r['vram_pico_gb']} GB |")

lines += ["", "## Sesgo con el tamaño de muestra (run02, 50 pasos, misma generación)", "",
          "| Evaluación | Imágenes/clase | FID global | KID×1000 | Precision | Recall |", "|---|---|---|---|---|---|"]
for tag, n in (("run02_n200", 200), ("run02_n1000", 1000)):
    if tag in g.index:
        r = g.loc[tag]
        lines.append(f"| {tag} | {n} | {r['FID']:.1f} | {r['KIDx1000']:.1f} | {r['precision']:.3f} | {r['recall']:.3f} |")
per = m[m["tag"].isin(["run02_n200", "run02_n1000"]) & (m["clase"] != "GLOBAL")]
if len(per):
    lines += ["", "FID por clase:", "", "| Clase | n=200 | n=1000 |", "|---|---|---|"]
    p = per.drop_duplicates(["tag", "clase"], keep="last").pivot(index="clase", columns="tag", values="FID")
    for c, r in p.iterrows():
        lines.append(f"| {c} | {r.get('run02_n200', float('nan')):.1f} | {r.get('run02_n1000', float('nan')):.1f} |")

txt = "\n".join(lines) + "\n"
Path("results/fase1_resumen.md").write_text(txt)
print(txt)
