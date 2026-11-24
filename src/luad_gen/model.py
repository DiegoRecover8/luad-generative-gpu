"""Modelo: Latent Diffusion / Flow Matching condicionado por clase.

Idea (para explicarla en el informe):
  1. Un VAE preentrenado y CONGELADO comprime cada parche 256x256x3 a un latente 32x32x4
     (48x menos datos -> entrenamiento mucho más barato en GPU).
  2. Un UNet aprende, dado un latente con ruido, la dirección para quitar el ruido,
     condicionado por la etiqueta del patrón (0..4). La clase extra (=5) es la "nula"
     y se usa para classifier-free guidance.
  3. Para generar: se parte de ruido gaussiano y se integra en 10-50 pasos -> VAE decoder -> imagen.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from diffusers import AutoencoderKL, UNet2DModel

NORM_FILE = "latent_norm.json"


def save_latent_norm(norm: dict | None, folder) -> None:
    """Guarda la normalización por canal junto al checkpoint (necesaria para decodificar)."""
    if norm is not None:
        Path(folder).mkdir(parents=True, exist_ok=True)
        (Path(folder) / NORM_FILE).write_text(json.dumps(norm, indent=2))


def load_latent_norm(folder) -> dict | None:
    p = Path(folder) / NORM_FILE
    return json.loads(p.read_text()) if p.exists() else None


def denormalize(z: torch.Tensor, norm: dict | None) -> torch.Tensor:
    """Deshace latent_norm='channel': z_vae = z·σ_c + μ_c. Sin normalización, no hace nada."""
    if norm is None:
        return z
    shift = torch.tensor(norm["shift"], device=z.device, dtype=z.dtype).view(1, -1, 1, 1)
    scale = torch.tensor(norm["scale"], device=z.device, dtype=z.dtype).view(1, -1, 1, 1)
    return z * scale + shift


def build_vae(name: str, device) -> AutoencoderKL:
    vae = AutoencoderKL.from_pretrained(name).to(device)
    vae.requires_grad_(False)
    vae.eval()
    return vae


def build_unet(cfg: dict, n_classes: int) -> UNet2DModel:
    ch = cfg["model"]["unet_channels"]
    return UNet2DModel(
        sample_size=cfg["data"]["image_size"] // 8,
        in_channels=4,
        out_channels=4,
        block_out_channels=ch,
        layers_per_block=cfg["model"]["layers_per_block"],
        down_block_types=["DownBlock2D"] + ["AttnDownBlock2D"] * (len(ch) - 1),
        up_block_types=["AttnUpBlock2D"] * (len(ch) - 1) + ["UpBlock2D"],
        num_class_embeds=n_classes + 1,  # +1 = clase nula (CFG)
    )


@torch.no_grad()
def encode(vae: AutoencoderKL, x: torch.Tensor, scale: float) -> torch.Tensor:
    return vae.encode(x).latent_dist.sample() * scale


@torch.no_grad()
def decode(vae: AutoencoderKL, z: torch.Tensor, scale: float, chunk: int = 8) -> torch.Tensor:
    """Decodifica por trozos: el bloque de atención del decoder reserva varios GB de golpe con lotes
    grandes (los avisos de OOM de la prueba de humo salían de aquí)."""
    outs = [vae.decode(part / scale).sample.clamp(-1, 1) for part in z.split(chunk)]
    return torch.cat(outs)


# ---------------------------------------------------------------- Flow Matching (Rectified Flow)
def sample_t(n: int, device, mode: str = "uniform") -> torch.Tensor:
    """Instantes t ∈ (0,1) para el entrenamiento.

    - "uniform":      t ~ U(0,1). Todos los niveles de ruido pesan igual.
    - "logit_normal": t = sigmoid(N(0,1)). Concentra el entrenamiento en t intermedios, donde la tarea
                      es más difícil y se decide la estructura; los extremos (casi ruido o casi imagen)
                      son fáciles. Es la elección de Stable Diffusion 3 (Esser et al., 2024) para
                      Rectified Flow, con mejor FID que el uniforme.
    """
    if mode == "logit_normal":
        return torch.sigmoid(torch.randn(n, device=device))
    return torch.rand(n, device=device)


def flow_matching_loss(unet, z0: torch.Tensor, y: torch.Tensor, t_sampling: str = "uniform") -> torch.Tensor:
    """x_t = (1-t)·z0 + t·ruido ; el modelo predice la velocidad v = ruido - z0."""
    noise = torch.randn_like(z0)
    t = sample_t(z0.shape[0], z0.device, t_sampling)
    tt = t.view(-1, 1, 1, 1)
    xt = (1 - tt) * z0 + tt * noise
    v_pred = unet(xt, t * 999, class_labels=y).sample
    return torch.nn.functional.mse_loss(v_pred.float(), (noise - z0).float())


@torch.no_grad()
def flow_matching_sample(unet, y: torch.Tensor, shape, steps: int, guidance: float, null_id: int):
    """Integración de la ODE con Euler desde t=1 (ruido) hasta t=0 (dato)."""
    x = torch.randn(shape, device=y.device)
    ts = torch.linspace(1.0, 0.0, steps + 1, device=y.device)
    y_null = torch.full_like(y, null_id)
    use_cfg = guidance != 1.0
    if use_cfg:
        # Las dos predicciones de CFG (con clase y con clase nula) van en UN solo lote de 2B:
        # un único lanzamiento de la red ocupa mejor la GPU que dos lotes seguidos de tamaño B.
        y_both = torch.cat([y, y_null])
    for i in range(steps):
        t, t_next = ts[i], ts[i + 1]
        if use_cfg:
            tb = t.expand(2 * x.shape[0]) * 999
            v_c, v_u = unet(torch.cat([x, x]), tb, class_labels=y_both).sample.chunk(2)
            v = v_u + guidance * (v_c - v_u)
        else:
            v = unet(x, t.expand(x.shape[0]) * 999, class_labels=y).sample
        x = x + (t_next - t) * v
    return x
