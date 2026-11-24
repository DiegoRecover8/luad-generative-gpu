"""Carga de parches ANORAK ya preparados.

Estructura esperada (la genera scripts/prepare_data.py):

    data/processed/
        train/<clase>/*.png
        holdout/<clase>/*.png
"""
from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def build_transforms(image_size: int, augment: bool = True):
    # Aumentos "seguros" en histología: flips y rotaciones de 90º (el tejido no tiene orientación).
    # Se normaliza a [-1, 1], que es el rango que espera el VAE.
    aug = [
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomChoice([transforms.RandomRotation((a, a)) for a in (0, 90, 180, 270)]),
    ] if augment else []
    return transforms.Compose(
        [transforms.Resize(image_size), *aug, transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)]
    )


def dihedral(x: torch.Tensor, code: torch.Tensor) -> torch.Tensor:
    """Aplica a cada elemento del lote (B,C,H,W) una de las 8 simetrías del cuadrado.

    code ∈ {0..7}: bit 0 = voltear vertical, bit 1 = voltear horizontal, bit 2 = transponer.
    Sirve igual para imágenes que para latentes (opera sobre las dos últimas dimensiones).
    """
    c = code.view(-1, 1, 1, 1)
    x = torch.where(c % 2 == 1, x.flip(2), x)
    x = torch.where((c // 2) % 2 == 1, x.flip(3), x)
    return torch.where((c // 4) % 2 == 1, x.transpose(2, 3), x)


class LatentBank:
    """Latentes precalculados (scripts/encode_latents.py), residentes ENTEROS en la memoria de la GPU.

    Cada lote se forma con índices aleatorios sobre la GPU: no hay DataLoader, ni lectura de disco,
    ni trabajo de CPU dentro del bucle de entrenamiento.

    Dos formatos de banco:
      * mean/std de forma (N, C, H, W): una orientación por parche (run01). El aumento se hace girando
        el LATENTE, lo que resultó ser incorrecto (vae_recon --compare_aug: FID 33 -> 237).
      * mean/std de forma (N, O, C, H, W): O orientaciones codificadas desde la IMAGEN girada (run02).
        Cada muestra elige una orientación al azar; el latente nunca se transforma.

    latent_norm="channel": cada canal se normaliza a media 0 y desviación 1 (estadísticas del banco),
    para que los datos tengan la misma escala que el ruido N(0,1) del que parte Flow Matching.
    `self.norm` guarda shift/scale para deshacerlo antes de decodificar (model.denormalize).
    """

    def __init__(self, path: str | Path, device, class_balance: str = "sqrt", latent_norm: str = "none"):
        bank = torch.load(path, map_location="cpu")
        self.classes = bank["classes"]
        self.scale = bank["latent_scale"]
        mean, std = bank["mean"], bank["std"]
        if mean.dim() == 4:  # formato run01: una sola orientación
            mean, std = mean[:, None], std[:, None]
        self.n_orient = mean.shape[1]
        self.norm = self._channel_stats(mean, std) if latent_norm == "channel" else None
        self.mean = mean.to(device)
        self.std = std.to(device)
        self.labels = bank["labels"].long().to(device)
        counts = torch.bincount(self.labels, minlength=len(self.classes)).float()
        power = {"none": 0.0, "sqrt": 0.5, "inverse": 1.0}[class_balance]
        self.weights = counts[self.labels] ** -power  # ver LUADPatches.sample_weights
        self.counts = {c: int(n) for c, n in zip(self.classes, counts.tolist())}
        if self.norm is not None:
            self._shift = torch.tensor(self.norm["shift"], device=device).view(1, -1, 1, 1)
            self._div = torch.tensor(self.norm["scale"], device=device).view(1, -1, 1, 1)

    def _channel_stats(self, mean: torch.Tensor, std: torch.Tensor, chunk: int = 1024) -> dict:
        """Media y desviación por canal de z = (μ + σ·ε)·scale, por trozos para no agotar la RAM.

        Var(z) = Var(μ·s) + E[(σ·s)²]  (la parte aleatoria del VAE también aporta varianza).
        """
        C = mean.shape[2]
        n = 0
        s1, s2, sv = (torch.zeros(C, dtype=torch.float64) for _ in range(3))
        for i in range(0, mean.shape[0], chunk):
            # (b, O, C, H, W) -> (C, b·O·H·W)
            m = mean[i:i + chunk].double().movedim(2, 0).reshape(C, -1) * self.scale
            v = (std[i:i + chunk].double().movedim(2, 0).reshape(C, -1) * self.scale) ** 2
            n += m.shape[1]
            s1 += m.sum(1)
            s2 += (m ** 2).sum(1)
            sv += v.sum(1)
        mu = s1 / n
        var = s2 / n - mu ** 2 + sv / n
        return {"shift": mu.tolist(), "scale": var.sqrt().tolist()}

    def __len__(self) -> int:
        return len(self.labels)

    def sample(self, batch_size: int, generator=None):
        idx = torch.multinomial(self.weights, batch_size, replacement=True, generator=generator)
        if self.n_orient > 1:
            # run02: orientación elegida entre las codificadas desde la imagen girada (correcto)
            o = torch.randint(0, self.n_orient, (batch_size,), device=idx.device)
            mean, std = self.mean[idx, o].float(), self.std[idx, o].float()
            z = (mean + std * torch.randn_like(mean)) * self.scale
        else:
            mean, std = self.mean[idx, 0].float(), self.std[idx, 0].float()
            z = (mean + std * torch.randn_like(mean)) * self.scale
            # run01: aumento girando el LATENTE. Incorrecto: el VAE no es equivariante a giros
            # (vae_recon --compare_aug). Se conserva solo para reproducir run01.
            z = dihedral(z, torch.randint(0, 8, (batch_size,), device=z.device))
        if self.norm is not None:
            z = (z - self._shift) / self._div
        return z, self.labels[idx]


class LUADPatches(Dataset):
    def __init__(self, root: str | Path, classes: list[str], image_size: int = 256, augment: bool = True):
        self.root = Path(root)
        self.classes = classes
        self.tf = build_transforms(image_size, augment)
        self.samples: list[tuple[Path, int]] = []
        for idx, c in enumerate(classes):
            files = sorted(p for p in (self.root / c).glob("*") if p.suffix.lower() in IMG_EXTS)
            self.samples += [(p, idx) for p in files]
        if not self.samples:
            raise FileNotFoundError(f"No hay imágenes en {self.root}. ¿Has ejecutado scripts/prepare_data.py?")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        img = Image.open(path).convert("RGB")
        return self.tf(img), label

    def class_counts(self) -> dict[str, int]:
        counts = {c: 0 for c in self.classes}
        for _, y in self.samples:
            counts[self.classes[y]] += 1
        return counts

    def sample_weights(self, mode: str = "sqrt"):
        """Pesos de muestreo por parche para compensar el desbalanceo de clases.

        - "none":    cada clase se ve en proporción a su tamaño (micropapilar ≈ 2 %).
        - "inverse": todas las clases por igual; un parche micropapilar se repite ~16x más
                     que uno sólido -> riesgo alto de MEMORIZAR la clase rara.
        - "sqrt":    término medio (peso ∝ 1/√n): micropapilar pasa de ~2 % a ~7 % de los
                     ejemplos y solo se repite ~4x más que sólido. Es el valor por defecto.
        """
        counts = self.class_counts()
        power = {"none": 0.0, "sqrt": 0.5, "inverse": 1.0}[mode]
        return [counts[self.classes[y]] ** -power for _, y in self.samples]
