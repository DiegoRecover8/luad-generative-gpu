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
    """

    def __init__(self, path: str | Path, device, class_balance: str = "sqrt"):
        bank = torch.load(path, map_location="cpu")
        self.classes = bank["classes"]
        self.scale = bank["latent_scale"]
        self.mean = bank["mean"].to(device)
        self.std = bank["std"].to(device)
        self.labels = bank["labels"].long().to(device)
        counts = torch.bincount(self.labels, minlength=len(self.classes)).float()
        power = {"none": 0.0, "sqrt": 0.5, "inverse": 1.0}[class_balance]
        self.weights = counts[self.labels] ** -power  # ver LUADPatches.sample_weights
        self.counts = {c: int(n) for c, n in zip(self.classes, counts.tolist())}

    def __len__(self) -> int:
        return len(self.labels)

    def sample(self, batch_size: int, generator=None):
        idx = torch.multinomial(self.weights, batch_size, replacement=True, generator=generator)
        mean, std = self.mean[idx].float(), self.std[idx].float()
        z = (mean + std * torch.randn_like(mean)) * self.scale
        # Aumento diédrico (8 orientaciones) aplicado directamente al latente (run01).
        # OJO: es solo aproximado, el VAE no es equivariante a giros. Ver scripts/vae_recon.py --compare_aug.
        code = torch.randint(0, 8, (z.shape[0],), device=z.device)
        return dihedral(z, code), self.labels[idx]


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
