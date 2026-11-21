"""Carga de parches ANORAK ya preparados.

Estructura esperada (la genera scripts/prepare_data.py):

    data/processed/
        train/<clase>/*.png
        holdout/<clase>/*.png
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def build_transforms(image_size: int):
    # Aumentos "seguros" en histología: flips y rotaciones de 90º (el tejido no tiene orientación).
    # Se normaliza a [-1, 1], que es el rango que espera el VAE.
    return transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomChoice([transforms.RandomRotation((a, a)) for a in (0, 90, 180, 270)]),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ]
    )


class LUADPatches(Dataset):
    def __init__(self, root: str | Path, classes: list[str], image_size: int = 256):
        self.root = Path(root)
        self.classes = classes
        self.tf = build_transforms(image_size)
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

    def sample_weights(self):
        """Pesos inversos a la frecuencia: compensa que micropapilar sea <5% del dataset."""
        counts = self.class_counts()
        return [1.0 / counts[self.classes[y]] for _, y in self.samples]
