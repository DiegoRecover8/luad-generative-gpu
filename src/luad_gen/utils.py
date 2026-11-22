"""Utilidades comunes: semilla, dispositivo, configuración."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import yaml


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Fija todas las semillas para que el experimento sea reproducible (20% de la nota).

    deterministic=True obliga a cuDNN a usar solo algoritmos deterministas (resultado idéntico bit a bit)
    pero desactiva el autotuning de convoluciones y es bastante más lento. Por defecto se prioriza la
    velocidad: con la misma semilla los resultados son equivalentes, aunque no idénticos al último decimal.
    """
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic


def get_device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():  # Mac Apple Silicon (solo pruebas)
        return torch.device("mps")
    return torch.device("cpu")


def load_config(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def save_config(cfg: dict, out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
