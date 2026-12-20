"""CSV loading and checks, using only the standard library and PyTorch."""
import csv
import random
from pathlib import Path
import torch

PIXELS = [f"pixel_{i:02d}" for i in range(64)]
COUNTS = {"train": 1257, "validation": 270, "test": 270}


def load(path, counts=COUNTS):
    """Return {split: (sample_ids, tensor in [0, 1])}."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Put digits_autoencoder.csv at {path}")
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        missing = {"sample_id", "split", *PIXELS} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        rows = list(reader)
    ids = [int(r["sample_id"]) for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate sample_id")
    if {r["split"] for r in rows} - set(counts):
        raise ValueError("Invalid split value")
    out = {}
    for split, n in counts.items():
        part = [(i, r) for i, r in zip(ids, rows) if r["split"] == split]
        if len(part) != n or n == 0:
            raise ValueError(f"{split}: expected {n} rows, found {len(part)}")
        x = torch.tensor([[float(r[p]) for p in PIXELS] for _, r in part])
        if not torch.isfinite(x).all() or x.min() < 0 or x.max() > 16:
            raise ValueError("Pixels must be finite and in [0, 16]")
        out[split] = ([i for i, _ in part], x / 16)
    return out


def make_synthetic(path, seed=42):
    """Temporary stroke patterns for development. Not assignment data."""
    rng = random.Random(seed)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "split", *PIXELS])
        splits = [s for s, n in COUNTS.items() for _ in range(n)]
        for i, split in enumerate(splits):
            img = [0] * 64
            for _ in range(2):
                line, vertical = rng.randrange(1, 7), rng.random() < 0.5
                for k in range(1, 7):
                    img[k * 8 + line if vertical else line * 8 + k] = rng.randint(10, 16)
            w.writerow([i, split, *img])
