"""Exact end-to-end recommendations for equal-size MPtrj relaxation batches."""
from __future__ import annotations

import math
from pathlib import Path
from typing import NamedTuple

from ._lookup_grid import ANCHORS, GPU_NAMES, GRID, REFERENCES, VRAM_TIERS


class Recommendation(NamedTuple):
    precision: str
    slots: int | None
    status: str


def _tier(vram_gib: float) -> int:
    if not math.isfinite(vram_gib) or vram_gib <= 0:
        raise ValueError('vram_gib must be finite and positive')
    return next(nominal for lower, nominal in VRAM_TIERS if vram_gib >= lower)


def relaxation_reference(model, atoms, structures=None, *, vram_gib=None, gpu=None):
    """Return an exact measured plan for downstream benchmarks, defaulting to the largest batch."""
    if vram_gib is None:
        alias = ''.join(char for char in (gpu or '').lower() if char.isalnum())
        tiers = {tier for tier, names in GPU_NAMES.items() for name in names
                 if alias and alias in ''.join(char for char in name.lower() if char.isalnum())}
        if len(tiers) != 1:
            raise ValueError(f'无法唯一确定 {gpu!r} 的显存档位，请指定 --vram')
        vram_gib = tiers.pop()
    tier = _tier(vram_gib)
    checkpoint = Path(model).name
    if structures is None:
        structures = max((count for capacity, name, size, count in REFERENCES
                          if (capacity, name, size) == (tier, checkpoint, atoms)), default=None)
    reference = REFERENCES.get((tier, checkpoint, atoms, structures))
    if reference is None:
        raise ValueError(f'内置表没有 {tier} GiB / {checkpoint} / {atoms}×{structures} 的精确测点')
    choice = recommend_config(checkpoint, atoms, structures, vram_gib=vram_gib)
    return dict(reference, anchors=dict(ANCHORS), vram_id=f'vram_{tier}gb', model_checkpoint=checkpoint,
                atoms_per_struct=atoms, structures=structures, **choice._asdict())


def recommend_config(model: str | Path, atoms: int, structures: int, *, device='cuda',
                     vram_gib: float | None = None) -> Recommendation:
    """Look up a checkpoint name or path; vram_gib permits offline queries without CUDA."""
    if any(type(count) is not int or count < 1 for count in (atoms, structures)):
        raise ValueError('atoms and structures must be positive integers')
    fallback = Recommendation('off', None, 'fallback')
    if vram_gib is None:
        import torch

        if torch.device(device).type != 'cuda' or not torch.cuda.is_available():
            return fallback
        vram_gib = torch.cuda.get_device_properties(device).total_memory / 2**30
    tier = _tier(vram_gib)
    choice = GRID.get((tier, Path(model).stem, atoms, structures))
    return Recommendation(*choice, 'exact') if choice else fallback
