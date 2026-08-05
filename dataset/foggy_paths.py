"""Foggy Cityscapes VOC path resolution (outside builtin.py)."""
from __future__ import annotations

import os
from typing import Optional

from dataset.pascal_c_paths import resolve_voc_eval_root

FOGGY_CITYSCAPES_SPLITS = (
    "citytrain",
    "cityval",
    "foggytrain",
    "foggyval",
    "foggytrain_0.02",
    "foggyval_0.02",
    "citytrain_car",
    "cityval_car",
)


def resolve_foggy_cityscapes_voc_dir(datasets_root: Optional[str] = None) -> str:
    """
    Return VOC root under CityScapes_FoggyCityScapes.

    Server layout:
      ``.../CityScapes_FoggyCityScapes/VOC2007/{ImageSets,Annotations,JPEGImages}/``
    """
    root = datasets_root or os.environ.get("DETECTRON2_DATASETS", "datasets")
    base = os.path.join(root, "CityScapes_FoggyCityScapes")
    voc_sub = os.environ.get("FOGGY_CITYSCAPES_VOC_SUBDIR", "VOC2007").strip() or "VOC2007"

    cand = os.path.join(base, voc_sub)
    if os.path.isdir(os.path.join(cand, "ImageSets", "Main")):
        return cand

    if os.path.isdir(os.path.join(base, "ImageSets", "Main")):
        return base

    for split_hint in ("val_foggy_0.02", "val_foggy", "val_city", "test"):
        resolved = resolve_voc_eval_root(base, split_hint)
        if os.path.isdir(os.path.join(resolved, "ImageSets", "Main")):
            return resolved

    return cand
