"""PASCAL-C VOC path resolution (outside builtin.py)."""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import logging

logger = logging.getLogger(__name__)

PASCAL_C_CORRUPTIONS = (
    "brightness",
    "contrast",
    "defocus_blur",
    "elastic_transform",
    "fog",
    "frost",
    "gaussian_noise",
    "glass_blur",
    "impulse_noise",
    "jpeg_compression",
    "motion_blur",
    "pixelate",
    "shot_noise",
    "snow",
    "zoom_blur",
)

_CORRUPTION_FROM_ABBREV = {
    "brit": "brightness",
    "contr": "contrast",
    "defoc": "defocus_blur",
    "elast": "elastic_transform",
    "gauss": "gaussian_noise",
    "glass": "glass_blur",
    "impul": "impulse_noise",
    "jpeg": "jpeg_compression",
    "motn": "motion_blur",
    "pixel": "pixelate",
    "shot": "shot_noise",
    "zoom": "zoom_blur",
}

_DISCOVERY_CACHE: Dict[str, Dict[str, str]] = {}


def _search_roots(datasets_root: str) -> List[str]:
    roots: List[str] = []
    for cand in (
        datasets_root,
        os.path.join(datasets_root, "detection_dataset"),
        os.path.join(datasets_root, "datasets"),
    ):
        cand = os.path.normpath(cand)
        if cand in roots:
            continue
        if os.path.isdir(cand):
            roots.append(cand)
    if not roots:
        roots.append(os.path.normpath(datasets_root))
    return roots


def _voc_split_file(voc_dir: str, split: str = "test") -> str:
    return os.path.join(voc_dir, "ImageSets", "Main", "{}.txt".format(split))


def _is_valid_voc_dir(voc_dir: str, split: str = "test") -> bool:
    return os.path.isfile(_voc_split_file(voc_dir, split))


def _dir_aliases(corruption: str) -> Tuple[str, ...]:
    names = ["VOCdevkit_{}".format(corruption), corruption, "PASCAL_{}".format(corruption)]
    for abbrev, full in _CORRUPTION_FROM_ABBREV.items():
        if full == corruption:
            names.extend(
                (
                    "VOCdevkit_{}".format(abbrev),
                    abbrev,
                    "PASCAL_{}".format(abbrev),
                )
            )
    return tuple(dict.fromkeys(names))


def _voc_dir_candidates(base_path: str, sev: str, voc_subdir: str) -> List[str]:
    """Candidate VOC roots under ``VOCdevkit_{corruption}/``.

    Primary server layout (confirmed):
      ``.../VOCdevkit_{corruption}/VOC2007/ImageSets/Main/test.txt``

    Alternate (TTAOD-F style):
      ``.../VOCdevkit_{corruption}/{severity}/VOC2007/...``
    """
    cands: List[str] = []
    if voc_subdir:
        cands.append(os.path.join(base_path, voc_subdir))
        if sev:
            cands.append(os.path.join(base_path, sev, voc_subdir))
    if sev:
        cands.append(os.path.join(base_path, sev))
    cands.append(base_path)
    return cands


def _corruption_from_dirname(dirname: str) -> Optional[str]:
    key = dirname.lower().replace("-", "_")
    if key.startswith("vocdevkit_"):
        key = key[len("vocdevkit_") :]
    if key.startswith("pascal_"):
        key = key[len("pascal_") :]
    if key in PASCAL_C_CORRUPTIONS:
        return key
    if key in _CORRUPTION_FROM_ABBREV:
        return _CORRUPTION_FROM_ABBREV[key]
    return None


def resolve_voc_eval_root(dirname: str, split: str = "test") -> str:
    """Return VOC root that contains ``ImageSets/Main/{split}.txt``."""
    split_file = os.path.join(dirname, "ImageSets", "Main", "{}.txt".format(split))
    if os.path.isfile(split_file):
        return dirname

    voc_sub = os.environ.get("PASCAL_C_VOC_SUBDIR", "VOC2007").strip() or "VOC2007"
    sev = os.environ.get("PASCAL_C_SEVERITY", "5").strip()
    for cand in _voc_dir_candidates(dirname, sev, voc_sub):
        cand_split = os.path.join(cand, "ImageSets", "Main", "{}.txt".format(split))
        if os.path.isfile(cand_split):
            return cand
    return dirname


def resolve_pascal_c_voc_dir(datasets_root: str, corruption: str, split: str = "test") -> str:
    """
    Find PASCAL-C VOC directory for one corruption.

    Common layouts:
      ``{root}/VOCdevkit_{corruption}/VOC2007/``  (primary on disk1 server)
      ``{root}/VOCdevkit_{corruption}/{severity}/VOC2007/``  (optional)
    """
    sev = os.environ.get("PASCAL_C_SEVERITY", "5").strip()
    voc_sub = os.environ.get("PASCAL_C_VOC_SUBDIR", "VOC2007").strip() or "VOC2007"

    rel_bases: List[str] = []
    for alias in _dir_aliases(corruption):
        rel_bases.append(alias)
        rel_bases.append(os.path.join("pascal_corrupted", alias.replace("VOCdevkit_", "")))
        rel_bases.append(os.path.join("PASCAL-C", alias.replace("VOCdevkit_", "")))

    for root in _search_roots(datasets_root):
        for base in rel_bases:
            base_path = os.path.join(root, base)
            for cand in _voc_dir_candidates(base_path, sev, voc_sub):
                if _is_valid_voc_dir(cand, split):
                    return cand

    cache_key = os.path.normpath(datasets_root)
    if cache_key not in _DISCOVERY_CACHE:
        found: Dict[str, str] = {}
        for root in _search_roots(datasets_root):
            try:
                for ent in os.scandir(root):
                    if not ent.is_dir():
                        continue
                    corr = _corruption_from_dirname(ent.name)
                    if corr is None or corr in found:
                        continue
                    for cand in _voc_dir_candidates(ent.path, sev, voc_sub):
                        if _is_valid_voc_dir(cand, split):
                            found[corr] = cand
                            break
            except OSError:
                pass
        _DISCOVERY_CACHE[cache_key] = found

    if corruption in _DISCOVERY_CACHE[cache_key]:
        return _DISCOVERY_CACHE[cache_key][corruption]

    default = os.path.join(datasets_root, "VOCdevkit_{}".format(corruption))
    hint = os.path.join(default, sev, voc_sub) if sev else os.path.join(default, voc_sub)
    raise FileNotFoundError(
        "PASCAL-C {!r}: no VOC dir with ImageSets/Main/{}.txt under {} "
        "(expected e.g. {} or {})".format(
            corruption, split, datasets_root, hint, os.path.join(default, voc_sub)
        )
    )
