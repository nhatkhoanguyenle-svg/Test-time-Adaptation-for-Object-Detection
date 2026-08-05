"""COCO-C image path resolution (outside builtin.py)."""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import logging

logger = logging.getLogger(__name__)

COCO_C_CORRUPTIONS = (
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


def _has_images(path: str, min_count: int = 1) -> bool:
    if not os.path.isdir(path):
        return False
    n = 0
    for ent in os.scandir(path):
        if ent.is_file() and ent.name.lower().endswith((".jpg", ".jpeg", ".png")):
            n += 1
            if n >= min_count:
                return True
    return False


def _dir_aliases(corruption: str) -> Tuple[str, ...]:
    names = [corruption, "coco_{}".format(corruption)]
    for abbrev, full in _CORRUPTION_FROM_ABBREV.items():
        if full == corruption:
            names.extend((abbrev, "coco_{}".format(abbrev)))
    return tuple(dict.fromkeys(names))


def _root_candidates(base_path: str, sev: str) -> List[str]:
    cands: List[str] = []
    if sev:
        cands.append(os.path.join(base_path, sev, "val2017"))
        cands.append(os.path.join(base_path, sev))
    cands.append(os.path.join(base_path, "val2017"))
    cands.append(base_path)
    return cands


def _corruption_from_dirname(dirname: str) -> Optional[str]:
    key = dirname.lower().replace("-", "_")
    if key in COCO_C_CORRUPTIONS:
        return key
    if key.startswith("coco_"):
        tail = key[5:]
        if tail in COCO_C_CORRUPTIONS:
            return tail
        if tail in _CORRUPTION_FROM_ABBREV:
            return _CORRUPTION_FROM_ABBREV[tail]
    if key in _CORRUPTION_FROM_ABBREV:
        return _CORRUPTION_FROM_ABBREV[key]
    return None


def _coco_shared_val2017(datasets_root: str) -> Optional[str]:
    """Standard COCO layout: ``{root}/coco/val2017/`` (shared by all corruptions)."""
    min_images = int(os.environ.get("COCO_C_MIN_IMAGES", "10"))
    for root in _search_roots(datasets_root):
        cand = os.path.join(root, "coco", "val2017")
        if _has_images(cand, min_count=min_images):
            return cand
    return None


def resolve_coco_c_image_root(datasets_root: str, corruption: str) -> str:
    """
    Find COCO-C image directory for one corruption type.

    Primary server layout:
      ``{root}/coco_corrupted/{corruption}/``  (images directly or under val2017/)
    """
    sev = os.environ.get("COCO_C_SEVERITY", "5").strip()

    for root in _search_roots(datasets_root):
        primary = os.path.join(root, "coco_corrupted", corruption)
        for cand in _root_candidates(primary, sev):
            if _has_images(cand):
                return cand

    template = os.environ.get("COCO_C_IMAGE_ROOT", "").strip()
    if template:
        path = template.format(corruption=corruption, sev=sev, root=datasets_root)
        if not os.path.isabs(path):
            path = os.path.join(datasets_root, path)
        if _has_images(path):
            return path

    rel_bases: List[str] = [
        os.path.join("coco_corrupted", corruption),
    ]
    rel_bases.extend(_dir_aliases(corruption))
    rel_bases.extend(
        (
            os.path.join("coco", corruption),
            os.path.join("coco", "val2017", corruption),
            os.path.join("COCO-C", corruption),
            os.path.join("coco-c", corruption),
            os.path.join("coco_corruptions", corruption),
            os.path.join("corruptions", corruption),
        )
    )

    for root in _search_roots(datasets_root):
        for base in rel_bases:
            base_path = os.path.join(root, base)
            for cand in _root_candidates(base_path, sev):
                if _has_images(cand):
                    return cand
        if sev:
            for base in (
                os.path.join("coco_corrupted", sev, corruption),
                os.path.join("coco_corrupted", corruption, sev),
                os.path.join("COCO-C", sev, corruption),
                os.path.join("coco-c", sev, corruption),
                os.path.join("corruptions", sev, corruption),
            ):
                for cand in _root_candidates(os.path.join(root, base), ""):
                    if _has_images(cand):
                        return cand

    cache_key = os.path.normpath(datasets_root)
    if cache_key not in _DISCOVERY_CACHE:
        found: Dict[str, str] = {}
        min_images = int(os.environ.get("COCO_C_MIN_IMAGES", "10"))
        for root in _search_roots(datasets_root):
            for corr in COCO_C_CORRUPTIONS:
                if corr in found:
                    continue
                for alias in _dir_aliases(corr):
                    for cand in _root_candidates(os.path.join(root, alias), sev):
                        if _has_images(cand, min_count=min_images):
                            found[corr] = cand
                            break
                    if corr in found:
                        break
            try:
                for ent in os.scandir(root):
                    if not ent.is_dir():
                        continue
                    # e.g. detection_dataset/coco_corrupted/frost/val2017
                    if ent.name == "coco_corrupted":
                        try:
                            for sub in os.scandir(ent.path):
                                if not sub.is_dir():
                                    continue
                                corr = _corruption_from_dirname(sub.name)
                                if corr is None or corr in found:
                                    continue
                                for cand in _root_candidates(sub.path, sev):
                                    if _has_images(cand, min_count=min_images):
                                        found[corr] = cand
                                        break
                        except OSError:
                            pass
                        continue
                    corr = _corruption_from_dirname(ent.name)
                    if corr is None or corr in found:
                        continue
                    for cand in _root_candidates(ent.path, sev):
                        if _has_images(cand, min_count=min_images):
                            found[corr] = cand
                            break
            except OSError:
                pass
        _DISCOVERY_CACHE[cache_key] = found

    if corruption in _DISCOVERY_CACHE[cache_key]:
        return _DISCOVERY_CACHE[cache_key][corruption]

    shared = _coco_shared_val2017(datasets_root)
    if shared:
        logger.info(
            "COCO-C %-20s -> %s (shared coco/val2017)",
            corruption,
            shared,
        )
        return shared

    default = os.path.join(datasets_root, "coco_corrupted", corruption)
    shared_hint = os.path.join(datasets_root, "coco", "val2017")
    raise FileNotFoundError(
        "COCO-C {!r}: no image dir under {} (expected {} or {})".format(
            corruption, datasets_root, default, shared_hint
        )
    )


def corruption_from_coco_c_path(file_name: str) -> Optional[str]:
    norm = file_name.replace("\\", "/")
    parts = norm.split("/")
    for i, part in enumerate(parts):
        if part == "coco_corrupted" and i + 1 < len(parts):
            tail = parts[i + 1]
            if tail in COCO_C_CORRUPTIONS:
                return tail
            if tail in _CORRUPTION_FROM_ABBREV:
                return _CORRUPTION_FROM_ABBREV[tail]
        if part.startswith("coco_"):
            tail = part[5:]
            if tail in COCO_C_CORRUPTIONS:
                return tail
            if tail in _CORRUPTION_FROM_ABBREV:
                return _CORRUPTION_FROM_ABBREV[tail]
    return None


def resolve_coco_c_image_file(file_name: str) -> str:
    """Return an existing path for a COCO-C image, or the original path."""
    if os.path.isfile(file_name):
        return file_name

    corruption = corruption_from_coco_c_path(file_name)
    if corruption is None:
        return file_name

    root = os.environ.get("DETECTRON2_DATASETS", "datasets")
    basename = os.path.basename(file_name)
    try:
        image_root = resolve_coco_c_image_root(root, corruption)
    except FileNotFoundError:
        return file_name

    candidate = os.path.join(image_root, basename)
    if os.path.isfile(candidate):
        return candidate
    return file_name
