"""Dataset metadata helpers (kept out of builtin.py)."""
from __future__ import annotations

import contextlib
import io
import logging
import os
from typing import Iterable, Optional

from detectron2.data import MetadataCatalog
from detectron2.data.datasets import register_coco_instances

logger = logging.getLogger(__name__)

_COCO_META_CACHE: Optional[dict] = None


def ensure_detectron2_datasets(default_root: Optional[str] = None) -> str:
    """Set DETECTRON2_DATASETS when unset but a known data root exists."""
    existing = os.environ.get("DETECTRON2_DATASETS", "").strip()
    if existing:
        return existing

    ttaod_data = os.environ.get("TTAOD_DATA_DIR", "/mnt/disk1/qinyitong/data")
    candidates = (
        os.path.join(ttaod_data, "detection_dataset"),
        os.path.join(default_root, "datasets") if default_root else None,
        "./datasets",
    )
    for cand in candidates:
        if not cand:
            continue
        cand = os.path.abspath(cand)
        if os.path.isdir(cand):
            os.environ["DETECTRON2_DATASETS"] = cand
            logger.info("DETECTRON2_DATASETS -> %s", cand)
            return cand

    fallback = default_root or "./datasets"
    os.environ.setdefault("DETECTRON2_DATASETS", fallback)
    return os.environ["DETECTRON2_DATASETS"]


def _coco_meta_from_json(json_file: str) -> dict:
    from pycocotools.coco import COCO

    with contextlib.redirect_stdout(io.StringIO()):
        coco_api = COCO(json_file)
    cat_ids = coco_api.getCatIds()
    cats = coco_api.loadCats(cat_ids)
    cats = sorted(cats, key=lambda c: c["id"])
    thing_classes = [c["name"] for c in cats]
    id_map = {c["id"]: i for i, c in enumerate(cats)}
    return {
        "thing_classes": thing_classes,
        "thing_dataset_id_to_contiguous_id": id_map,
    }


def _try_detectron2_coco_meta() -> Optional[dict]:
    for import_path in (
        ("detectron2.data.datasets.coco", "get_coco_instances_meta"),
        ("detectron2.data.datasets.builtin", "get_coco_instances_meta"),
    ):
        try:
            mod = __import__(import_path[0], fromlist=[import_path[1]])
            fn = getattr(mod, import_path[1], None)
            if callable(fn):
                return fn()
        except Exception:
            continue
    return None


def _resolve_coco_ann_json() -> str:
    root = os.environ.get("DETECTRON2_DATASETS", "datasets")
    for rel in (
        os.path.join("coco", "annotations", "instances_val2017.json"),
        os.path.join("annotations", "instances_val2017.json"),
    ):
        path = os.path.join(root, rel)
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(
        "COCO metadata requires instances_val2017.json under {}".format(root)
    )


def _coco_instances_meta() -> dict:
    global _COCO_META_CACHE
    if _COCO_META_CACHE is not None:
        return _COCO_META_CACHE

    meta = _try_detectron2_coco_meta()
    if meta is None:
        json_file = _resolve_coco_ann_json()
        meta = _coco_meta_from_json(json_file)
        logger.debug("COCO thing_classes loaded from %s", json_file)
    else:
        logger.debug("COCO thing_classes loaded from detectron2 get_coco_instances_meta()")

    _COCO_META_CACHE = meta
    return meta


def ensure_coco_c_thing_classes(dataset_names: Optional[Iterable[str]] = None) -> None:
    """
    COCO-C datasets are registered with empty metadata in builtin.py.
    GDINO reads MetadataCatalog.get(...).thing_classes at model init.
    """
    if dataset_names is None:
        dataset_names = [n for n in MetadataCatalog.list() if n.startswith("coco_")]
    else:
        dataset_names = list(dataset_names)

    if not dataset_names:
        return

    need_meta = [
        name
        for name in dataset_names
        if not hasattr(MetadataCatalog.get(name), "thing_classes")
    ]
    if not need_meta:
        return

    coco_meta = _coco_instances_meta()
    n_classes = len(coco_meta["thing_classes"])
    for name in need_meta:
        MetadataCatalog.get(name).set(**coco_meta)
    logger.info(
        "Filled thing_classes for %d COCO-C dataset(s) (%d classes)",
        len(need_meta),
        n_classes,
    )


def fix_coco_c_dataset_roots(datasets_root: Optional[str] = None) -> None:
    """
    Re-register coco_* datasets with discovered image_root when builtin's default
    ``coco_{corruption}/val2017`` does not exist on disk.
    """
    from dataset.coco_c_paths import COCO_C_CORRUPTIONS, resolve_coco_c_image_root

    root = datasets_root or os.environ.get("DETECTRON2_DATASETS", "datasets")
    meta_keys = ("thing_classes", "thing_dataset_id_to_contiguous_id")

    for corruption in COCO_C_CORRUPTIONS:
        name = "coco_{}".format(corruption)
        if name not in MetadataCatalog.list():
            continue
        meta = MetadataCatalog.get(name)
        default_root = meta.image_root
        try:
            image_root = resolve_coco_c_image_root(root, corruption)
        except FileNotFoundError:
            logger.warning("COCO-C %s: keep default image_root %s", name, default_root)
            continue
        if os.path.normpath(image_root) == os.path.normpath(default_root):
            if _has_sample_image(image_root):
                continue
            logger.warning(
                "COCO-C %s: default image_root has no images: %s", name, default_root
            )
            continue

        md = {}
        for key in meta_keys:
            if hasattr(meta, key):
                md[key] = getattr(meta, key)
        if "thing_classes" not in md:
            md.update(_coco_instances_meta())
        register_coco_instances(name, md, meta.json_file, image_root)
        MetadataCatalog.get(name).evaluator_type = "coco"
        logger.info("COCO-C %s image_root -> %s", name, image_root)


def _has_sample_image(image_root: str) -> bool:
    if not os.path.isdir(image_root):
        return False
    for ent in os.scandir(image_root):
        if ent.is_file() and ent.name.lower().endswith((".jpg", ".jpeg", ".png")):
            return True
    return False


def fix_pascal_c_dataset_roots(datasets_root: Optional[str] = None) -> None:
    """
    Re-register PASCAL_* datasets when builtin's default
    ``VOCdevkit_{corruption}/`` lacks ImageSets/Main/test.txt.

    Resolves to e.g. ``VOCdevkit_{corruption}/VOC2007/`` under DETECTRON2_DATASETS
    (``/mnt/disk1/qinyitong/data/detection_dataset`` on the server).
    """
    from dataset.pascal_c_paths import PASCAL_C_CORRUPTIONS, resolve_pascal_c_voc_dir
    from dataset.pascal_voc import CLASS_NAMES, reregister_pascal_voc

    root = datasets_root or os.environ.get("DETECTRON2_DATASETS", "datasets")
    split = "test"

    for corruption in PASCAL_C_CORRUPTIONS:
        name = "PASCAL_{}".format(corruption)
        if name not in MetadataCatalog.list():
            continue
        meta = MetadataCatalog.get(name)
        default_dir = getattr(meta, "dirname", os.path.join(root, "VOCdevkit_{}".format(corruption)))
        default_split = os.path.join(default_dir, "ImageSets", "Main", "{}.txt".format(split))

        try:
            voc_dir = resolve_pascal_c_voc_dir(root, corruption, split)
        except FileNotFoundError as exc:
            logger.warning("PASCAL-C %s: keep default %s (%s)", name, default_dir, exc)
            continue

        if (
            os.path.normpath(voc_dir) == os.path.normpath(default_dir)
            and os.path.isfile(default_split)
        ):
            continue

        reregister_pascal_voc(name, voc_dir, split, 2012, "jpg", CLASS_NAMES)
        logger.info("PASCAL-C %s -> %s", corruption, voc_dir)


def fix_foggy_cityscapes_voc_roots(datasets_root: Optional[str] = None) -> None:
    """
    Point Foggy Cityscapes catalog entries at ``CityScapes_FoggyCityScapes/VOC2007/``.
    """
    from dataset.foggy_paths import FOGGY_CITYSCAPES_SPLITS, resolve_foggy_cityscapes_voc_dir
    from dataset.pascal_voc import reregister_pascal_voc

    root = datasets_root or os.environ.get("DETECTRON2_DATASETS", "datasets")
    voc_dir = resolve_foggy_cityscapes_voc_dir(root)

    for name in FOGGY_CITYSCAPES_SPLITS:
        if name not in MetadataCatalog.list():
            continue
        meta = MetadataCatalog.get(name)
        split = getattr(meta, "split", "val_foggy_0.02")
        year = getattr(meta, "year", 2012)
        class_names = list(getattr(meta, "thing_classes", ()))
        default_dir = getattr(meta, "dirname", os.path.join(root, "CityScapes_FoggyCityScapes"))
        split_file = os.path.join(voc_dir, "ImageSets", "Main", "{}.txt".format(split))

        if (
            os.path.normpath(default_dir) == os.path.normpath(voc_dir)
            and os.path.isfile(split_file)
        ):
            continue
        if not os.path.isfile(split_file):
            logger.warning("Foggy %s: missing split file %s", name, split_file)
            continue

        reregister_pascal_voc(name, voc_dir, split, year, "png", class_names)
        logger.info("Foggy %s -> %s (split=%s)", name, voc_dir, split)
