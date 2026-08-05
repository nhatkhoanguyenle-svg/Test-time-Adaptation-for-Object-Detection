# Backbone registry for Grounding DINO (IDEA-Research layout).
from __future__ import annotations

import os
from typing import Dict, Tuple

import groundingdino

WEIGHT_FILES = {
    "swinT": "groundingdino_swint_ogc.pth",
    "swinB": "groundingdino_swinb_cogcoor.pth",
    "swinL": "groundingdino_swinl_cogcoor.pth",
}

BACKBONE_SPECS: Dict[str, Dict[str, object]] = {
    "swinT": {
        "config": "GroundingDINO_SwinT_OGC.py",
        "visual_dim": 192,
    },
    "swinB": {
        "config": "GroundingDINO_SwinB_cfg.py",
        "visual_dim": 256,
    },
    "swinL": {
        "config": "GroundingDINO_SwinL_cfg.py",
        "visual_dim": 192,
    },
}

WEIGHT_ENV_KEYS = {
    "swinT": "GDINO_SWINT_WEIGHT",
    "swinB": "GDINO_SWINB_WEIGHT",
    "swinL": "GDINO_SWINL_WEIGHT",
}

# Default: <project>/weights/ (see main_gdino.py, train_vistoken_alignment.py)


def _project_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _local_weights_dir() -> str:
    return os.path.join(_project_root(), "weights")


def gdino_weights_dir() -> str:
    """Prefer project ./weights (historical layout), then GDINO_WEIGHTS_DIR, then server default."""
    local = _local_weights_dir()
    if os.path.isdir(local) and any(
        os.path.isfile(os.path.join(local, f)) for f in WEIGHT_FILES.values()
    ):
        return local
    d = os.environ.get("GDINO_WEIGHTS_DIR", "").strip()
    if d:
        return d
    return DEFAULT_WEIGHTS_DIR


def load_gdino_backbone_config(model_type: str) -> str:
    """Config path: prefer configs/groundingdino/ in this repo, else installed package."""
    t = str(model_type)
    if t not in BACKBONE_SPECS:
        raise NotImplementedError(f"Unsupported backbone '{model_type}'. Use: {list(BACKBONE_SPECS)}")
    name = str(BACKBONE_SPECS[t]["config"])
    local = os.path.join(_project_root(), "configs", "groundingdino", name)
    if os.path.isfile(local):
        return local
    pkg = os.path.join(groundingdino.__path__[0], "config", name)
    if os.path.isfile(pkg):
        return pkg
    raise FileNotFoundError(
        f"Missing config for {t}: tried {local} and {pkg}. "
        f"For swinL, ensure configs/groundingdino/GroundingDINO_SwinL_cfg.py exists."
    )


def gdino_visual_dim(model_type: str) -> int:
    t = str(model_type)
    if t not in BACKBONE_SPECS:
        raise NotImplementedError(f"Unsupported backbone '{model_type}'")
    return int(BACKBONE_SPECS[t]["visual_dim"])


def gdino_weight_path(model_type: str) -> str:
    t = str(model_type)
    if t not in BACKBONE_SPECS:
        raise NotImplementedError(f"Unsupported backbone '{model_type}'")
    env_key = WEIGHT_ENV_KEYS.get(t, "")
    if env_key and os.environ.get(env_key, "").strip():
        return os.environ[env_key].strip()
    fname = WEIGHT_FILES[t]
    search_dirs = [
        _local_weights_dir(),
        os.environ.get("GDINO_WEIGHTS_DIR", "").strip(),
    ]
    seen = set()
    for d in search_dirs:
        if not d or d in seen:
            continue
        seen.add(d)
        p = os.path.join(d, fname)
        if os.path.isfile(p):
            return p
    return os.path.join(_local_weights_dir(), fname)


def resolve_gdino_backbone(model_type: str) -> Tuple[str, int, str]:
    return load_gdino_backbone_config(model_type), gdino_visual_dim(model_type), gdino_weight_path(model_type)
