# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import os
import torch
import numpy as np
import random
import datetime

from detectron2.config import CfgNode, LazyConfig
from detectron2.engine.defaults import _try_get_key
from detectron2.utils import comm
from detectron2.utils.file_io import PathManager
from detectron2.utils.logger import setup_logger
from detectron2.utils.collect_env import collect_env_info


def add_config(cfg):
    """
    Add config.
    """
    _C = cfg
    

    _C.METHOD = 'GDINO'
    _C.DEVICE ='cuda'
    
    _C.TEST.EVALUATOR = "VOCeval"
    _C.TEST.DETECTIONS_PER_IMAGE = 100
    _C.TEST.SAVE_DETECTION_PKLS = False

    ## pretrained model information
    _C.PRETRINEDMODEL = CfgNode()
    _C.PRETRINEDMODEL.ARCHITECTURE = "GDINO"
    _C.PRETRINEDMODEL.TYPE = 'swinB'
    _C.PRETRINEDMODEL.WEIGHT = ''
    _C.PRETRINEDMODEL.PER_CLASS_TEST = False
    _C.PRETRINEDMODEL.USE_DINO_TYPE_FILTER = False
    _C.PRETRINEDMODEL.TEST_THRESHOLD = 0.25

    ## Input setting
    _C.INPUT.PRETRINEDMODEL = CfgNode()
    _C.INPUT.PRETRINEDMODEL.MIN_SIZE_TEST = 600
    _C.INPUT.PRETRINEDMODEL.MAX_SIZE_TEST = 1333
    _C.INPUT.PRETRINEDMODEL.FORMAT = "RGB"
    _C.INPUT.PRETRINEDMODEL.NORM = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]) # grounding dino

    _C.HYPER = CfgNode()
    _C.HYPER.sharpen_temp = 0.5
    _C.HYPER.fusion_alpha = 1.0
    _C.HYPER.filt_threshold1 = 0.15 
    _C.HYPER.filt_threshold2 = 0.25
    _C.HYPER.confidence_threshold = 0.0  
    _C.HYPER.similarity_threshold = 0.0
    _C.HYPER.scale_weight = 0.0
    _C.HYPER.topk = 5
    _C.HYPER.nms_iou_threshold = 0.6
    _C.HYPER.feature_map = 0
    # ViTPrompt V2 ablations (GDINO_IOU_VISTOKEN_V2 only). Defaults match v1 RoI mapping for parity.
    _C.HYPER.vistoken_roi_norm = "l1"  # "l1" | "l2" | "none"
    _C.HYPER.vistoken_visual_sim = "auto"  # "auto" | "mm" | "slice"
    _C.HYPER.vistoken_fuse_visual = True  # False -> only text-branch probs2 (no max with visual)
    _C.HYPER.vistoken_fuse_mode = "max"  # max | agree_blend | rank_confirm | soft_confirm
    _C.HYPER.vistoken_fuse_alpha = 0.15  # blend strength for consensus fuse modes
    _C.HYPER.vistoken_eval_softmax = False  # False = ViTPrompt trick: AP from raw max(sigmoid fuse)
    # True -> optional per-image diagnostic rows (rank 0); set env VISTOKEN_DEBUG_CSV=path.csv to append CSV.
    _C.HYPER.vistoken_debug = False
    # ALIGN_A / ALIGN_B training (train_vistoken_alignment.py)
    _C.HYPER.align_temperature = 0.07
    _C.HYPER.align_token_lambda = 0.0  # scheme B adds token cosine term when > 0
    _C.HYPER.align_head_weight = ""  # optional path to align_head state_dict for ALIGN_A/B eval
    # Phrase prototypes on first pass (ALIGN_A_PROTO_ATTN / ALIGN_A_PROTO_SCORE)
    _C.HYPER.proto_score_alpha = 0.5  # PROTO_SCORE only (search_graph_results.csv run#49, AP50=39.73)
    _C.HYPER.phrase_proto_trainable = True  # nn.Parameter trainability for phrase_proto_tokens (ignored if proto_cache_enabled)
    # Per-phrase ROI cache → prototypes (ALIGN_A_PROTO_*); blend with _get_phrase_embeddings()
    _C.HYPER.proto_cache_enabled = False
    _C.HYPER.proto_cache_max_per_class = 3  # max ROI embeddings stored per phrase id (global cap is P * this)
    _C.HYPER.proto_cache_eviction = "fifo"  # when full: fifo = drop oldest (queue); extend cache for more policies
    _C.HYPER.proto_cache_text_blend = 0.5  # 1=visual mean only, 0=phrase emb only; mixed in between
    _C.HYPER.proto_cache_online = True  # refresh phrase_proto_tokens from cache before each image (uses past images)
    _C.HYPER.proto_cache_load_path = ""  # optional .pt from PhrasePrototypeCache.save()
    # Discriminative prototypes: weaken shared domain direction + spread on hypersphere
    _C.HYPER.proto_cache_domain_reduce = True  # subtract projection onto global cache-mean direction per-class visual mean
    _C.HYPER.proto_cache_domain_beta = 1.0  # strength in [0,1]; 1 = full removal of that projection before renormalize
    _C.HYPER.proto_cache_sep_iters = 5  # 0 disables; Riemannian steps to maximize inter-class angles
    _C.HYPER.proto_cache_sep_eta = 0.2  # step size for hypersphere spreading
    # Liquid phrase state (ALIGN_A_LIQUID / ALIGN_A_LIQUID_SCORE): LTC cross-image prototypes + two-stage
    _C.HYPER.liquid_enabled = True
    _C.HYPER.liquid_text_blend = 0.5  # weight on liquid state h vs phrase embedding in prototypes / stage-2 text
    _C.HYPER.liquid_same_image_stage2 = True  # refresh liquid protos before second pass on the same image
    _C.HYPER.liquid_tau_min = 0.05
    _C.HYPER.liquid_ltc_dt = 1.0
    _C.HYPER.liquid_load_path = ""  # optional .pt from LiquidPhraseState.save()
    _C.HYPER.liquid_cell_trainable = False  # LTC cell weights (usually frozen at test time)
    # VISTOKEN_GRAPH / GRAPH_SCORE — tuned on foggy (search_graph_results.csv, AP50=39.73, no-align)
    _C.HYPER.graph_text_blend = 0.8
    # R_p mix: weight on text anchor T_p (λ); <0 -> 1 - graph_text_blend (legacy coupled).
    _C.HYPER.graph_text_proto_blend = -1.0
    _C.HYPER.graph_tau_tt = 0.55
    _C.HYPER.graph_iters = 0
    _C.HYPER.graph_cross_gamma = 0.0
    _C.HYPER.graph_attn_temp = 0.07
    _C.HYPER.graph_sep_iters = 0
    _C.HYPER.graph_sep_eta = 0.2
    _C.HYPER.graph_stage2_inject = True
    _C.HYPER.graph_init_proto_from_text = True
    _C.HYPER.graph_stage2_z_blend = 0.4
    _C.HYPER.graph_stage2_weighted_visual = True
    _C.HYPER.graph_stage2_append_proto = True
    _C.HYPER.graph_stage2_proto_alpha = 0.65
    _C.HYPER.graph_eval_softmax = False  # False = ViTPrompt-style: AP uses raw max(sigmoid fusion), no log-softmax
    _C.HYPER.graph_stage2_text_norm = "none"  # "none" | "l1" | "l2" for stage2 caption rows before concat
    _C.HYPER.graph_visual_sim_norm = False  # False: visual branch sim without extra L2 on visual tokens
    # GRAPH_RESCORE: tuned on COCO-C Fog + PASCAL-C Fog (search_graph_rescore_results.csv)
    _C.HYPER.graph_rescore_alpha = 0.15
    _C.HYPER.graph_rescore_mode = "add"  # max|add|blend | param-free: see _PARAM_FREE_RESCORE_MODES in gdino_vistoken_graph_rescore.py
    _C.HYPER.graph_final_rescore = False  # GRAPH_SCORE: post-hoc rescore after inject fuse
    # GRAPH_SCORE_CROSS_SAMPLE — cross-image phrase graph (gdino_vistoken_graph_inject_cross_sample.py)
    _C.HYPER.graph_cross_edge_mode = "full"  # text | vis | co | full
    _C.HYPER.graph_global_blend = 0.3
    _C.HYPER.graph_global_iters = 1
    _C.HYPER.graph_global_gamma = 0.15
    _C.HYPER.graph_global_tau_vv = 0.5
    _C.HYPER.graph_cross_ema = 0.2
    _C.HYPER.graph_cross_push_min_score = 0.25
    # TTAOD-F IDM (online cache; see method/gdino_vistoken_ttaod.py)
    _C.HYPER.ttaod_shot_capacity = 15
    _C.HYPER.ttaod_alpha = 5.0
    _C.HYPER.ttaod_beta = 5.0
    _C.HYPER.ttaod_thre_me = 0.3
    _C.HYPER.ttaod_pseudo_thr = 0.3
    _C.HYPER.ttaod_feature_backend = "gdino_roi"  # "gdino_roi" | "dinov2"
    _C.HYPER.ttaod_dinov2_model = "vitl14"  # "vits14" | "vitb14" | "vitl14"
    _ttaod_data = os.environ.get("TTAOD_DATA_DIR", "/mnt/disk1/qinyitong/data")
    _dino_var = os.environ.get("TTAOD_DINOV2_MODEL", "vitl14")
    _dino_w = os.environ.get(
        "TTAOD_DINOV2_WEIGHT",
        os.path.join(_ttaod_data, f"dinov2_{_dino_var}_pretrain.pth"),
    )
    _C.HYPER.ttaod_dinov2_hub = os.environ.get(
        "TTAOD_DINOV2_HUB", os.path.join(_ttaod_data, "dinov2")
    )
    _C.HYPER.ttaod_dinov2_weight = _dino_w
    _C.HYPER.ttaod_dinov2_model = _dino_var
    # LIQUID_VTOK: Stage1 = h-only protos; Stage2 = LTC(h, z) visual tokens; online TTA on LTC
    _C.HYPER.liquid_vtok_stage1_h_proto = True
    _C.HYPER.liquid_vtok_z_blend = 0.5  # Stage2 v' = blend(LTC(h,z), z)
    _C.HYPER.liquid_online_train = True
    _C.HYPER.liquid_online_lr = 1e-4
    _C.HYPER.liquid_tta_conf_thresh = 0.0  # 0 -> use PRETRINEDMODEL.TEST_THRESHOLD
    _C.HYPER.liquid_tta_temperature = 0.07
    # EXPERIENCE_CACHE: robust visual cache + two-stage (no online LTC)
    _C.HYPER.experience_cache_max_per_class = 5
    _C.HYPER.experience_cache_text_blend = 0.5
    _C.HYPER.experience_cache_domain_reduce = True
    _C.HYPER.experience_cache_domain_beta = 1.0
    _C.HYPER.experience_cache_sep_iters = 5
    _C.HYPER.experience_cache_sep_eta = 0.2
    _C.HYPER.experience_cache_trim_frac = 0.15
    _C.HYPER.experience_cache_load_path = ""
    _C.HYPER.experience_stage1_proto = False
    _C.HYPER.experience_stage1_rescore = True
    _C.HYPER.experience_rescore_gamma = 0.7
    _C.HYPER.experience_stage2_proto_blend = 0.25
    _C.HYPER.experience_push_min_score = 0.25
    _C.HYPER.experience_push_min_cos = 0.35
    _C.HYPER.experience_push_min_margin = 0.05
    _C.HYPER.experience_reassign_margin = 0.08
    _C.HYPER.experience_skip_low_cos_roi = True

    ensure_graph_hyper_config(_C)

    # MY5 configs (e.g. configs/MY5/GDINO_cityscape.yaml) reference TTA; must exist before merge_from_file.
    _C.TTA = CfgNode()
    _C.TTA.HIGH_CONF_THRESHOLD = 0.9
    _C.TTA.INIT_COUNT = 5


def ensure_graph_hyper_config(cfg):
    """Register HYPER.graph_* when missing (older config.py on cluster). Safe to call repeatedly."""
    h = cfg.HYPER
    defaults = {
        "graph_text_blend": 0.8,
        "graph_text_proto_blend": -1.0,
        "graph_tau_tt": 0.55,
        "graph_iters": 0,
        "graph_cross_gamma": 0.0,
        "graph_attn_temp": 0.07,
        "graph_sep_iters": 0,
        "graph_sep_eta": 0.2,
        "graph_stage2_inject": True,
        "graph_init_proto_from_text": True,
        "graph_stage2_z_blend": 0.4,
        "graph_stage2_weighted_visual": True,
        "graph_stage2_append_proto": True,
        "graph_stage2_proto_alpha": 0.65,
        "graph_eval_softmax": False,
        "graph_stage2_text_norm": "none",
        "graph_visual_sim_norm": False,
        "graph_rescore_alpha": 0.15,
        "graph_rescore_mode": "add",
        "graph_final_rescore": False,
        "ttaod_shot_capacity": 15,
        "ttaod_alpha": 5.0,
        "ttaod_beta": 5.0,
        "ttaod_thre_me": 0.3,
        "ttaod_pseudo_thr": 0.3,
        "ttaod_feature_backend": "gdino_roi",
        "ttaod_dinov2_model": "vitl14",
        "ttaod_dinov2_hub": os.environ.get(
            "TTAOD_DINOV2_HUB",
            os.path.join(os.environ.get("TTAOD_DATA_DIR", "/mnt/disk1/qinyitong/data"), "dinov2"),
        ),
        "ttaod_dinov2_weight": os.environ.get(
            "TTAOD_DINOV2_WEIGHT",
            os.path.join(
                os.environ.get("TTAOD_DATA_DIR", "/mnt/disk1/qinyitong/data"),
                "dinov2_vitl14_pretrain.pth",
            ),
        ),
        "ttaod_dinov2_model": os.environ.get("TTAOD_DINOV2_MODEL", "vitl14"),
        "vistoken_eval_softmax": False,
    }
    for key, val in defaults.items():
        if not hasattr(h, key):
            setattr(h, key, val)


def default_setup(cfg, args):
    """
    Perform some basic common setups at the beginning of a job, including:

    1. Set up the detectron2 logger
    2. Log basic information about environment, cmdline arguments, and config
    3. Backup the config to the output directory

    Args:
        cfg (CfgNode or omegaconf.DictConfig): the full config to be used
        args (argparse.NameSpace): the command line arguments to be logged
    """
    output_dir = _try_get_key(cfg, "OUTPUT_DIR", "output_dir", "train.output_dir")
    if comm.is_main_process() and output_dir:
        PathManager.mkdirs(output_dir)

    rank = comm.get_rank()
    setup_logger(output_dir, distributed_rank=rank, name="fvcore")
    logger = setup_logger(output_dir, distributed_rank=rank)

    logger.info("Rank of current process: {}. World size: {}".format(rank, comm.get_world_size()))
    logger.info("Environment info:\n" + collect_env_info())

    logger.info("Command line arguments: " + str(args))
    if hasattr(args, "config_file") and args.config_file != "":
        logger.info(
            "Contents of args.config_file={}:\n{}".format(
                args.config_file,
                PathManager.open(args.config_file, "r", encoding="utf-8").read()
            )
        )

    if comm.is_main_process() and output_dir:
        # Note: some of our scripts may expect the existence of
        # config.yaml in output directory
        path = os.path.join(output_dir, "config.yaml")
        if isinstance(cfg, CfgNode):
            logger.info("Running with full config:\n{}".format(cfg.dump(), ".yaml"))
            with PathManager.open(path, "w") as f:
                f.write(cfg.dump())
        else:
            LazyConfig.save(cfg, path)
        logger.info("Full config saved to {}".format(path))

    # make sure each worker has a different, yet deterministic seed if specified
    seed = _try_get_key(cfg, "SEED", "train.seed", default=-1)
    seed_all_rng(cfg, None if seed < 0 else seed + rank)

    # cudnn benchmark has large overhead. It shouldn't be used considering the small size of
    # typical validation set.
    if not (hasattr(args, "eval_only") and args.eval_only):
        torch.backends.cudnn.benchmark = _try_get_key(
            cfg, "CUDNN_BENCHMARK", "train.cudnn_benchmark", default=False
        )

def seed_all_rng(cfg, seed=None):
    """
    Set the random seed for the RNG in torch, numpy and python.

    Args:
        seed (int): if None, will use a strong random seed.
    """
    if seed is None:
        seed = (
            os.getpid()
            + int(datetime.datetime.now().strftime("%S%f"))
            + int.from_bytes(os.urandom(2), "big")
        )
        logger = setup_logger(cfg.OUTPUT_DIR, name = __name__, distributed_rank = comm.get_rank())
        logger.info("Using a generated random seed {}".format(seed))
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False


