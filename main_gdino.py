import argparse
import sys
from config import add_config, default_setup
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from detectron2.config import get_cfg

from dataset import builtin
import method

from trainer import GDINOTrainer

# ignore all warinings
import warnings
warnings.filterwarnings('ignore')

def default_argument_parser(epilog=None):
    """
    Create a parser with some common arguments used by detectron2 users.

    Args:
        epilog (str): epilog passed to ArgumentParser describing the usage.

    Returns:
        argparse.ArgumentParser:
    """
    parser = argparse.ArgumentParser(
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config-file", default="configs/GDINO/GDINO_PASCAL_C_Fog.yaml", metavar="FILE", help="path to config file")
    parser.add_argument("--model", default="swinT", type=str, help="pretrained model type")
    parser.add_argument("--method", default="GDINO_LH", type=str, help="method")
    parser.add_argument(
        "opts",
        help="Modify config options by adding 'KEY VALUE' pairs at the end of the command. "
        "See config references at "
        "https://detectron2.readthedocs.io/modules/config.html#config-references",
        default=None,
        nargs=argparse.REMAINDER,
    )
    parser.add_argument("--seed", type=int, default=1, help="seed")
    parser.add_argument("--output_dir", type=str, default=None, help="output save")
    parser.add_argument("--thre", type=float, default=0.0, help="cfg.PRETRINEDMODEL.TEST_THRESHOLD")
    return parser


def setup(args):
    """
    Create configs and perform basic setups.
    """
    # detectron2.cfg
    cfg = get_cfg()
    add_config(cfg)
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)

    ## Run different methods by setting different cfg.METHOD
    cfg.METHOD = args.method
    cfg.PRETRINEDMODEL.TYPE = args.model
    cfg.SEED = args.seed

    # hyper_params = [
    #         ("HYPER.fusion_alpha", args.fusion_alpha),
    #         ("HYPER.sharpen_temp", args.sharpen_temp),
    #         ("HYPER.filt_threshold1", args.filt_threshold1),
    #         ("HYPER.filt_threshold2", args.filt_threshold2),
    #         ("HYPER.confidence_threshold", args.confidence_threshold),
    #         ("HYPER.similarity_threshold", args.similarity_threshold),
    #         ("HYPER.scale_weight", args.scale_weight)
    #     ]
    # opts = []
    # for key, value in hyper_params:
    #     if value >= 0:
    #         opts.extend([key, value])
    # if opts:
    #     cfg.merge_from_list(opts)

    
    if cfg.PRETRINEDMODEL.TYPE == 'swinB':
        cfg.PRETRINEDMODEL.WEIGHT = './weights/groundingdino_swinb_cogcoor.pth'
    elif cfg.PRETRINEDMODEL.TYPE == 'swinT':
        cfg.PRETRINEDMODEL.WEIGHT = './weights/groundingdino_swint_ogc.pth'
    else:
        raise ValueError(f"{cfg.PRETRINEDMODEL.TYPE} is not achieved.")
    
    if args.output_dir is not None:
        cfg.OUTPUT_DIR = args.output_dir
    cfg.OUTPUT_DIR = os.path.join(cfg.OUTPUT_DIR, cfg.PRETRINEDMODEL.TYPE, cfg.METHOD) 
    cfg.freeze()
    default_setup(cfg, args)
    return cfg


def main(args):
    cfg = setup(args)

    if cfg.PRETRINEDMODEL.ARCHITECTURE == "GDINO":               
        Trainer = GDINOTrainer(cfg)
    else:
        raise ValueError(f"{cfg.PRETRINEDMODEL.ARCHITECTURE} is not achieved.")
    res = Trainer.test()
    
    print(res['bbox']['AP50'])

    # param_str = f"fusion_alpha={cfg.HYPER.fusion_alpha},"\
    #             f"sharpen_temp={cfg.HYPER.sharpen_temp},"\
    #             f"filt_threshold1={cfg.HYPER.filt_threshold1},"\
    #             f"filt_threshold2={cfg.HYPER.filt_threshold2},"\
    #             f"confidence_threshold={cfg.HYPER.confidence_threshold},"\
    #             f"similarity_threshold={cfg.HYPER.similarity_threshold},"\
    #             f"scale_weight={cfg.HYPER.scale_weight}"
    result_line = f"AP50={res['bbox']['AP50']:.2f}\n"
    
    # 保存结果
    result_file = os.path.join(cfg.OUTPUT_DIR, 'result.txt')
    with open(result_file, 'a' if os.path.exists(result_file) else 'w') as f:
        f.write(result_line)
    return res


if __name__ == "__main__":
    args = default_argument_parser().parse_args()
    main(args)