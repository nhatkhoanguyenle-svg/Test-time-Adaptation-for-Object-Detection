import os
import torch
from collections import OrderedDict
import os
import random
import cv2
import numpy as np
from PIL import Image
import torch
import matplotlib.pyplot as plt

from groundingdino.util.misc import clean_state_dict

import detectron2.utils.comm as comm
from detectron2.utils.logger import setup_logger
from detectron2.evaluation import COCOEvaluator,inference_on_dataset
from detectron2.utils.visualizer import Visualizer, ColorMode
from detectron2.data import MetadataCatalog

from .utils import build_model, build_detection_test_loader, GDINOMapper, Cloud_PascalVOCDetectionEvaluator, print_csv_format
from thop import profile
import random


def _get_fixed_color_map(categories, seed=42):
    """Generate a fixed color map for a list of categories using a fixed random seed."""
    # 固定随机种子，确保每次生成的颜色相同
    random.seed(seed)
    
    color_map = {}
    for cat in categories:
        # 为每个类别分配一个随机但固定的RGB颜色值
        color_map[cat] = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        
    return color_map


class GDINOTrainer:
    def __init__(self, cfg):
        self.cfg = cfg

        ## load pretrained model
        self.model = build_model(self.cfg)
        weight_path = cfg.PRETRINEDMODEL.WEIGHT
        if not os.path.isfile(weight_path):
            raise FileNotFoundError(
                f"GDINO checkpoint not found: {weight_path}\n"
                "Download (IDEA SwinT, ~694MB):\n"
                "  cd GDINO_TTA_MY && bash download_gdino_weights.sh\n"
                "Or set path:\n"
                "  ls ./weights/groundingdino_swint_ogc.pth   # default project layout\n"
                "  export GDINO_WEIGHTS_DIR=/path/to/dir\n"
                "  export GDINO_SWINT_WEIGHT=/path/to/groundingdino_swint_ogc.pth"
            )
        checkpoint = torch.load(weight_path, map_location="cpu")
        self.model.load_state_dict(clean_state_dict(checkpoint["model"]), strict=False)
        ah = getattr(cfg.HYPER, "align_head_weight", "") or ""
        if ah and os.path.isfile(ah) and hasattr(self.model, "align_head"):
            self.model.align_head.load_state_dict(torch.load(ah, map_location="cpu"))
            logger = setup_logger(cfg.OUTPUT_DIR, name=__name__)
            logger.info("Loaded align_head from %s", ah)
        lp = getattr(cfg.HYPER, "liquid_load_path", "") or ""
        if lp and os.path.isfile(lp) and hasattr(self.model, "liquid_state"):
            self.model.liquid_state.load_state_dict_full(torch.load(lp, map_location="cpu"))
            logger = setup_logger(cfg.OUTPUT_DIR, name=__name__)
            logger.info("Loaded liquid_state from %s", lp)
        ep = getattr(cfg.HYPER, "experience_cache_load_path", "") or ""
        if ep and os.path.isfile(ep) and hasattr(self.model, "experience_cache"):
            self.model.experience_cache.load_state_dict(torch.load(ep, map_location="cpu"))
            logger = setup_logger(cfg.OUTPUT_DIR, name=__name__)
            logger.info("Loaded experience_cache from %s", ep)
        # input = torch.randn(3, 600, 600)
        # batched_inputs = [{'height':600, 'width':600, "image": input}]
        # flops, params = profile(self.model, inputs=(batched_inputs, )) 
        # print('flops:{}'.format(flops/1e9), 'G')
        # print('params:{}'.format(params/1e6), 'M')
        ### Please note that since we input the same prompt each time, to save subsequent inference time, 
        ### we add a function for calculating text embedding in "load_state_dict" function.
        del checkpoint
        self.model.eval()           ### for test

        ## construct test dataloader
        self.data_loader = build_detection_test_loader(cfg, mapper=GDINOMapper(cfg))

        ## build evaluators
        if cfg.TEST.EVALUATOR == "COCOeval":
            output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
            dataset_name = cfg.DATASETS.TEST[0]
            self.evaluator = COCOEvaluator(dataset_name, cfg, True, output_folder)
        elif cfg.TEST.EVALUATOR == "VOCeval":                                       ### cfg.TEST.EVALUATOR on all datasets are set as VOCeval
            self.evaluator = Cloud_PascalVOCDetectionEvaluator(cfg)
        else:
            raise ValueError("Unknown test evaluator.")

    def test(self):
        dataset_name = self.cfg.DATASETS.TEST[0]
        logger = setup_logger(self.cfg.OUTPUT_DIR, name = __name__)
        if hasattr(self.model, "reset_idm_cache"):
            self.model.reset_idm_cache()
            logger.info("Reset TTAOD IDM cache (sequential eval)")
        if hasattr(self.model, "reset_cross_sample_graph"):
            self.model.reset_cross_sample_graph()
            logger.info("Reset cross-sample phrase graph (sequential eval)")
        results = OrderedDict()
        results_i = inference_on_dataset(self.model, self.data_loader, self.evaluator)
        results[dataset_name] = results_i
        if comm.is_main_process():
            assert isinstance(
                results_i, dict
            ), "Evaluator must return a dict on the main process. Got {} instead.".format(
                results_i
            )
            logger.info("Evaluation results for {} in csv format:".format(dataset_name))
            print_csv_format(self.cfg, results_i)

        results = list(results.values())[0]
        return results
    def visualize_prediction(
        self,
        image_path: str,
        text_prompt: str,
        output_filename: str = "vis_output.jpg",
        box_threshold: float = 0.3,
        text_threshold: float = 0.25,
        show: bool = False
    ):
        """
        Visualize predictions with per-category colors and save to current directory.

        Args:
            image_path (str): Path to input image.
            text_prompt (str): Comma-separated class names, e.g., "car, person".
            output_filename (str): Filename to save the result in current directory.
            box_threshold (float): Box confidence threshold.
            text_threshold (float): Text grounding threshold.
            show (bool): Whether to display the image.
        """
        # Resolve full output path in current working directory
        output_path = os.path.join(os.getcwd(), output_filename)

        # Load and preprocess image
        image_pil = Image.open(image_path).convert("RGB")
        image = np.array(image_pil)  # HWC, RGB
        image_tensor = torch.as_tensor(image.astype("float32").transpose(2, 0, 1))  # CHW

        height, width = image.shape[:2]
        batched_inputs = [{
            "image": image_tensor,
            "height": height,
            "width": width,
            "text_prompt": text_prompt,
            "box_threshold": box_threshold,
            "text_threshold": text_threshold,
        }]

        # Inference
        with torch.no_grad():
            outputs = self.model(batched_inputs)[0]

        # Parse predictions
        boxes = outputs["instances"].pred_boxes.tensor.cpu().numpy()  # (N, 4)
        scores = outputs["instances"].scores.cpu().numpy()            # (N,)
        print(boxes, scores)

        # Split prompt into clean category names
        categories_from_prompt = [c.strip() for c in text_prompt.split(",")]
        num_classes = len(categories_from_prompt)

        # In Grounding DINO, each score corresponds to one class in order
        # So we assign class index = i % num_classes (in case of multiple instances per class)
        labels = []
        assigned_categories = []
        for i, score in enumerate(scores):
            cls_idx = i % num_classes  # assuming outputs are grouped by class order
            cat_name = categories_from_prompt[cls_idx]
            labels.append(f"{cat_name}: {score:.2f}")
            assigned_categories.append(cat_name)

        # Generate fixed color map
        color_map = _get_fixed_color_map(categories_from_prompt, seed=42)

        # Draw
        v = Visualizer(image[:, :, ::-1], metadata=MetadataCatalog.get("custom"), scale=1.2)

        for box, label, cat in zip(boxes, labels, assigned_categories):
            color_rgb = color_map[cat]
            # Detectron2 expects color in [0, 1] range for RGB
            color_bgr_normalized = (color_rgb[2]/255, color_rgb[1]/255, color_rgb[0]/255)
            v.draw_box(box, edge_color=color_bgr_normalized)
            v.draw_text(label, tuple(box[:2]), color="white", font_size=12, horizontal_alignment="left")  # 关键：让文字从 (text_x, text_y) 向上生长 → 显示在点下方（即框内）)

        result_image = v.get_output().get_image()[:, :, ::-1]  # BGR -> RGB for saving

        # Save to current directory
        cv2.imwrite(output_path, result_image[:, :, ::-1])  # OpenCV uses BGR
        print(f"✅ Visualization saved to: {output_path}")

        # Optionally show
        if show:
            plt.figure(figsize=(12, 8))
            plt.imshow(result_image)
            plt.axis("off")
            plt.tight_layout()
            plt.show()



        


