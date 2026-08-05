import os
import torch
import tempfile
import torchvision.transforms.functional as F
import numpy as np
import copy
import xml.etree.ElementTree as ET
import pandas as pd
from fvcore.transforms.transform import Transform
from PIL import Image
from collections import OrderedDict, defaultdict
from collections.abc import Mapping

import detectron2.data.transforms as T
import detectron2.data.detection_utils as utils
from detectron2.utils.logger import setup_logger
from detectron2.utils import comm
from detectron2.utils.file_io import PathManager
from detectron2.data import MetadataCatalog
import importlib

from detectron2.modeling import META_ARCH_REGISTRY
from detectron2.data.transforms import Augmentation
from detectron2.data.build import trivial_batch_collator, get_detection_dataset_dicts
from detectron2.data.common import DatasetFromList, MapDataset
from detectron2.data.samplers import InferenceSampler
from detectron2.data.dataset_mapper import DatasetMapper
from detectron2.evaluation import DatasetEvaluator



_OPTIONAL_META_ARCH_MODULES = {
    "GDINO_IOU_VISTOKEN_TTAOD": "method.gdino_vistoken_ttaod",
    "GDINO_IOU_VISTOKEN_GRAPH_RESCORE": "method.gdino_vistoken_graph_rescore",
    "GDINO_IOU_VISTOKEN_GRAPH_RESCORE_SOFTMAX": "method.gdino_vistoken_graph_rescore_softmax",
    "GDINO_IOU_VISTOKEN_GRAPH_SCORE_SOFTMAX": "method.gdino_vistoken_graph_inject",
    "GDINO_IOU_VISTOKEN_GRAPH_RESCORE_LOGIT": "method.gdino_vistoken_graph_rescore_logit",
    "GDINO_IOU_VISTOKEN_GRAPH_SCORE_LOGIT": "method.gdino_vistoken_graph_inject",
    "GDINO_IOU_VISTOKEN_ALIGN_A_EXPERIENCE_CACHE": "method.gdino_vistoken_align_experience_cache",
    "GDINO_IOU_VISTOKEN_ALIGN_A_LIQUID_VTOK": "method.gdino_vistoken_align_liquid_vtok",
    "GDINO_IOU_VISTOKEN_GRAPH": "method.gdino_vistoken_graph_inject",
    "GDINO_IOU_VISTOKEN_GRAPH_SCORE": "method.gdino_vistoken_graph_inject",
    "GDINO_IOU_VISTOKEN_GRAPH_SCORE_CROSS_SAMPLE": "method.gdino_vistoken_graph_inject_cross_sample",
    "GDINO_IOU_VISTOKEN_ALIGN_A_GRAPH": "method.gdino_vistoken_graph_inject",
    "GDINO_IOU_VISTOKEN_ALIGN_A_GRAPH_SCORE": "method.gdino_vistoken_graph_inject",
    "GDINO_IOU_VISTOKEN_ALIGN_A_PROTO_ATTN": "method.gdino_vistoken_align_proto",
    "GDINO_IOU_VISTOKEN_ALIGN_A_PROTO_SCORE": "method.gdino_vistoken_align_proto",
    "GDINO_IOU_VISTOKEN_ALIGN_A_LIQUID": "method.gdino_vistoken_align_liquid",
    "GDINO_IOU_VISTOKEN_ALIGN_A_LIQUID_SCORE": "method.gdino_vistoken_align_liquid",
}


def _ensure_meta_arch_registered(meta_arch, logger):
    if meta_arch in META_ARCH_REGISTRY:
        return
    import method  # noqa: F401 — side-effect registration
    if meta_arch in META_ARCH_REGISTRY:
        return
    modpath = _OPTIONAL_META_ARCH_MODULES.get(meta_arch)
    if modpath:
        try:
            importlib.import_module(modpath)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to import optional META_ARCH module '{modpath}' for METHOD={meta_arch}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
    if meta_arch not in META_ARCH_REGISTRY:
        gdino_names = sorted(k for k in META_ARCH_REGISTRY if "GDINO" in k)
        raise KeyError(
            f"No object named '{meta_arch}' found in 'META_ARCH' registry. "
            f"If using TTAOD, sync method/gdino_vistoken_ttaod.py, ttaod_idm.py, "
            f"ttaod_dinov2_spec.py to the server. Registered GDINO methods: {gdino_names}"
        )


def build_model(cfg):
    logger = setup_logger(cfg.OUTPUT_DIR, name = __name__, distributed_rank = comm.get_rank())
    if cfg.PRETRINEDMODEL.ARCHITECTURE == 'GDINO':
        meta_arch = cfg.METHOD
        _ensure_meta_arch_registered(meta_arch, logger)
        model = META_ARCH_REGISTRY.get(meta_arch)(cfg)
        model.to(torch.device(cfg.DEVICE))
        logger.info("PRETRAINED MODEL TYPE: " + meta_arch)
        return model
    else:
        raise NotImplementedError


def build_detection_test_loader(cfg, mapper):
    dataset_name = cfg.DATASETS.TEST[0]
    dataset_dicts = get_detection_dataset_dicts(
        [dataset_name],
        filter_empty=False,
        proposal_files=[
            cfg.DATASETS.PROPOSAL_FILES_TEST[
                list(cfg.DATASETS.TEST).index(dataset_name)
            ]
        ]
        if cfg.MODEL.LOAD_PROPOSALS
        else None,       ###NONE
    )
    dataset = DatasetFromList(dataset_dicts)

    # if mapper is None:
    #     mapper = TESTMapper(cfg, False)

    dataset = MapDataset(dataset, mapper)

    sampler = InferenceSampler(len(dataset))
    batch_sampler = torch.utils.data.sampler.BatchSampler(sampler, 1, drop_last=False)

    data_loader = torch.utils.data.DataLoader(
        dataset,
        num_workers=cfg.DATALOADER.NUM_WORKERS,
        batch_sampler=batch_sampler,
        collate_fn=trivial_batch_collator,
    )
    return data_loader





class GDINOMapper(DatasetMapper):
    def __init__(self, cfg):
        is_train=False
        self.augmentations = T.AugmentationList(build_GDINO_resize(cfg))
        
        self.compute_tight_boxes = False

        # fmt: off
        self.img_format = cfg.INPUT.PRETRINEDMODEL.FORMAT
        self.mask_on = False
        self.mask_format = cfg.INPUT.MASK_FORMAT
        self.keypoint_on = False
        self.load_proposals = False
        self.keypoint_hflip_indices = None

        self.is_train = is_train
        self.logger = setup_logger(cfg.OUTPUT_DIR, name = __name__, distributed_rank = comm.get_rank())

    def __call__(self, dataset_dict):
        """
        test only
        Args:
            dataset_dict (dict): Metadata of one image, in Detectron2 Dataset format.

        Returns:
            dict: a format that builtin models in detectron2 accept
        """
        dataset_dict = copy.deepcopy(dataset_dict)  # it will be modified by code below
        # USER: Write your own image loading if it's not from a file
        from dataset.coco_c_paths import resolve_coco_c_image_file

        file_name = resolve_coco_c_image_file(dataset_dict["file_name"])
        image = utils.read_image(file_name, format=self.img_format)
        # dataset_dict["img_pil"] = Image.fromarray(image.astype("uint8"), "RGB")
        check_image_size(self.logger, dataset_dict, image)
        
        aug_input = T.AugInput(image, sem_seg=None)
        transforms = self.augmentations(aug_input)
        image, sem_seg_gt = aug_input.image, aug_input.sem_seg
        image_shape = image.shape[:2]  # h, w
        dataset_dict["image"] = torch.as_tensor(np.ascontiguousarray(image))

        assert self.is_train==False
        # USER: Modify this if you want to keep them for some reason.
        dataset_dict.pop("annotations", None)
        dataset_dict.pop("sem_seg_file_name", None)
        return dataset_dict

class GDINOResize(Augmentation):
    def __init__(self, min_size, max_size=None):
        assert isinstance(min_size, int)
        super().__init__()
        self._init(locals())

    def get_transform(self, image):
        def get_size_with_aspect_ratio(image_size, size, max_size=None):
            w, h = image_size
            if max_size is not None:
                min_original_size = float(min((w, h)))
                max_original_size = float(max((w, h)))
                if max_original_size / min_original_size * size > max_size:
                    size = int(round(max_size * min_original_size / max_original_size))

            if (w <= h and w == size) or (h <= w and h == size):
                return (h, w)

            if w < h:
                ow = size
                oh = int(size * h / w)
            else:
                oh = size
                ow = int(size * w / h)

            return (oh, ow)

        def get_size(image_size, size, max_size=None):
            if isinstance(size, (list, tuple)):
                return size[::-1]
            else:
                return get_size_with_aspect_ratio(image_size, size, self.max_size)

        img_size = (image.shape[1],image.shape[0])
        size = get_size(img_size, self.min_size, self.max_size)

        return ResizeTransform(img_size,size)


def build_GDINO_resize(cfg,Norm=True):
    min_size = cfg.INPUT.PRETRINEDMODEL.MIN_SIZE_TEST
    max_size = cfg.INPUT.PRETRINEDMODEL.MAX_SIZE_TEST 
    augmentation = [GDINOResize(min_size, max_size)]
    if Norm:
        augmentation.append(build_GDINO_norm(cfg))
    return augmentation

def build_GDINO_norm(cfg):
    norm = cfg.INPUT.PRETRINEDMODEL.NORM
    return NormalizeTransform(norm[0],norm[1])


class ResizeTransform(Transform):
    def __init__(self,source_size, target_size):
        super().__init__()
        self._set_attributes(locals())

    def apply_image(self, img):
        img = Image.fromarray(img.astype("uint8"), "RGB")
        return np.array(F.resize(img, self.target_size))

    def apply_coords(self, coords):
        ratios = tuple(float(s) / float(s_orig) for s, s_orig in zip(self.target_size, self.source_size))
        ratio_width, ratio_height = ratios
        scaled_boxes = coords * torch.as_tensor(
            [ratio_width, ratio_height, ratio_width, ratio_height]
        )
        return scaled_boxes


class NormalizeTransform(Transform):
    def __init__(self, mean, std):
        super().__init__()
        self._set_attributes(locals())
    
    def apply_image(self, img):
        img = F.to_tensor(img)
        return F.normalize(img, mean=self.mean, std=self.std).cpu().numpy()

    def apply_coords(self, coords):
        return coords
   
def check_image_size(logger, dataset_dict, image):
    """
    Raise an error if the image does not match the size specified in the dict.
    """
    if "width" in dataset_dict or "height" in dataset_dict:
        image_wh = (image.shape[1], image.shape[0])
        expected_wh = (dataset_dict["width"], dataset_dict["height"])
        if not image_wh == expected_wh:
            logger.info(
                "Mismatched image shape{}, got {}, expect {}.".format(
                    " for image " + dataset_dict["file_name"]
                    if "file_name" in dataset_dict
                    else "",
                    image_wh,
                    expected_wh,
                )
                + " Please check the width/height in your annotation. " \
                + f"Use  {expected_wh} for anno file as gt."
            )

    # To ensure bbox always remap to original image size
    if "width" not in dataset_dict:
        dataset_dict["width"] = image.shape[1]
    if "height" not in dataset_dict:
        dataset_dict["height"] = image.shape[0]


class Cloud_PascalVOCDetectionEvaluator(DatasetEvaluator):
    """
    Evaluate Pascal VOC style AP for Pascal VOC dataset.
    It contains a synchronization, therefore has to be called from all ranks.

    Note that the concept of AP can be implemented in different ways and may not
    produce identical results. This class mimics the implementation of the official
    Pascal VOC Matlab API, and should produce similar but not identical results to the
    official API.
    """

    def __init__(self,cfg):
        """
        Args:
            dataset_name (str): name of the dataset, e.g., "voc_2007_test"
        """
        dataset_name = cfg.DATASETS.TEST[0]
        self._dataset_name = dataset_name
        meta = MetadataCatalog.get(dataset_name)

        from dataset.pascal_c_paths import resolve_voc_eval_root

        split = getattr(meta, "split", "test")
        voc_root = resolve_voc_eval_root(meta.dirname, split)

        # Too many tiny files, download all to local for speed.
        annotation_dir_local = PathManager.get_local_path(
            os.path.join(voc_root, "Annotations/")
        )
        self._anno_file_template = os.path.join(annotation_dir_local, "{}.xml")
        self._image_set_path = os.path.join(voc_root, "ImageSets", "Main", split + ".txt")
        self._class_names = meta.thing_classes
        assert meta.year in [2007, 2012], meta.year
        self._is_2007 = meta.year == 2007
        self._cpu_device = torch.device("cpu")
        self._logger = setup_logger(cfg.OUTPUT_DIR, name = __name__, distributed_rank = comm.get_rank())
        self.cfg = cfg

    def reset(self):
        self._predictions = defaultdict(list)  # class name -> list of prediction strings

    def process(self, inputs, outputs):
        for input, output in zip(inputs, outputs):
            image_id = input["image_id"]
            instances = output["instances"].to(self._cpu_device)
            boxes = instances.pred_boxes.tensor.numpy()
            scores = instances.scores.tolist()
            classes = instances.pred_classes.tolist()
            for box, score, cls in zip(boxes, scores, classes):
                xmin, ymin, xmax, ymax = box
                # These two are deleted because when the data is loaded, 
                # Faster RCNN is trained with the transformed data. 
                # But GDINO is not trained in this way, so the output does not need to be transformed.
                # xmin += 1
                # ymin += 1
                self._predictions[cls].append(
                    f"{image_id} {score:.3f} {xmin:.1f} {ymin:.1f} {xmax:.1f} {ymax:.1f}"
                )

    def evaluate(self):
        """
        Returns:
            dict: has a key "segm", whose value is a dict of "AP", "AP50", and "AP75".
        """

        all_predictions = comm.gather(self._predictions, dst=0)
        if not comm.is_main_process():
            return
        predictions = defaultdict(list)
        for predictions_per_rank in all_predictions:
            for clsid, lines in predictions_per_rank.items():
                predictions[clsid].extend(lines)
        del all_predictions

        if self.cfg.TEST.SAVE_DETECTION_PKLS:
            import pickle
            f = open(os.path.join(self.cfg.OUTPUT_DIR,'detections.pckl'), 'wb')
            pickle.dump([predictions, self._image_set_path, self._anno_file_template, self._class_names], f)
            f.close()

        self._logger.info(
            "Evaluating {} using {} metric. "
            "Note that results do not use the official Matlab API.".format(
                self._dataset_name, 2007 if self._is_2007 else 2012
            )
        )

        with tempfile.TemporaryDirectory(prefix="pascal_voc_eval_") as dirname:
            res_file_template = os.path.join(dirname, "{}.txt")

            aps = defaultdict(list)  # iou -> ap per class
            for cls_id, cls_name in enumerate(self._class_names):
                lines = predictions.get(cls_id, [""])

                with open(res_file_template.format(cls_name), "w") as f:
                    f.write("\n".join(lines))

                for thresh in range(50, 100, 5):
                    rec, prec, ap = voc_eval(
                        res_file_template,
                        self._anno_file_template,
                        self._image_set_path,
                        cls_name,
                        ovthresh=thresh / 100.0,
                        use_07_metric=self._is_2007,
                    )
                    aps[thresh].append(ap * 100)

        ret = OrderedDict()
        mAP = {iou: np.mean(x) for iou, x in aps.items()}
        ret["bbox"] = {"AP": np.mean(list(mAP.values())), "AP50": mAP[50], "AP75": mAP[75]}

        #Add the codes for AP50
        for idx, name in enumerate(self._class_names):
            ret["bbox"].update({"AP50-" + name: aps[50][idx]})

        return ret

def voc_eval(detpath, annopath, imagesetfile, classname, ovthresh=0.5, use_07_metric=False):
    """rec, prec, ap = voc_eval(detpath,
                                annopath,
                                imagesetfile,
                                classname,
                                [ovthresh],
                                [use_07_metric])

    Top level function that does the PASCAL VOC evaluation.

    detpath: Path to detections
        detpath.format(classname) should produce the detection results file.
    annopath: Path to annotations
        annopath.format(imagename) should be the xml annotations file.
    imagesetfile: Text file containing the list of images, one image per line.
    classname: Category name (duh)
    [ovthresh]: Overlap threshold (default = 0.5)
    [use_07_metric]: Whether to use VOC07's 11 point AP computation
        (default False)
    """
    # assumes detections are in detpath.format(classname)
    # assumes annotations are in annopath.format(imagename)
    # assumes imagesetfile is a text file with each line an image name

    # first load gt
    # read list of images
    with PathManager.open(imagesetfile, "r") as f:
        lines = f.readlines()
    imagenames = [x.strip() for x in lines]

    # load annots
    recs = {}
    for imagename in imagenames:
        recs[imagename] = parse_rec(annopath.format(imagename))

    # extract gt objects for this class
    class_recs = {}
    npos = 0
    for imagename in imagenames:
        R = [obj for obj in recs[imagename] if obj["name"] == classname]
        bbox = np.array([x["bbox"] for x in R])
        # To ensure compatibility with numpy 1.24.4
        try: difficult = np.array([x["difficult"] for x in R]).astype(np.bool)
        except: difficult = np.array([x["difficult"] for x in R]).astype(np.bool_)
        det = [False] * len(R)
        npos = npos + sum(~difficult)
        class_recs[imagename] = {"bbox": bbox, "difficult": difficult, "det": det}

    # read dets
    detfile = detpath.format(classname)
    with open(detfile, "r") as f:
        lines = f.readlines()

    splitlines = [x.strip().split(" ") for x in lines]
    image_ids = [x[0] for x in splitlines]
    confidence = np.array([float(x[1]) for x in splitlines])
    BB = np.array([[float(z) for z in x[2:]] for x in splitlines]).reshape(-1, 4)

    # sort by confidence
    sorted_ind = np.argsort(-confidence)
    BB = BB[sorted_ind, :]
    image_ids = [image_ids[x] for x in sorted_ind]

    # go down dets and mark TPs and FPs
    nd = len(image_ids)
    tp = np.zeros(nd)
    fp = np.zeros(nd)
    for d in range(nd):
        R = class_recs[image_ids[d]]
        bb = BB[d, :].astype(float)
        ovmax = -np.inf
        BBGT = R["bbox"].astype(float)

        if BBGT.size > 0:
            # compute overlaps
            # intersection
            ixmin = np.maximum(BBGT[:, 0], bb[0])
            iymin = np.maximum(BBGT[:, 1], bb[1])
            ixmax = np.minimum(BBGT[:, 2], bb[2])
            iymax = np.minimum(BBGT[:, 3], bb[3])
            iw = np.maximum(ixmax - ixmin + 1.0, 0.0)
            ih = np.maximum(iymax - iymin + 1.0, 0.0)
            inters = iw * ih

            # union
            uni = (
                (bb[2] - bb[0] + 1.0) * (bb[3] - bb[1] + 1.0)
                + (BBGT[:, 2] - BBGT[:, 0] + 1.0) * (BBGT[:, 3] - BBGT[:, 1] + 1.0)
                - inters
            )

            overlaps = inters / uni
            ovmax = np.max(overlaps)
            jmax = np.argmax(overlaps)

        if ovmax > ovthresh:
            if not R["difficult"][jmax]:
                if not R["det"][jmax]:
                    tp[d] = 1.0
                    R["det"][jmax] = 1
                else:
                    fp[d] = 1.0
        else:
            fp[d] = 1.0

    # compute precision recall
    fp = np.cumsum(fp)
    tp = np.cumsum(tp)
    rec = tp / float(npos)
    # avoid divide by zero in case the first detection matches a difficult
    # ground truth
    prec = tp / np.maximum(tp + fp, np.finfo(np.float64).eps)
    ap = voc_ap(rec, prec, use_07_metric)

    return rec, prec, ap


def parse_rec(filename):
    """Parse a PASCAL VOC xml file."""
    with PathManager.open(filename) as f:
        tree = ET.parse(f)
    objects = []
    for obj in tree.findall("object"):
        obj_struct = {}
        obj_struct["name"] = obj.find("name").text
        # 匹配数据集
        try: obj_struct["pose"] = obj.find("pose").text
        except: obj_struct["pose"] = 'Frontal'
        try: obj_struct["truncated"] = int(obj.find("truncated").text) 
        except: obj_struct["truncated"] = 0
        try: obj_struct["difficult"] = int(obj.find("difficult").text)
        except: obj_struct["difficult"] = 0
        bbox = obj.find("bndbox")
        obj_struct["bbox"] = [
            int(bbox.find("xmin").text),
            int(bbox.find("ymin").text),
            int(bbox.find("xmax").text),
            int(bbox.find("ymax").text),
        ]
        objects.append(obj_struct)

    return objects


def voc_ap(rec, prec, use_07_metric=False):
    """Compute VOC AP given precision and recall. If use_07_metric is true, uses
    the VOC 07 11-point method (default:False).
    """
    if use_07_metric:
        # 11 point metric
        ap = 0.0
        for t in np.arange(0.0, 1.1, 0.1):
            if np.sum(rec >= t) == 0:
                p = 0
            else:
                p = np.max(prec[rec >= t])
            ap = ap + p / 11.0
    else:
        # correct AP calculation
        # first append sentinel values at the end
        mrec = np.concatenate(([0.0], rec, [1.0]))
        mpre = np.concatenate(([0.0], prec, [0.0]))

        # compute the precision envelope
        for i in range(mpre.size - 1, 0, -1):
            mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])

        # to calculate area under PR curve, look for points
        # where X axis (recall) changes value
        i = np.where(mrec[1:] != mrec[:-1])[0]

        # and sum (\Delta recall) * prec
        ap = np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])
    return ap


def print_csv_format(cfg, results):
    """
    Print main metrics in a format similar to Detectron,
    so that they are easy to copypaste into a spreadsheet.

    Args:
        results (OrderedDict[dict]): task_name -> {metric -> score}
            unordered dict can also be printed, but in arbitrary order
    """
    assert isinstance(results, Mapping) or not len(results), results
    logger = setup_logger(cfg.OUTPUT_DIR, name = __name__, distributed_rank = comm.get_rank())
    for task, res in results.items():
        if isinstance(res, Mapping):
            important_res = [(k, v) for k, v in res.items()]
            df = pd.DataFrame(important_res, columns=["Metric", "Value"])
            df["Task"] = task
            df = df[["Task"] + list(df.columns[:-1])]
            logger.info("\n"+df.to_markdown(index=False))
            per_class_res = ["{}:{} ".format(k.split("-")[1],round(v,4)) for k, v in res.items() if "-" in k]
            logger.info("".join(per_class_res))
        else:
            logger.info(f"copypaste: {task}={res}")
