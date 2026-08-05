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
from typing import Dict, List
from detectron2.modeling.meta_arch.build import META_ARCH_REGISTRY
from detectron2.config import configurable
import torch
from torch import nn
import torch.nn.functional as F
import os
import groundingdino
from torchvision.ops import roi_align, nms
from groundingdino.util.slconfig import SLConfig
from groundingdino.models import build_model
from groundingdino.util.vl_utils import build_captions_and_token_span, create_positive_map_from_span
from detectron2.data import MetadataCatalog
from detectron2.structures import Boxes, Instances

try:
    from .gdino_backbone import load_gdino_backbone_config, gdino_visual_dim
except ModuleNotFoundError:
    import importlib.util

    def _load_gdino_backbone_fallback():
        here = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(here, "gdino_backbone.py")
        if os.path.isfile(path):
            spec = importlib.util.spec_from_file_location("gdino_backbone", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod.load_gdino_backbone_config, mod.gdino_visual_dim

        _ROOT = os.path.dirname(here)
        _SPECS = {
            "swinT": ("GroundingDINO_SwinT_OGC.py", 192, "groundingdino_swint_ogc.pth"),
            "swinB": ("GroundingDINO_SwinB_cfg.py", 256, "groundingdino_swinb_cogcoor.pth"),
            "swinL": ("GroundingDINO_SwinL_cfg.py", 192, "groundingdino_swinl_cogcoor.pth"),
        }

        def load_gdino_backbone_config(model_type: str) -> str:
            t = str(model_type)
            if t not in _SPECS:
                raise NotImplementedError(f"Unsupported backbone '{model_type}'")
            name = _SPECS[t][0]
            local = os.path.join(_ROOT, "configs", "groundingdino", name)
            if os.path.isfile(local):
                return local
            pkg = os.path.join(groundingdino.__path__[0], "config", name)
            if os.path.isfile(pkg):
                return pkg
            raise FileNotFoundError(f"Missing config for {t}: {local} or {pkg}")

        def gdino_visual_dim(model_type: str) -> int:
            t = str(model_type)
            if t not in _SPECS:
                raise NotImplementedError(f"Unsupported backbone '{model_type}'")
            return _SPECS[t][1]

        return load_gdino_backbone_config, gdino_visual_dim

    load_gdino_backbone_config, gdino_visual_dim = _load_gdino_backbone_fallback()
from detectron2.utils.logger import setup_logger
from detectron2.utils import comm
from groundingdino.util.misc import nested_tensor_from_tensor_list, NestedTensor, inverse_sigmoid

import os


from .utils import generate_masks_with_special_tokens_and_transfer_map


def _mean_over_token_span_slice(token_embeddings: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """Mean over [start:end); empty or inverted spans fall back to one token to avoid NaN."""
    L = token_embeddings.shape[0]
    start = max(0, min(int(start), L - 1))
    end = int(end)
    if end <= start:
        return token_embeddings[start].clone()
    end = min(end, L)
    if end <= start:
        return token_embeddings[start].clone()
    return token_embeddings[start:end].mean(dim=0)


def _embedding_from_token_span(token_embeddings: torch.Tensor, span) -> torch.Tensor:
    """
    Pool token embeddings for one phrase. GDINO token_spans may be:
      - int: single token index
      - [start, end]: mean(token_embeddings[start:end])
      - [[start, end]]: same as above (extra list wrapper from build_captions_and_token_span)
      - [[s1,e1], [s2,e2], ...]: mean of per-span means (disjoint fragments)
    """
    if isinstance(span, int):
        idx = int(span)
        idx = max(0, min(idx, token_embeddings.shape[0] - 1))
        return token_embeddings[idx]
    if not isinstance(span, (list, tuple)):
        raise ValueError(f"Unsupported span format: {span}")
    # Unwrap [[a, b]] -> [a, b]
    if len(span) == 1 and isinstance(span[0], (list, tuple)) and len(span[0]) == 2:
        span = span[0]
    # Flat pair [start, end] (token indices, half-open slice)
    if len(span) == 2 and all(not isinstance(x, (list, tuple)) for x in span):
        start, end = int(span[0]), int(span[1])
        return _mean_over_token_span_slice(token_embeddings, start, end)
    # Multiple disjoint spans
    parts = []
    for part in span:
        if isinstance(part, (list, tuple)) and len(part) == 2:
            s, e = int(part[0]), int(part[1])
            parts.append(_mean_over_token_span_slice(token_embeddings, s, e))
        else:
            raise ValueError(f"Unsupported span format: {span}")
    return torch.stack(parts, dim=0).mean(dim=0)


__all__ = ["GDINO"]

            

@META_ARCH_REGISTRY.register()
class GDINO_IOU_VISTOKEN(nn.Module):
    @configurable
    def __init__(
        self,
        *,
        type: str = "",
        device: str = "",
        classes: tuple = "",
        test_threshold: float = 0.25,
        topk : int = 5,
        nms_iou_threshold : float = 0.6,
        feature_map: int = 0,
        logger
    ):
        super().__init__()
        self.type = type
        model_config_path = load_gdino_backbone_config(self.type)
        args = SLConfig.fromfile(model_config_path)
        args.device = device
        self.test_threshold = test_threshold
        self.target_device = device
        self.topk = topk
        self.nms_iou_threshhold = nms_iou_threshold
        self.feature_map = feature_map
        self.model = build_model(args)
        self.classes = classes
        captions, cat2tokenspan = build_captions_and_token_span(self.classes, True)
        tokenspanlist = [cat2tokenspan[cat] for cat in self.classes]
        # assert([captions[i[0][0]:i[0][1]]  for i in tokenspanlist]==self.classes)
        self.caption = captions
        self.caption = self.caption.lower().strip()
        if not self.caption.endswith("."):
            self.caption = self.caption + "."
        self.token_spans = tokenspanlist
        logger.info("GDINO Model Type: {}".format(type))
        logger.info("Input text prompt:{}".format(self.caption))
        #  # Add a fixed projection head: visual feat (C_v) -> text space (d_model)
        # visual_dim = self.model.backbone[0].num_channels[0]  # e.g., 256 for SwinT
        # text_dim = self.model.d_model  # e.g., 256
        # self.visual_to_text_proj = nn.Linear(visual_dim, text_dim, bias=False)
        visual_dim = gdino_visual_dim(self.type)
        text_dim = 256  # usually 256
        self.visual_to_text_proj = nn.Linear(visual_dim, text_dim, bias=False)
        if visual_dim == text_dim:
            self.visual_to_text_proj.weight.data.copy_(torch.eye(text_dim))
        else:
            nn.init.normal_(self.visual_to_text_proj.weight, std=0.02)
        self.visual_to_text_proj.requires_grad_(False)
        # Optional: initialize with identity if dims match, or random
        if visual_dim == text_dim:
            self.visual_to_text_proj.weight.data.copy_(torch.eye(text_dim))
        else:
            nn.init.normal_(self.visual_to_text_proj.weight, std=0.02)
        self.visual_to_text_proj.requires_grad_(False)  # freeze
        # Freeze the entire Grounding DINO model
        for param in self.model.parameters():
            param.requires_grad_(False)
        # 在 __init__ 中初始化（假设你有一个 caption 或 phrase 的唯一标识）
        self.visual_memory = {}  # key: phrase_str, value: {"feat": tensor, "count": int}

        # 或者如果你只处理一个固定文本（如单 caption 测试）：
        self.ema_visual_feat = None
        self.ema_momentum = 0.9  # 可调
        self.model.eval()  # ensure no dropout/bn updates
        
    @classmethod
    def from_config(cls, cfg):
        return {
            "type": cfg.PRETRINEDMODEL.TYPE,
            "device": cfg.DEVICE,
            "classes":MetadataCatalog.get(cfg.DATASETS.TEST[0]).thing_classes,
            "test_threshold":cfg.PRETRINEDMODEL.TEST_THRESHOLD,
            "topk": cfg.HYPER.topk,
            "nms_iou_threshold": cfg.HYPER.nms_iou_threshold,
            "feature_map": cfg.HYPER.feature_map,
            "logger":setup_logger(cfg.OUTPUT_DIR, name = __name__, distributed_rank = comm.get_rank())
        }

    @property
    def device(self):
        return self.target_device
    
    def forward(self, batched_inputs: List[Dict[str, torch.Tensor]]):
        # print(batched_inputs[0]["image"].shape)
        images = [x["image"].to(self.device) for x in batched_inputs]
        bs = len(images)
        assert bs == 1
        with torch.no_grad():
            boxes, labels, scores, probs = self.get_grounding_output(images[0])
            assert boxes.size(0)==labels.size(0)==scores.size(0)==probs.size(0)
        # print(boxes,labels,scores,probs)
        # print(boxes)
        pred_dict = {
            "boxes": boxes,
            "size": [batched_inputs[0]['height'], batched_inputs[0]['width']],  # H,W
        }
        boxes = self.resize_boxes(pred_dict)
        assert len(boxes) == len(labels), "boxes and labels must have same length"
        assert len(scores) == len(labels), "scores and labels must have same length"
        size = (batched_inputs[0]['height'], batched_inputs[0]['width'])
        output = Instances(size)
        bo = Boxes(boxes)
        bo.clip(size)
        output.pred_boxes = bo
        output.scores = scores
        output.pred_classes = labels
        output.set('probs',probs)
        outputs = {"instances": output}
        return [outputs]
    def resize_boxes(self, tgt):
        H, W = tgt["size"]
        boxes = tgt["boxes"]  # xyxy normalized
        if boxes.numel() == 0:
            return boxes
        scale = torch.tensor([W, H, W, H], device=boxes.device)
        return boxes * scale

    def extract_roi_visual_feature(self, image_tensor, boxes, backbone_features, output_size=7):
        """
        Extract RoI visual features from backbone feature maps.
        boxes: normalized xyxy, shape [N, 4]
        backbone_features: list of NestedTensor from encoder
        """
        device = image_tensor.device
        H, W = image_tensor.shape[-2:]
        
        # Denormalize boxes to absolute coordinates
        boxes_abs = boxes.clone()
        boxes_abs[:, [0, 2]] *= W
        boxes_abs[:, [1, 3]] *= H
        
        # Ensure boxes are valid
        valid_boxes = (boxes_abs[:, 2] > boxes_abs[:, 0]) & (boxes_abs[:, 3] > boxes_abs[:, 1])
        boxes_abs = boxes_abs[valid_boxes]

        if len(boxes_abs) == 0:
            return None  # 或者返回空张量 torch.zeros((0, feat.size(1), output_size, output_size), device=device)

        # Use the highest resolution feature map (index 0)
        feat = backbone_features[self.feature_map].tensors  # [1, C, H_f, W_f]
        
        # Calculate spatial scale based on the ratio between original image and feature map size
        spatial_scale_w = feat.shape[-1] / W
        spatial_scale_h = feat.shape[-2] / H
        spatial_scale = min(spatial_scale_w, spatial_scale_h)  # 使用最小的比例以避免越界

        # Create box list with batch index
        box_batch = []
        for i, box in enumerate(boxes_abs):
            box_batch.append(torch.cat([torch.full((1, 1), float(0), device=device), box.unsqueeze(0)], dim=1))
        if not box_batch:
            return None
        box_batch = torch.cat(box_batch, dim=0)  # [N, 5]

        # Perform ROIAlign
        roi_feats = roi_align(
            input=feat,
            boxes=box_batch,
            output_size=(output_size, output_size),
            spatial_scale=spatial_scale,
            aligned=True
        )
        
        # 如果需要固定大小的特征向量，可以在此处添加池化操作
        # roi_feats = roi_feats.mean(dim=[-1, -2])  # [N, C]
        
        return roi_feats  # 返回 [N, C, output_size, output_size]
    
    def cal_text_dict(self):
        captions = [self.caption]
        # encoder texts
        tokenized = self.model.tokenizer(captions, padding="longest", return_tensors="pt").to(self.device)
        (text_self_attention_masks, position_ids, cate_to_token_mask_list,) = generate_masks_with_special_tokens_and_transfer_map(tokenized, self.model.specical_tokens, self.model.tokenizer)

        if text_self_attention_masks.shape[1] > self.model.max_text_len:
            text_self_attention_masks = text_self_attention_masks[:, : self.model.max_text_len, : self.model.max_text_len]
            position_ids = position_ids[:, : self.model.max_text_len]
            tokenized["input_ids"] = tokenized["input_ids"][:, : self.model.max_text_len]
            tokenized["attention_mask"] = tokenized["attention_mask"][:, : self.model.max_text_len]
            tokenized["token_type_ids"] = tokenized["token_type_ids"][:, : self.model.max_text_len]

        # extract text embeddings
        if self.model.sub_sentence_present:
            tokenized_for_encoder = {k: v for k, v in tokenized.items() if k != "attention_mask"}
            tokenized_for_encoder["attention_mask"] = text_self_attention_masks
            tokenized_for_encoder["position_ids"] = position_ids
        else:
            # import ipdb; ipdb.set_trace()
            tokenized_for_encoder = tokenized

        bert_output = self.model.bert(**tokenized_for_encoder)  # bs, 195, 768

        encoded_text = self.model.feat_map(bert_output["last_hidden_state"])  # bs, 195, d_model
        text_token_mask = tokenized.attention_mask.bool()  # bs, 195
        # text_token_mask: True for nomask, False for mask
        # text_self_attention_masks: True for nomask, False for mask

        if encoded_text.shape[1] > self.model.max_text_len:
            encoded_text = encoded_text[:, : self.model.max_text_len, :]
            text_token_mask = text_token_mask[:, : self.model.max_text_len]
            position_ids = position_ids[:, : self.model.max_text_len]
            text_self_attention_masks = text_self_attention_masks[
                :, : self.model.max_text_len, : self.model.max_text_len
            ]

        self.text_dict = {
            "encoded_text": encoded_text,  # bs, 195, d_model
            "text_token_mask": text_token_mask,  # bs, 195
            "position_ids": position_ids,  # bs, 195
            "text_self_attention_masks": text_self_attention_masks,  # bs, 195,195
        }
        self.caption_tokenizer = self.model.tokenizer(self.caption)
        
    def _get_phrase_embeddings(self) -> torch.Tensor:
        """
        Extract phrase-level embeddings from self.text_dict and self.token_spans.
        Returns:
            phrase_embeds: [N_phrase, d_model]
        """
        encoded_text = self.text_dict["encoded_text"]  # [bs, L, d_model]
        assert encoded_text.shape[0] == 1, "Batch size must be 1 for phrase extraction"
        token_embeddings = encoded_text[0]  # [L, d_model]

        phrase_embeds = []
        for span in self.token_spans:
            phrase_embeds.append(_embedding_from_token_span(token_embeddings, span))

        return torch.stack(phrase_embeds, dim=0)  # [N_phrase, d_model]
    def get_grounding_output(self, image):
        with torch.no_grad():
            samples = image[None]
            if isinstance(samples, (list, torch.Tensor)):
                samples = nested_tensor_from_tensor_list(samples)

            # ===== First Forward Pass (原始文本) =====
            temp_text_dict = self.text_dict.copy()
            self.model.set_image_tensor(samples)

            # Extract multi-scale features
            srcs, masks = [], []
            for l, feat in enumerate(self.model.features):
                src, mask = feat.decompose()
                srcs.append(self.model.input_proj[l](src))
                masks.append(mask)
            if self.model.num_feature_levels > len(srcs):
                _len_srcs = len(srcs)
                for l in range(_len_srcs, self.model.num_feature_levels):
                    if l == _len_srcs:
                        src = self.model.input_proj[l](self.model.features[-1].tensors)
                    else:
                        src = self.model.input_proj[l](srcs[-1])
                    m = samples.mask
                    mask = F.interpolate(m[None].float(), size=src.shape[-2:]).to(torch.bool)[0]
                    pos_l = self.model.backbone[1](NestedTensor(src, mask)).to(src.dtype)
                    srcs.append(src)
                    masks.append(mask)
                    self.model.poss.append(pos_l)

            input_query_bbox = input_query_label = attn_mask = dn_meta = None
            hs, reference, hs_enc, ref_enc, init_box_proposal = self.model.transformer(
                srcs, masks, input_query_bbox, self.model.poss, input_query_label, attn_mask, temp_text_dict
            )

            # Get first-pass outputs
            layer_ref_sig = reference[-2]
            layer_bbox_embed = self.model.bbox_embed[-1]
            layer_hs = hs[-1]
            layer_delta_unsig = layer_bbox_embed(layer_hs)
            layer_outputs_unsig = layer_delta_unsig + inverse_sigmoid(layer_ref_sig)
            outputs_coord = layer_outputs_unsig.sigmoid()

            layer_cls_embed = self.model.class_embed[-1]
            outputs_class = layer_cls_embed(layer_hs, temp_text_dict)

            logits = outputs_class.sigmoid()[0]  # (nq, L_text)
            boxes_cxcywh = outputs_coord[0]      # (nq, 4)
            boxes = torch.stack([
                boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2,
                boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2,
                boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] / 2,
                boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] / 2,
            ], dim=1).clamp(0.0, 1.0)

            # Get phrase-level scores (first pass)
            positive_maps_orig = create_positive_map_from_span(
                self.caption_tokenizer,
                token_span=self.token_spans
            ).to(image.device)  # [num_phrases, L_text]
            logits_for_phrases = positive_maps_orig @ logits.T  # [num_phrases, nq]
            max_probs, _ = logits_for_phrases.max(dim=0)       # [nq]
            topk_idx = torch.topk(max_probs, k=min(self.topk, len(max_probs)), largest=True).indices
            top_boxes = boxes[topk_idx]
            top_scores = max_probs[topk_idx]

            # ===== 构建增强文本：添加视觉 token =====
            refined_text_dict = self.text_dict.copy()
            orig_encoded_text = self.text_dict["encoded_text"]  # [1, L_text, d]
            original_text_length = orig_encoded_text.shape[1]
            orig_encoded_text_norm = F.normalize(orig_encoded_text, p=1, dim=-1)
            all_tokens = [orig_encoded_text_norm[0]]  # [L_text, d]

            # 准备视觉 token 及其 phrase 映射
            visual_token_list = []
            visual_token_phrase_ids = []  # 每个视觉 token 对应的 phrase index

            if top_scores.numel() > 0 and top_scores.max() > 0.1:
                phrase_assignments = logits_for_phrases.argmax(dim=0)  # [nq]
                valid_top_idx = topk_idx
                valid_phrase_ids = phrase_assignments[valid_top_idx]
                valid_boxes = top_boxes
                valid_scores = top_scores

                # Group by phrase
                phrase_to_data = {}
                for i, pid in enumerate(valid_phrase_ids):
                    pid = pid.item()
                    if pid not in phrase_to_data:
                        phrase_to_data[pid] = {'boxes': [], 'scores': []}
                    phrase_to_data[pid]['boxes'].append(valid_boxes[i])
                    phrase_to_data[pid]['scores'].append(valid_scores[i])

                # Process each phrase
                for pid, data in phrase_to_data.items():
                    boxes_list = torch.stack(data['boxes'])      # [N, 4]
                    scores_list = torch.stack(data['scores'])    # [N]

                    # NMS
                    keep = nms(boxes_list, scores_list, iou_threshold=self.nms_iou_threshhold)
                    boxes_list = boxes_list[keep]
                    scores_list = scores_list[keep]

                    # Extract RoI features
                    roi_feats = self.extract_roi_visual_feature(
                        image, boxes_list, self.model.features, output_size=7
                    )
                    if roi_feats is None or roi_feats.shape[0] == 0:
                        continue

                    visual_feat = roi_feats.mean(dim=[-1, -2])  # [N, C]
                    z = self.visual_to_text_proj(visual_feat)   # [N, d_model]
                    z = F.normalize(z, p=1, dim=-1)

                    visual_token_list.append(z)
                    visual_token_phrase_ids.extend([pid] * z.shape[0])

            # 拼接视觉 token
            visual_tokens = torch.cat(visual_token_list, dim=0) if visual_token_list else None
            num_visual = visual_tokens.shape[0] if visual_tokens is not None else 0
            L_text = original_text_length
            L_total = L_text + num_visual

            if visual_tokens is not None:
                all_tokens.append(visual_tokens)
            final_embeddings = torch.cat(all_tokens, dim=0)  # [L_total, d]
            # refined_text_dict["encoded_text"] = final_embeddings.unsqueeze(0)

            # 更新 text_token_mask
            original_mask = refined_text_dict["text_token_mask"].squeeze(0)  # [L_text]
            if num_visual > 0:
                visual_mask = torch.ones(num_visual, dtype=torch.bool, device=image.device)
                new_mask = torch.cat([original_mask, visual_mask], dim=0)
            else:
                new_mask = original_mask
            # refined_text_dict["text_token_mask"] = new_mask.unsqueeze(0)
            # ===== 构建增强文本：添加视觉 token =====
            refined_text_dict = {}

            # 1. encoded_text: 拼接原始 + 视觉 tokens
            orig_encoded_text = self.text_dict["encoded_text"]  # [1, L_text, d]
            orig_encoded_text_norm = F.normalize(orig_encoded_text, p=2, dim=-1)
            L_text = orig_encoded_text.shape[1]

            if visual_tokens is not None:
                final_embeddings = torch.cat([orig_encoded_text_norm[0], visual_tokens], dim=0)  # [L_total, d]
            else:
                final_embeddings = orig_encoded_text_norm[0]
            refined_text_dict["encoded_text"] = final_embeddings.unsqueeze(0)  # [1, L_total, d]

            # 2. text_token_mask: 原始 mask + 新增视觉 tokens（全部可见）
            original_mask = self.text_dict["text_token_mask"][0]  # [L_text]
            if visual_tokens is not None:
                visual_mask = torch.ones(visual_tokens.shape[0], dtype=torch.bool, device=image.device)
                new_mask = torch.cat([original_mask, visual_mask], dim=0)  # [L_total]
            else:
                new_mask = original_mask
            refined_text_dict["text_token_mask"] = new_mask.unsqueeze(0)  # [1, L_total]

            # 3. position_ids: 延续原始位置编号
            original_pos_ids = self.text_dict["position_ids"][0]  # [L_text]
            L_total = new_mask.shape[0]
            if visual_tokens is not None:
                visual_pos_ids = torch.arange(L_text, L_total, device=image.device)
                new_pos_ids = torch.cat([original_pos_ids, visual_pos_ids], dim=0)
            else:
                new_pos_ids = original_pos_ids
            refined_text_dict["position_ids"] = new_pos_ids.unsqueeze(0)  # [1, L_total]

            L_total = refined_text_dict["encoded_text"].shape[1]
            full_attn_mask = torch.ones(L_total, L_total, dtype=torch.bool, device=image.device)

            # 如果你想更严格（比如文本不能看视觉），可以做掩码，但一般允许交互更好
            # For now, use full attention.
            refined_text_dict["text_self_attention_masks"] = full_attn_mask.unsqueeze(0)  # [1, L_total, L_total]
            # print(refined_text_dict["text_token_mask"])
            # ===== Second Forward Pass =====
            # input_query_bbox = input_query_label = attn_mask = dn_meta = None
            hs2, reference2, _, _, _ = self.model.transformer(
                srcs, masks, input_query_bbox, self.model.poss, input_query_label, attn_mask, refined_text_dict
            )

            layer_hs2 = hs2[-1]
            layer_delta_unsig2 = layer_bbox_embed(layer_hs2)
            layer_ref_sig2 = reference2[-2]
            layer_outputs_unsig2 = layer_delta_unsig2 + inverse_sigmoid(layer_ref_sig2)
            outputs_coord2 = layer_outputs_unsig2.sigmoid()
            outputs_class2 = layer_cls_embed(layer_hs2, refined_text_dict)

            logits2 = outputs_class2.sigmoid()[0]  # [nq, L_total]
            boxes_cxcywh2 = outputs_coord2[0]
            boxes2 = torch.stack([
                boxes_cxcywh2[:, 0] - boxes_cxcywh2[:, 2] / 2,
                boxes_cxcywh2[:, 1] - boxes_cxcywh2[:, 3] / 2,
                boxes_cxcywh2[:, 0] + boxes_cxcywh2[:, 2] / 2,
                boxes_cxcywh2[:, 1] + boxes_cxcywh2[:, 3] / 2,
            ], dim=1).clamp(0.0, 1.0)

            # ===== 构建 token -> phrase 映射（用于 max 聚合）=====
            positive_maps = create_positive_map_from_span(
                self.caption_tokenizer,
                token_span=self.token_spans
            ).to(image.device)  # [num_phrases, L_text]

            # 获取文本部分的 logits (这里不需要切割)
            probs2 = (positive_maps @ logits2.T).T  # [nq, num_phrases]
            # print(positive_maps)
            # ===== 视觉 token -> 计算相似度并映射回短语（高效版）=====
            if visual_token_phrase_ids is not None and len(visual_token_phrase_ids) > 0:
                num_phrases = len(self.token_spans)
                num_visual = len(visual_token_phrase_ids)

                visual_norm = F.normalize(visual_tokens, p=2, dim=-1)  # [num_visual, D]

                # 构建稀疏映射矩阵: [num_phrases, num_visual]
                row_indices = []
                col_indices = []
                for vidx, pid in enumerate(visual_token_phrase_ids):
                    if isinstance(pid, int) and 0 <= pid < num_phrases:
                        row_indices.append(pid)
                        col_indices.append(vidx)

                if len(row_indices) == 0:
                    visual_probs_per_phrase = torch.zeros_like(probs2)
                else:
                    indices = torch.tensor([row_indices, col_indices], dtype=torch.long, device=image.device)
                    values = torch.ones(len(row_indices), dtype=torch.float, device=image.device)
                    phrase_to_visual_matrix = torch.sparse_coo_tensor(
                        indices,
                        values,
                        size=(num_phrases, num_visual)
                    ).coalesce()

                    # 计算所有查询与所有视觉 token 的相似度: [nq, num_visual]
                    sim_q_v = torch.mm(logits2, visual_norm.T)  # [nq, num_visual]

                    # 转置后做稀疏矩阵乘法: [num_phrases, num_visual] × [num_visual, nq] → [num_phrases, nq]
                    # 注意：torch.sparse.mm(A, B) 要求 A 是稀疏，B 是稠密
                    aggregated_sum = torch.sparse.mm(phrase_to_visual_matrix, sim_q_v.T)  # [num_phrases, nq]

                    # 计算每个短语对应的视觉 token 数量（用于平均）
                    counts = torch.sparse.sum(phrase_to_visual_matrix, dim=1).to_dense().clamp(min=1)  # [num_phrases]
                    visual_probs_per_phrase = (aggregated_sum / counts.unsqueeze(1)).T  # [nq, num_phrases]
            else:
                visual_probs_per_phrase = torch.zeros_like(probs2)

            # ===== 融合文本和视觉（可选）=====
            # 方案1: 取 max（保守，保留最强信号）
            fused_probs = torch.max(probs2, visual_probs_per_phrase)

            # ===== 后处理 =====
            max_probs2, _ = fused_probs.max(1)
            filt_mask2 = max_probs2 > self.test_threshold
            fused_probs = fused_probs[filt_mask2]
            boxes2 = boxes2[filt_mask2]

            # 添加背景类
            fused_probs = torch.cat((fused_probs, torch.zeros(fused_probs.size(0), 1).to(fused_probs.device)), dim=1)
            max_probs2, labels2 = fused_probs.max(1)
            fused_probs = F.softmax(torch.log(fused_probs + 1e-8), dim=1)  # avoid log(0)
            # max_probs2, labels2 = fused_probs.max(1)

            return boxes2, labels2, max_probs2, fused_probs

        

    def load_state_dict(self, state_dict, strict: bool = True):
        self.model.load_state_dict(state_dict, strict=strict)
        ##### Note that after the model is loaded, we initialize a text_dict
        self.cal_text_dict()




@META_ARCH_REGISTRY.register()
class GDINO_IOU_VISTOKEN_OFF(nn.Module):
    @configurable
    def __init__(
        self,
        *,
        type: str = "",
        device: str = "",
        classes: tuple = "",
        test_threshold: float = 0.25,
        logger
    ):
        super().__init__()
        self.type = type
        model_config_path = load_gdino_backbone_config(self.type)
        args = SLConfig.fromfile(model_config_path)
        args.device = device
        self.test_threshold = test_threshold
        self.target_device = device
        self.model = build_model(args)
        self.classes = classes
        captions, cat2tokenspan = build_captions_and_token_span(self.classes, True)
        tokenspanlist = [cat2tokenspan[cat] for cat in self.classes]
        # assert([captions[i[0][0]:i[0][1]]  for i in tokenspanlist]==self.classes)
        self.caption = captions
        self.caption = self.caption.lower().strip()
        if not self.caption.endswith("."):
            self.caption = self.caption + "."
        self.token_spans = tokenspanlist
        logger.info("GDINO Model Type: {}".format(type))
        logger.info("Input text prompt:{}".format(self.caption))
        #  # Add a fixed projection head: visual feat (C_v) -> text space (d_model)
        # visual_dim = self.model.backbone[0].num_channels[0]  # e.g., 256 for SwinT
        # text_dim = self.model.d_model  # e.g., 256
        # self.visual_to_text_proj = nn.Linear(visual_dim, text_dim, bias=False)
        visual_dim = gdino_visual_dim(self.type)
        text_dim = 256  # usually 256
        self.visual_to_text_proj = nn.Linear(visual_dim, text_dim, bias=False)
        if visual_dim == text_dim:
            self.visual_to_text_proj.weight.data.copy_(torch.eye(text_dim))
        else:
            nn.init.normal_(self.visual_to_text_proj.weight, std=0.02)
        self.visual_to_text_proj.requires_grad_(False)
        # Optional: initialize with identity if dims match, or random
        if visual_dim == text_dim:
            self.visual_to_text_proj.weight.data.copy_(torch.eye(text_dim))
        else:
            nn.init.normal_(self.visual_to_text_proj.weight, std=0.02)
        self.visual_to_text_proj.requires_grad_(False)  # freeze
        # Freeze the entire Grounding DINO model
        for param in self.model.parameters():
            param.requires_grad_(False)
        # 在 __init__ 中初始化（假设你有一个 caption 或 phrase 的唯一标识）
        self.visual_memory = {}  # key: phrase_str, value: {"feat": tensor, "count": int}

        # 或者如果你只处理一个固定文本（如单 caption 测试）：
        self.ema_visual_feat = None
        self.ema_momentum = 0.9  # 可调
        self.model.eval()  # ensure no dropout/bn updates
        
    @classmethod
    def from_config(cls, cfg):
        return {
            "type": cfg.PRETRINEDMODEL.TYPE,
            "device": cfg.DEVICE,
            "classes":MetadataCatalog.get(cfg.DATASETS.TEST[0]).thing_classes,
            "test_threshold":cfg.PRETRINEDMODEL.TEST_THRESHOLD,
            "logger":setup_logger(cfg.OUTPUT_DIR, name = __name__, distributed_rank = comm.get_rank())
        }

    @property
    def device(self):
        return self.target_device
    
    def forward(self, batched_inputs: List[Dict[str, torch.Tensor]]):
        # print(batched_inputs)
        images = [x["image"].to(self.device) for x in batched_inputs]
        bs = len(images)
        assert bs == 1
        with torch.no_grad():
            boxes, labels, scores, probs = self.get_grounding_output(images[0])
            assert boxes.size(0)==labels.size(0)==scores.size(0)==probs.size(0)
        # print(boxes,labels,scores,probs)
        # print(boxes)
        pred_dict = {
            "boxes": boxes,
            "size": [batched_inputs[0]['height'], batched_inputs[0]['width']],  # H,W
        }
        boxes = self.resize_boxes(pred_dict)
        assert len(boxes) == len(labels), "boxes and labels must have same length"
        assert len(scores) == len(labels), "scores and labels must have same length"
        size = (batched_inputs[0]['height'], batched_inputs[0]['width'])
        output = Instances(size)
        bo = Boxes(boxes)
        bo.clip(size)
        output.pred_boxes = bo
        output.scores = scores
        output.pred_classes = labels
        output.set('probs',probs)
        outputs = {"instances": output}
        return [outputs]
    def resize_boxes(self, tgt):
        H, W = tgt["size"]
        boxes = tgt["boxes"]  # xyxy normalized
        if boxes.numel() == 0:
            return boxes
        scale = torch.tensor([W, H, W, H], device=boxes.device)
        return boxes * scale
    # def resize_boxes(self,tgt):
    #     H, W = tgt["size"]
    #     boxes = tgt["boxes"]
    #     new_boxes = []
    #     # draw boxes and masks
    #     for box in boxes:
    #         # from 0..1 to 0..W, 0..H
    #         box = box * torch.Tensor([W, H, W, H]).to(box.device)
    #         # from xywh to xyxy
    #         box[:2] -= box[2:] / 2
    #         box[2:] += box[:2]
    #         new_boxes.append(box)
    #     if len(new_boxes)!=0:
    #         new_boxes = torch.stack(new_boxes)
    #         return new_boxes
    #     else:
    #         return boxes
    # def extract_roi_visual_feature(self, image_tensor, boxes, backbone_features, output_size=7):
    #     """
    #     Extract RoI visual features from backbone feature maps.
    #     boxes: normalized xyxy, shape [N, 4]
    #     backbone_features: list of NestedTensor from encoder
    #     """
    #     device = image_tensor.device
    #     H, W = image_tensor.shape[-2:]
    #     # denormalize boxes to absolute coordinates
    #     boxes_abs = boxes.clone()
    #     boxes_abs[:, [0, 2]] *= W
    #     boxes_abs[:, [1, 3]] *= H
    #     # print("boxes:",boxes_abs)
    #     # create box list with batch index
    #     box_batch = []
    #     for i, box in enumerate(boxes_abs):
    #         if box[2] <= box[0] or box[3] <= box[1]:
    #             continue
    #         # box_batch.append(torch.cat([torch.full((1,), i, device=device), box.unsqueeze(0)], dim=1))
    #         box_batch.append(torch.cat([torch.full((1, 1), float(i), device=device), box.unsqueeze(0)], dim=1))
    #     if not box_batch:
    #         return None
    #     box_batch = torch.cat(box_batch, dim=0)  # [N, 5]

    #     # Use the highest resolution feature map (index 0)
    #     feat = backbone_features[0].tensors  # [1, C, H_f, W_f]
    #     scale_h = feat.shape[-2] / H
    #     scale_w = feat.shape[-1] / W
    #     boxes_feat = box_batch.clone()
    #     boxes_feat[:, 1] *= scale_w
    #     boxes_feat[:, 2] *= scale_h
    #     boxes_feat[:, 3] *= scale_w
    #     boxes_feat[:, 4] *= scale_h
    #     print(feat)
    #     roi_feats = roi_align(feat, boxes_feat, output_size=(output_size, output_size), aligned=True)
    #     print(roi_feats)
    #     roi_feats = roi_feats.mean(dim=[-1, -2])  # [N, C]
    #     return roi_feats  # [N, C]
    def extract_roi_visual_feature(self, image_tensor, boxes, backbone_features, output_size=7):
        """
        Extract RoI visual features from backbone feature maps.
        boxes: normalized xyxy, shape [N, 4]
        backbone_features: list of NestedTensor from encoder
        """
        device = image_tensor.device
        H, W = image_tensor.shape[-2:]
        
        # Denormalize boxes to absolute coordinates
        boxes_abs = boxes.clone()
        boxes_abs[:, [0, 2]] *= W
        boxes_abs[:, [1, 3]] *= H
        
        # Ensure boxes are valid
        valid_boxes = (boxes_abs[:, 2] > boxes_abs[:, 0]) & (boxes_abs[:, 3] > boxes_abs[:, 1])
        boxes_abs = boxes_abs[valid_boxes]

        if len(boxes_abs) == 0:
            return None  # 或者返回空张量 torch.zeros((0, feat.size(1), output_size, output_size), device=device)

        # Use the highest resolution feature map (index 0)
        feat = backbone_features[0].tensors  # [1, C, H_f, W_f]
        
        # Calculate spatial scale based on the ratio between original image and feature map size
        spatial_scale_w = feat.shape[-1] / W
        spatial_scale_h = feat.shape[-2] / H
        spatial_scale = min(spatial_scale_w, spatial_scale_h)  # 使用最小的比例以避免越界

        # Create box list with batch index
        box_batch = []
        for i, box in enumerate(boxes_abs):
            box_batch.append(torch.cat([torch.full((1, 1), float(0), device=device), box.unsqueeze(0)], dim=1))
        if not box_batch:
            return None
        box_batch = torch.cat(box_batch, dim=0)  # [N, 5]

        # Perform ROIAlign
        roi_feats = roi_align(
            input=feat,
            boxes=box_batch,
            output_size=(output_size, output_size),
            spatial_scale=spatial_scale,
            aligned=True
        )
        
        # 如果需要固定大小的特征向量，可以在此处添加池化操作
        # roi_feats = roi_feats.mean(dim=[-1, -2])  # [N, C]
        
        return roi_feats  # 返回 [N, C, output_size, output_size]
    
    def cal_text_dict(self):
        captions = [self.caption]
        # encoder texts
        tokenized = self.model.tokenizer(captions, padding="longest", return_tensors="pt").to(self.device)
        (text_self_attention_masks, position_ids, cate_to_token_mask_list,) = generate_masks_with_special_tokens_and_transfer_map(tokenized, self.model.specical_tokens, self.model.tokenizer)

        if text_self_attention_masks.shape[1] > self.model.max_text_len:
            text_self_attention_masks = text_self_attention_masks[:, : self.model.max_text_len, : self.model.max_text_len]
            position_ids = position_ids[:, : self.model.max_text_len]
            tokenized["input_ids"] = tokenized["input_ids"][:, : self.model.max_text_len]
            tokenized["attention_mask"] = tokenized["attention_mask"][:, : self.model.max_text_len]
            tokenized["token_type_ids"] = tokenized["token_type_ids"][:, : self.model.max_text_len]

        # extract text embeddings
        if self.model.sub_sentence_present:
            tokenized_for_encoder = {k: v for k, v in tokenized.items() if k != "attention_mask"}
            tokenized_for_encoder["attention_mask"] = text_self_attention_masks
            tokenized_for_encoder["position_ids"] = position_ids
        else:
            # import ipdb; ipdb.set_trace()
            tokenized_for_encoder = tokenized

        bert_output = self.model.bert(**tokenized_for_encoder)  # bs, 195, 768

        encoded_text = self.model.feat_map(bert_output["last_hidden_state"])  # bs, 195, d_model
        text_token_mask = tokenized.attention_mask.bool()  # bs, 195
        # text_token_mask: True for nomask, False for mask
        # text_self_attention_masks: True for nomask, False for mask

        if encoded_text.shape[1] > self.model.max_text_len:
            encoded_text = encoded_text[:, : self.model.max_text_len, :]
            text_token_mask = text_token_mask[:, : self.model.max_text_len]
            position_ids = position_ids[:, : self.model.max_text_len]
            text_self_attention_masks = text_self_attention_masks[
                :, : self.model.max_text_len, : self.model.max_text_len
            ]

        self.text_dict = {
            "encoded_text": encoded_text,  # bs, 195, d_model
            "text_token_mask": text_token_mask,  # bs, 195
            "position_ids": position_ids,  # bs, 195
            "text_self_attention_masks": text_self_attention_masks,  # bs, 195,195
        }
        self.caption_tokenizer = self.model.tokenizer(self.caption)
        
    def _get_phrase_embeddings(self) -> torch.Tensor:
        """
        Extract phrase-level embeddings from self.text_dict and self.token_spans.
        Returns:
            phrase_embeds: [N_phrase, d_model]
        """
        encoded_text = self.text_dict["encoded_text"]  # [bs, L, d_model]
        assert encoded_text.shape[0] == 1, "Batch size must be 1 for phrase extraction"
        token_embeddings = encoded_text[0]  # [L, d_model]

        phrase_embeds = []
        for span in self.token_spans:
            phrase_embeds.append(_embedding_from_token_span(token_embeddings, span))

        return torch.stack(phrase_embeds, dim=0)  # [N_phrase, d_model]
    # def get_grounding_output(self, image):
    #     with torch.no_grad():
    #         samples = image[None]
    #         if isinstance(samples, (list, torch.Tensor)):
    #             samples = nested_tensor_from_tensor_list(samples)

    #         # ===== First Forward Pass (原始文本) =====
    #         temp_text_dict = self.text_dict.copy()
    #         self.model.set_image_tensor(samples)

    #         # Extract multi-scale features
    #         srcs, masks = [], []
    #         for l, feat in enumerate(self.model.features):
    #             src, mask = feat.decompose()
    #             srcs.append(self.model.input_proj[l](src))
    #             masks.append(mask)
    #         if self.model.num_feature_levels > len(srcs):
    #             _len_srcs = len(srcs)
    #             for l in range(_len_srcs, self.model.num_feature_levels):
    #                 if l == _len_srcs:
    #                     src = self.model.input_proj[l](self.model.features[-1].tensors)
    #                 else:
    #                     src = self.model.input_proj[l](srcs[-1])
    #                 m = samples.mask
    #                 mask = F.interpolate(m[None].float(), size=src.shape[-2:]).to(torch.bool)[0]
    #                 pos_l = self.model.backbone[1](NestedTensor(src, mask)).to(src.dtype)
    #                 srcs.append(src)
    #                 masks.append(mask)
    #                 self.model.poss.append(pos_l)

    #         input_query_bbox = input_query_label = attn_mask = dn_meta = None
    #         hs, reference, hs_enc, ref_enc, init_box_proposal = self.model.transformer(
    #             srcs, masks, input_query_bbox, self.model.poss, input_query_label, attn_mask, temp_text_dict
    #         )

    #         # Get first-pass outputs
    #         layer_ref_sig = reference[-2]
    #         layer_bbox_embed = self.model.bbox_embed[-1]
    #         layer_hs = hs[-1]
    #         layer_delta_unsig = layer_bbox_embed(layer_hs)
    #         layer_outputs_unsig = layer_delta_unsig + inverse_sigmoid(layer_ref_sig)
    #         outputs_coord = layer_outputs_unsig.sigmoid()

    #         layer_cls_embed = self.model.class_embed[-1]
    #         outputs_class = layer_cls_embed(layer_hs, temp_text_dict)

    #         logits = outputs_class.sigmoid()[0]  # (nq, 256)
    #         boxes_cxcywh = outputs_coord[0]      # (nq, 4)
    #         boxes = torch.stack([
    #             boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2,
    #             boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2,
    #             boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] / 2,
    #             boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] / 2,
    #         ], dim=1).clamp(0.0, 1.0)

    #         # Get phrase-level scores
    #         positive_maps = create_positive_map_from_span(
    #             self.caption_tokenizer,
    #             token_span=self.token_spans
    #         ).to(image.device)
    #         logits_for_phrases = positive_maps @ logits.T  # [n_phrase, nq]
    #         max_probs, _ = logits_for_phrases.max(dim=0)   # [nq]
    #         topk_idx = torch.topk(max_probs, k=min(5, len(max_probs)), largest=True).indices
    #         top_boxes = boxes[topk_idx]
    #         top_scores = max_probs[topk_idx]

    #         # ===== 构建增强后的文本字典（添加视觉 token）=====
    #         refined_text_dict = self.text_dict.copy()
    #         orig_encoded_text = self.text_dict["encoded_text"]  # [1, L, d]
    #         original_text_length = orig_encoded_text.shape[1]
    #         assert orig_encoded_text.shape[0] == 1

    #         # Step 1: L2 normalize original text embeddings
    #         orig_encoded_text_norm = F.normalize(orig_encoded_text, p=2, dim=-1)
    #         all_tokens = [orig_encoded_text_norm[0]]  # [L, d]

    #         # Step 2: 准备视觉 token 列表
    #         visual_tokens = None

    #         if top_scores.max() > 0.1 and len(top_boxes) > 0:
    #             phrase_assignments = logits_for_phrases.argmax(dim=0)  # [nq]
    #             valid_top_idx = topk_idx
    #             valid_phrase_ids = phrase_assignments[valid_top_idx]
    #             valid_boxes = top_boxes
    #             valid_scores = top_scores

    #             # Group by phrase
    #             phrase_to_boxes = {}
    #             phrase_to_scores = {}
    #             for i, pid in enumerate(valid_phrase_ids):
    #                 pid = pid.item()
    #                 if pid not in phrase_to_boxes:
    #                     phrase_to_boxes[pid] = []
    #                     phrase_to_scores[pid] = []
    #                 phrase_to_boxes[pid].append(valid_boxes[i])
    #                 phrase_to_scores[pid].append(valid_scores[i])

    #             # For each phrase with detections
    #             visual_token_list = []
    #             for pid in phrase_to_boxes:
    #                 boxes_list = torch.stack(phrase_to_boxes[pid])  # [N, 4]
    #                 scores_list = torch.stack(phrase_to_scores[pid])  # [N]

    #                 # NMS
    #                 from torchvision.ops import nms
    #                 keep = nms(boxes_list, scores_list, iou_threshold=0.6)
    #                 boxes_list = boxes_list[keep]
    #                 scores_list = scores_list[keep]

    #                 # Extract RoI features
    #                 roi_feats = self.extract_roi_visual_feature(
    #                     image, boxes_list, self.model.features, output_size=7
    #                 )
    #                 if roi_feats is None or roi_feats.shape[0] == 0:
    #                     continue

    #                 # Average spatial dimensions
    #                 visual_feat = roi_feats.mean(dim=[-1, -2])  # [N, C]

    #                 # Project to text space
    #                 z = self.visual_to_text_proj(visual_feat)  # [N, d_model]
    #                 z = F.normalize(z, p=2, dim=-1)  # L2 normalize

    #                 visual_token_list.append(z)

    #             # 拼接所有视觉 tokens
    #             all_tokens = [orig_encoded_text_norm[0]]
    #             if visual_tokens is not None:
    #                 all_tokens.append(visual_tokens)

    #             final_embeddings = torch.cat(all_tokens, dim=0)

    #             # ===== 正确获取 num_visual_tokens =====
    #             num_visual_tokens = visual_tokens.shape[0] if visual_tokens is not None else 0

    #         # Final encoded text
    #         final_embeddings = torch.cat(all_tokens, dim=0)  # [L + N_vis, d]

    #         # Update encoded_text
    #         refined_text_dict["encoded_text"] = final_embeddings.unsqueeze(0)  # [1, L_new, d]

    #         # ===== 正确拼接 text_token_mask =====
    #         original_mask = refined_text_dict["text_token_mask"].squeeze(0)  # [L]
    #         num_visual_tokens = visual_tokens.shape[0] if visual_tokens else 0
    #         if num_visual_tokens > 0:
    #             visual_mask = torch.ones(num_visual_tokens, dtype=torch.bool, device=image.device)
    #             new_mask = torch.cat([original_mask, visual_mask], dim=0)  # [L + N_vis]
    #         else:
    #             new_mask = original_mask
    #         refined_text_dict["text_token_mask"] = new_mask.unsqueeze(0)  # [1, L_new]

    #         # ===== Second Forward Pass (with visual tokens) =====
    #         hs2, reference2, _, _, _ = self.model.transformer(
    #             srcs, masks, input_query_bbox, self.model.poss, input_query_label, attn_mask, refined_text_dict
    #         )

    #         layer_hs2 = hs2[-1]
    #         layer_delta_unsig2 = layer_bbox_embed(layer_hs2)
    #         layer_ref_sig2 = reference2[-2]
    #         layer_outputs_unsig2 = layer_delta_unsig2 + inverse_sigmoid(layer_ref_sig2)
    #         outputs_coord2 = layer_outputs_unsig2.sigmoid()
    #         outputs_class2 = layer_cls_embed(layer_hs2, refined_text_dict)

    #         logits2 = outputs_class2.sigmoid()[0]  # [nq, L_new]
    #         boxes_cxcywh = outputs_coord2[0]
    #         boxes2 = torch.stack([
    #             boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2,
    #             boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2,
    #             boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] / 2,
    #             boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] / 2,
    #         ], dim=1).clamp(0.0, 1.0)

    #         # Post-process using original token_spans (visual tokens not assigned to any phrase)
    #         positive_maps = create_positive_map_from_span(
    #             self.caption_tokenizer,
    #             token_span=self.token_spans  # unchanged!
    #         ).to(image.device)  # shape: [n_phrase, L], but will be broadcast to [n_phrase, L_new] with zeros on visual part

    #         logits_for_phrases2 = positive_maps @ logits2.T  # [n_phrase, nq]
    #         probs2 = logits_for_phrases2.T  # [nq, n_phrase]

    #         max_probs2, _ = probs2.max(1)
    #         filt_mask2 = max_probs2 > self.test_threshold
    #         probs2 = probs2[filt_mask2]
    #         probs2 = torch.cat((probs2, torch.zeros(probs2.size(0), 1, device=probs2.device)), dim=1)
    #         # max_probs2, labels2 = probs2.max(1)
    #         probs2 = F.softmax(torch.log(probs2 + 1e-8), dim=1)
    #         max_probs2, labels2 = probs2.max(1)
    #         boxes2 = boxes2[filt_mask2]

    #     return boxes2, labels2, max_probs2, probs2
    def get_grounding_output(self, image):
        with torch.no_grad():
            samples = image[None]
            if isinstance(samples, (list, torch.Tensor)):
                samples = nested_tensor_from_tensor_list(samples)

            # ===== First Forward Pass (原始文本) =====
            temp_text_dict = self.text_dict.copy()
            self.model.set_image_tensor(samples)

            # Extract multi-scale features
            srcs, masks = [], []
            for l, feat in enumerate(self.model.features):
                src, mask = feat.decompose()
                srcs.append(self.model.input_proj[l](src))
                masks.append(mask)
            if self.model.num_feature_levels > len(srcs):
                _len_srcs = len(srcs)
                for l in range(_len_srcs, self.model.num_feature_levels):
                    if l == _len_srcs:
                        src = self.model.input_proj[l](self.model.features[-1].tensors)
                    else:
                        src = self.model.input_proj[l](srcs[-1])
                    m = samples.mask
                    mask = F.interpolate(m[None].float(), size=src.shape[-2:]).to(torch.bool)[0]
                    pos_l = self.model.backbone[1](NestedTensor(src, mask)).to(src.dtype)
                    srcs.append(src)
                    masks.append(mask)
                    self.model.poss.append(pos_l)

            input_query_bbox = input_query_label = attn_mask = dn_meta = None
            hs, reference, hs_enc, ref_enc, init_box_proposal = self.model.transformer(
                srcs, masks, input_query_bbox, self.model.poss, input_query_label, attn_mask, temp_text_dict
            )

            # Get first-pass outputs
            layer_ref_sig = reference[-2]
            layer_bbox_embed = self.model.bbox_embed[-1]
            layer_hs = hs[-1]
            layer_delta_unsig = layer_bbox_embed(layer_hs)
            layer_outputs_unsig = layer_delta_unsig + inverse_sigmoid(layer_ref_sig)
            outputs_coord = layer_outputs_unsig.sigmoid()

            layer_cls_embed = self.model.class_embed[-1]
            outputs_class = layer_cls_embed(layer_hs, temp_text_dict)

            logits = outputs_class.sigmoid()[0]  # (nq, L_text)
            boxes_cxcywh = outputs_coord[0]      # (nq, 4)
            boxes = torch.stack([
                boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2,
                boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2,
                boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] / 2,
                boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] / 2,
            ], dim=1).clamp(0.0, 1.0)

            # Get phrase-level scores (first pass)
            positive_maps_orig = create_positive_map_from_span(
                self.caption_tokenizer,
                token_span=self.token_spans
            ).to(image.device)  # [num_phrases, L_text]
            logits_for_phrases = positive_maps_orig @ logits.T  # [num_phrases, nq]
            max_probs, _ = logits_for_phrases.max(dim=0)       # [nq]
            topk_idx = torch.topk(max_probs, k=min(10, len(max_probs)), largest=True).indices
            top_boxes = boxes[topk_idx]
            top_scores = max_probs[topk_idx]

            # ===== 构建增强文本：添加视觉 token =====
            refined_text_dict = self.text_dict.copy()
            orig_encoded_text = self.text_dict["encoded_text"]  # [1, L_text, d]
            original_text_length = orig_encoded_text.shape[1]
            orig_encoded_text_norm = F.normalize(orig_encoded_text, p=2, dim=-1)
            all_tokens = [orig_encoded_text_norm[0]]  # [L_text, d]

            # 准备视觉 token 及其 phrase 映射
            visual_token_list = []
            visual_token_phrase_ids = []  # 每个视觉 token 对应的 phrase index

            if top_scores.numel() > 0 and top_scores.max() > 0.1:
                phrase_assignments = logits_for_phrases.argmax(dim=0)  # [nq]
                valid_top_idx = topk_idx
                valid_phrase_ids = phrase_assignments[valid_top_idx]
                valid_boxes = top_boxes
                valid_scores = top_scores

                # Group by phrase
                phrase_to_data = {}
                for i, pid in enumerate(valid_phrase_ids):
                    pid = pid.item()
                    if pid not in phrase_to_data:
                        phrase_to_data[pid] = {'boxes': [], 'scores': []}
                    phrase_to_data[pid]['boxes'].append(valid_boxes[i])
                    phrase_to_data[pid]['scores'].append(valid_scores[i])

                # Process each phrase
                for pid, data in phrase_to_data.items():
                    boxes_list = torch.stack(data['boxes'])      # [N, 4]
                    scores_list = torch.stack(data['scores'])    # [N]

                    # NMS
                    keep = nms(boxes_list, scores_list, iou_threshold=0.6)
                    boxes_list = boxes_list[keep]
                    scores_list = scores_list[keep]

                    # Extract RoI features
                    roi_feats = self.extract_roi_visual_feature(
                        image, boxes_list, self.model.features, output_size=7
                    )
                    if roi_feats is None or roi_feats.shape[0] == 0:
                        continue

                    visual_feat = roi_feats.mean(dim=[-1, -2])  # [N, C]
                    z = self.visual_to_text_proj(visual_feat)   # [N, d_model]
                    z = F.normalize(z, p=2, dim=-1)

                    visual_token_list.append(z)
                    visual_token_phrase_ids.extend([pid] * z.shape[0])

            # 拼接视觉 token
            visual_tokens = torch.cat(visual_token_list, dim=0) if visual_token_list else None
            num_visual = visual_tokens.shape[0] if visual_tokens is not None else 0
            L_text = original_text_length
            L_total = L_text + num_visual

            if visual_tokens is not None:
                all_tokens.append(visual_tokens)
            final_embeddings = torch.cat(all_tokens, dim=0)  # [L_total, d]
            # refined_text_dict["encoded_text"] = final_embeddings.unsqueeze(0)

            # 更新 text_token_mask
            original_mask = refined_text_dict["text_token_mask"].squeeze(0)  # [L_text]
            if num_visual > 0:
                visual_mask = torch.ones(num_visual, dtype=torch.bool, device=image.device)
                new_mask = torch.cat([original_mask, visual_mask], dim=0)
            else:
                new_mask = original_mask
            # refined_text_dict["text_token_mask"] = new_mask.unsqueeze(0)
            # ===== 构建增强文本：添加视觉 token =====
            refined_text_dict = {}

            # 1. encoded_text: 拼接原始 + 视觉 tokens
            orig_encoded_text = self.text_dict["encoded_text"]  # [1, L_text, d]
            orig_encoded_text_norm = F.normalize(orig_encoded_text, p=2, dim=-1)
            L_text = orig_encoded_text.shape[1]

            if visual_tokens is not None:
                final_embeddings = torch.cat([orig_encoded_text_norm[0], visual_tokens], dim=0)  # [L_total, d]
            else:
                final_embeddings = orig_encoded_text_norm[0]
            refined_text_dict["encoded_text"] = final_embeddings.unsqueeze(0)  # [1, L_total, d]

            # 2. text_token_mask: 原始 mask + 新增视觉 tokens（全部可见）
            original_mask = self.text_dict["text_token_mask"][0]  # [L_text]
            if visual_tokens is not None:
                visual_mask = torch.ones(visual_tokens.shape[0], dtype=torch.bool, device=image.device)
                new_mask = torch.cat([original_mask, visual_mask], dim=0)  # [L_total]
            else:
                new_mask = original_mask
            refined_text_dict["text_token_mask"] = new_mask.unsqueeze(0)  # [1, L_total]

            # 3. position_ids: 延续原始位置编号
            original_pos_ids = self.text_dict["position_ids"][0]  # [L_text]
            L_total = new_mask.shape[0]
            if visual_tokens is not None:
                visual_pos_ids = torch.arange(L_text, L_total, device=image.device)
                new_pos_ids = torch.cat([original_pos_ids, visual_pos_ids], dim=0)
            else:
                new_pos_ids = original_pos_ids
            refined_text_dict["position_ids"] = new_pos_ids.unsqueeze(0)  # [1, L_total]

            # 4. text_self_attention_masks: 
            #    - 原始部分保持不变
            #    - 视觉 tokens 可以 attend to 所有 tokens (包括彼此和文本)
            #    - 文本 tokens 通常不能 attend to visual tokens unless you want full interaction
            #    Here we allow full bidirectional attention between all tokens.
            L_total = refined_text_dict["encoded_text"].shape[1]
            full_attn_mask = torch.ones(L_total, L_total, dtype=torch.bool, device=image.device)

            # 如果你想更严格（比如文本不能看视觉），可以做掩码，但一般允许交互更好
            # For now, use full attention.
            refined_text_dict["text_self_attention_masks"] = full_attn_mask.unsqueeze(0)  # [1, L_total, L_total]
            # print(refined_text_dict["text_token_mask"])
            # ===== Second Forward Pass =====
            # input_query_bbox = input_query_label = attn_mask = dn_meta = None
            hs2, reference2, _, _, _ = self.model.transformer(
                srcs, masks, input_query_bbox, self.model.poss, input_query_label, attn_mask, refined_text_dict
            )

            layer_hs2 = hs2[-1]
            layer_delta_unsig2 = layer_bbox_embed(layer_hs2)
            layer_ref_sig2 = reference2[-2]
            layer_outputs_unsig2 = layer_delta_unsig2 + inverse_sigmoid(layer_ref_sig2)
            outputs_coord2 = layer_outputs_unsig2.sigmoid()
            outputs_class2 = layer_cls_embed(layer_hs2, refined_text_dict)

            logits2 = outputs_class2.sigmoid()[0]  # [nq, L_total]
            boxes_cxcywh2 = outputs_coord2[0]
            boxes2 = torch.stack([
                boxes_cxcywh2[:, 0] - boxes_cxcywh2[:, 2] / 2,
                boxes_cxcywh2[:, 1] - boxes_cxcywh2[:, 3] / 2,
                boxes_cxcywh2[:, 0] + boxes_cxcywh2[:, 2] / 2,
                boxes_cxcywh2[:, 1] + boxes_cxcywh2[:, 3] / 2,
            ], dim=1).clamp(0.0, 1.0)

            # ===== 构建 token -> phrase 映射（用于 max 聚合）=====
            positive_maps = create_positive_map_from_span(
                self.caption_tokenizer,
                token_span=self.token_spans
            ).to(image.device)  # [num_phrases, L_text]

            # 获取文本部分的 logits (这里不需要切割)
            probs2 = (positive_maps @ logits2.T).T  # [nq, num_phrases]
            # print(positive_maps)
            # ===== 视觉 token -> 计算相似度并映射回短语（高效版）=====
            if visual_token_phrase_ids is not None and len(visual_token_phrase_ids) > 0:
                num_phrases = len(self.token_spans)
                num_visual = len(visual_token_phrase_ids)

                visual_norm = F.normalize(visual_tokens, p=2, dim=-1)  # [num_visual, D]

                # 构建稀疏映射矩阵: [num_phrases, num_visual]
                row_indices = []
                col_indices = []
                for vidx, pid in enumerate(visual_token_phrase_ids):
                    if isinstance(pid, int) and 0 <= pid < num_phrases:
                        row_indices.append(pid)
                        col_indices.append(vidx)

                if len(row_indices) == 0:
                    visual_probs_per_phrase = torch.zeros_like(probs2)
                else:
                    indices = torch.tensor([row_indices, col_indices], dtype=torch.long, device=image.device)
                    values = torch.ones(len(row_indices), dtype=torch.float, device=image.device)
                    phrase_to_visual_matrix = torch.sparse_coo_tensor(
                        indices,
                        values,
                        size=(num_phrases, num_visual)
                    ).coalesce()

                    # 计算所有查询与所有视觉 token 的相似度: [nq, num_visual]
                    sim_q_v = torch.mm(logits2, visual_norm.T)  # [nq, num_visual]

                    # 转置后做稀疏矩阵乘法: [num_phrases, num_visual] × [num_visual, nq] → [num_phrases, nq]
                    # 注意：torch.sparse.mm(A, B) 要求 A 是稀疏，B 是稠密
                    aggregated_sum = torch.sparse.mm(phrase_to_visual_matrix, sim_q_v.T)  # [num_phrases, nq]

                    # 计算每个短语对应的视觉 token 数量（用于平均）
                    counts = torch.sparse.sum(phrase_to_visual_matrix, dim=1).to_dense().clamp(min=1)  # [num_phrases]
                    visual_probs_per_phrase = (aggregated_sum / counts.unsqueeze(1)).T  # [nq, num_phrases]
            else:
                visual_probs_per_phrase = torch.zeros_like(probs2)

            # ===== 融合文本和视觉（可选）=====
            # 方案1: 取 max（保守，保留最强信号）
            fused_probs = torch.max(probs2, visual_probs_per_phrase)
            # fused_probs = probs2 + visual_probs_per_phrase
            # print("probs:", probs2)
            # print("visual:",visual_probs_per_phrase)
            # # 方案2: 加权平均
            # alpha = 0.7  # 权重可以根据实际情况调整
            # fused_probs = alpha * probs2 + (1 - alpha) * visual_probs_per_phrase

            # ===== 后处理 =====
            max_probs2, _ = fused_probs.max(1)
            filt_mask2 = max_probs2 > self.test_threshold
            fused_probs = fused_probs[filt_mask2]
            boxes2 = boxes2[filt_mask2]

            # 添加背景类
            fused_probs = torch.cat((fused_probs, torch.zeros(fused_probs.size(0), 1).to(fused_probs.device)), dim=1)
            # max_probs2, labels2 = fused_probs.max(1)
            fused_probs = F.softmax(torch.log(fused_probs + 1e-8), dim=1)  # avoid log(0)
            max_probs2, labels2 = fused_probs.max(1)

            return boxes2, labels2, max_probs2, fused_probs

            # # ===== 构建 token -> phrase 映射（用于 max 聚合）=====
            # positive_maps = create_positive_map_from_span(
            #     self.caption_tokenizer,
            #     token_span=self.token_spans
            # ).to(image.device)
            # logits_for_phrases2 = positive_maps @ logits2.T
            # probs2 = logits_for_phrases2.T
            # #======
            # visual_norm = F.normalize(visual_tokens, p=2, dim=-1)  # [900, D]

            # # Step 3: 计算视觉-文本相似度 → visual-aware phrase logits
            # visual_phrase_logits = visual_norm @ logits2.T  # [900, num_phrases]

            # # Step 4: 与你已有的文本 probs2 对齐（加背景类、softmax）
            # visual_probs = visual_phrase_logits.clone().T


            # # print("probs2: ",probs2)
            # # print("boxes2: ",boxes2)
            # max_probs2, _ = probs2.max(1)
            # filt_mask2 = max_probs2 > self.test_threshold
            # probs2 = probs2[filt_mask2]
            # probs2 = torch.cat((probs2, torch.zeros(probs2.size(0), 1).to(probs2.device)), dim=1)
            # max_probs2, labels2 = probs2.max(1)
            # probs2 = F.softmax(torch.log(probs2), dim=1)
            # # max_probs2, labels2 = probs2.max(1)
            # boxes2 = boxes2[filt_mask2]
            # return boxes2, labels2, max_probs2, probs2
        

    def load_state_dict(self, state_dict, strict: bool = True):
        self.model.load_state_dict(state_dict, strict=strict)
        ##### Note that after the model is loaded, we initialize a text_dict
        self.cal_text_dict()




    
@META_ARCH_REGISTRY.register()
class GDINO_IOU_VISTOKEN_TEST(nn.Module):
    @configurable
    def __init__(
        self,
        *,
        type: str = "",
        device: str = "",
        classes: tuple = "",
        test_threshold: float = 0.25,
        logger
    ):
        super().__init__()
        self.type = type
        model_config_path = load_gdino_backbone_config(self.type)
        args = SLConfig.fromfile(model_config_path)
        args.device = device
        self.test_threshold = test_threshold
        self.target_device = device
        self.model = build_model(args)
        self.classes = classes
        captions, cat2tokenspan = build_captions_and_token_span(self.classes, True)
        tokenspanlist = [cat2tokenspan[cat] for cat in self.classes]
        # assert([captions[i[0][0]:i[0][1]]  for i in tokenspanlist]==self.classes)
        self.caption = captions
        self.caption = self.caption.lower().strip()
        if not self.caption.endswith("."):
            self.caption = self.caption + "."
        self.token_spans = tokenspanlist
        logger.info("GDINO Model Type: {}".format(type))
        logger.info("Input text prompt:{}".format(self.caption))
        #  # Add a fixed projection head: visual feat (C_v) -> text space (d_model)
        # visual_dim = self.model.backbone[0].num_channels[0]  # e.g., 256 for SwinT
        # text_dim = self.model.d_model  # e.g., 256
        # self.visual_to_text_proj = nn.Linear(visual_dim, text_dim, bias=False)
        visual_dim = gdino_visual_dim(self.type)
        text_dim = 256  # usually 256
        self.visual_to_text_proj = nn.Linear(visual_dim, text_dim, bias=False)
        if visual_dim == text_dim:
            self.visual_to_text_proj.weight.data.copy_(torch.eye(text_dim))
        else:
            nn.init.normal_(self.visual_to_text_proj.weight, std=0.02)
        self.visual_to_text_proj.requires_grad_(False)
        # Optional: initialize with identity if dims match, or random
        if visual_dim == text_dim:
            self.visual_to_text_proj.weight.data.copy_(torch.eye(text_dim))
        else:
            nn.init.normal_(self.visual_to_text_proj.weight, std=0.02)
        self.visual_to_text_proj.requires_grad_(False)  # freeze
        # Freeze the entire Grounding DINO model
        for param in self.model.parameters():
            param.requires_grad_(False)
        # 在 __init__ 中初始化（假设你有一个 caption 或 phrase 的唯一标识）
        self.visual_memory = {}  # key: phrase_str, value: {"feat": tensor, "count": int}

        # 或者如果你只处理一个固定文本（如单 caption 测试）：
        self.ema_visual_feat = None
        self.ema_momentum = 0.9  # 可调
        self.model.eval()  # ensure no dropout/bn updates
        
    @classmethod
    def from_config(cls, cfg):
        return {
            "type": cfg.PRETRINEDMODEL.TYPE,
            "device": cfg.DEVICE,
            "classes":MetadataCatalog.get(cfg.DATASETS.TEST[0]).thing_classes,
            "test_threshold":cfg.PRETRINEDMODEL.TEST_THRESHOLD,
            "logger":setup_logger(cfg.OUTPUT_DIR, name = __name__, distributed_rank = comm.get_rank())
        }

    @property
    def device(self):
        return self.target_device
    
    def forward(self, batched_inputs: List[Dict[str, torch.Tensor]]):
        images = [x["image"].to(self.device) for x in batched_inputs]
        bs = len(images)
        assert bs == 1
        with torch.no_grad():
            boxes, labels, scores, probs = self.get_grounding_output(images[0])
            assert boxes.size(0)==labels.size(0)==scores.size(0)==probs.size(0)
        # print(boxes,labels,scores,probs)
        # print(boxes)
        pred_dict = {
            "boxes": boxes,
            "size": [batched_inputs[0]['height'], batched_inputs[0]['width']],  # H,W
        }
        boxes = self.resize_boxes(pred_dict)
        assert len(boxes) == len(labels), "boxes and labels must have same length"
        assert len(scores) == len(labels), "scores and labels must have same length"
        size = (batched_inputs[0]['height'], batched_inputs[0]['width'])
        output = Instances(size)
        bo = Boxes(boxes)
        bo.clip(size)
        output.pred_boxes = bo
        output.scores = scores
        output.pred_classes = labels
        output.set('probs',probs)
        outputs = {"instances": output}
        return [outputs]
    def resize_boxes(self, tgt):
        H, W = tgt["size"]
        boxes = tgt["boxes"]  # xyxy normalized
        if boxes.numel() == 0:
            return boxes
        scale = torch.tensor([W, H, W, H], device=boxes.device)
        return boxes * scale

    def extract_roi_visual_feature(self, image_tensor, boxes, backbone_features, output_size=7):
        """
        Extract RoI visual features from backbone feature maps.
        boxes: normalized xyxy, shape [N, 4]
        backbone_features: list of NestedTensor from encoder
        """
        device = image_tensor.device
        H, W = image_tensor.shape[-2:]
        
        # Denormalize boxes to absolute coordinates
        boxes_abs = boxes.clone()
        boxes_abs[:, [0, 2]] *= W
        boxes_abs[:, [1, 3]] *= H
        
        # Ensure boxes are valid
        valid_boxes = (boxes_abs[:, 2] > boxes_abs[:, 0]) & (boxes_abs[:, 3] > boxes_abs[:, 1])
        boxes_abs = boxes_abs[valid_boxes]

        if len(boxes_abs) == 0:
            return None  # 或者返回空张量 torch.zeros((0, feat.size(1), output_size, output_size), device=device)

        # Use the highest resolution feature map (index 0)
        feat = backbone_features[0].tensors  # [1, C, H_f, W_f]
        
        # Calculate spatial scale based on the ratio between original image and feature map size
        spatial_scale_w = feat.shape[-1] / W
        spatial_scale_h = feat.shape[-2] / H
        spatial_scale = min(spatial_scale_w, spatial_scale_h)  # 使用最小的比例以避免越界

        # Create box list with batch index
        box_batch = []
        for i, box in enumerate(boxes_abs):
            box_batch.append(torch.cat([torch.full((1, 1), float(0), device=device), box.unsqueeze(0)], dim=1))
        if not box_batch:
            return None
        box_batch = torch.cat(box_batch, dim=0)  # [N, 5]

        # Perform ROIAlign
        roi_feats = roi_align(
            input=feat,
            boxes=box_batch,
            output_size=(output_size, output_size),
            spatial_scale=spatial_scale,
            aligned=True
        )
        
        # 如果需要固定大小的特征向量，可以在此处添加池化操作
        # roi_feats = roi_feats.mean(dim=[-1, -2])  # [N, C]
        
        return roi_feats  # 返回 [N, C, output_size, output_size]
    
    def cal_text_dict(self):
        captions = [self.caption]
        # encoder texts
        tokenized = self.model.tokenizer(captions, padding="longest", return_tensors="pt").to(self.device)
        (text_self_attention_masks, position_ids, cate_to_token_mask_list,) = generate_masks_with_special_tokens_and_transfer_map(tokenized, self.model.specical_tokens, self.model.tokenizer)

        if text_self_attention_masks.shape[1] > self.model.max_text_len:
            text_self_attention_masks = text_self_attention_masks[:, : self.model.max_text_len, : self.model.max_text_len]
            position_ids = position_ids[:, : self.model.max_text_len]
            tokenized["input_ids"] = tokenized["input_ids"][:, : self.model.max_text_len]
            tokenized["attention_mask"] = tokenized["attention_mask"][:, : self.model.max_text_len]
            tokenized["token_type_ids"] = tokenized["token_type_ids"][:, : self.model.max_text_len]

        # extract text embeddings
        if self.model.sub_sentence_present:
            tokenized_for_encoder = {k: v for k, v in tokenized.items() if k != "attention_mask"}
            tokenized_for_encoder["attention_mask"] = text_self_attention_masks
            tokenized_for_encoder["position_ids"] = position_ids
        else:
            # import ipdb; ipdb.set_trace()
            tokenized_for_encoder = tokenized

        bert_output = self.model.bert(**tokenized_for_encoder)  # bs, 195, 768

        encoded_text = self.model.feat_map(bert_output["last_hidden_state"])  # bs, 195, d_model
        text_token_mask = tokenized.attention_mask.bool()  # bs, 195
        # text_token_mask: True for nomask, False for mask
        # text_self_attention_masks: True for nomask, False for mask

        if encoded_text.shape[1] > self.model.max_text_len:
            encoded_text = encoded_text[:, : self.model.max_text_len, :]
            text_token_mask = text_token_mask[:, : self.model.max_text_len]
            position_ids = position_ids[:, : self.model.max_text_len]
            text_self_attention_masks = text_self_attention_masks[
                :, : self.model.max_text_len, : self.model.max_text_len
            ]

        self.text_dict = {
            "encoded_text": encoded_text,  # bs, 195, d_model
            "text_token_mask": text_token_mask,  # bs, 195
            "position_ids": position_ids,  # bs, 195
            "text_self_attention_masks": text_self_attention_masks,  # bs, 195,195
        }
        self.caption_tokenizer = self.model.tokenizer(self.caption)
        
    def _get_phrase_embeddings(self) -> torch.Tensor:
        """
        Extract phrase-level embeddings from self.text_dict and self.token_spans.
        Returns:
            phrase_embeds: [N_phrase, d_model]
        """
        encoded_text = self.text_dict["encoded_text"]  # [bs, L, d_model]
        assert encoded_text.shape[0] == 1, "Batch size must be 1 for phrase extraction"
        token_embeddings = encoded_text[0]  # [L, d_model]

        phrase_embeds = []
        for span in self.token_spans:
            phrase_embeds.append(_embedding_from_token_span(token_embeddings, span))

        return torch.stack(phrase_embeds, dim=0)  # [N_phrase, d_model]
    def get_grounding_output(self, image):
        with torch.no_grad():
            samples = image[None]
            if isinstance(samples, (list, torch.Tensor)):
                samples = nested_tensor_from_tensor_list(samples)

            # ===== First Forward Pass (原始文本) =====
            temp_text_dict = self.text_dict.copy()
            self.model.set_image_tensor(samples)

            # Extract multi-scale features
            srcs, masks = [], []
            for l, feat in enumerate(self.model.features):
                src, mask = feat.decompose()
                srcs.append(self.model.input_proj[l](src))
                masks.append(mask)
            if self.model.num_feature_levels > len(srcs):
                _len_srcs = len(srcs)
                for l in range(_len_srcs, self.model.num_feature_levels):
                    if l == _len_srcs:
                        src = self.model.input_proj[l](self.model.features[-1].tensors)
                    else:
                        src = self.model.input_proj[l](srcs[-1])
                    m = samples.mask
                    mask = F.interpolate(m[None].float(), size=src.shape[-2:]).to(torch.bool)[0]
                    pos_l = self.model.backbone[1](NestedTensor(src, mask)).to(src.dtype)
                    srcs.append(src)
                    masks.append(mask)
                    self.model.poss.append(pos_l)

            input_query_bbox = input_query_label = attn_mask = dn_meta = None
            hs, reference, hs_enc, ref_enc, init_box_proposal = self.model.transformer(
                srcs, masks, input_query_bbox, self.model.poss, input_query_label, attn_mask, temp_text_dict
            )

            # Get first-pass outputs
            layer_ref_sig = reference[-2]
            layer_bbox_embed = self.model.bbox_embed[-1]
            layer_hs = hs[-1]
            layer_delta_unsig = layer_bbox_embed(layer_hs)
            layer_outputs_unsig = layer_delta_unsig + inverse_sigmoid(layer_ref_sig)
            outputs_coord = layer_outputs_unsig.sigmoid()

            layer_cls_embed = self.model.class_embed[-1]
            outputs_class = layer_cls_embed(layer_hs, temp_text_dict)

            logits = outputs_class.sigmoid()[0]  # (nq, L_text)
            boxes_cxcywh = outputs_coord[0]      # (nq, 4)
            boxes = torch.stack([
                boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2,
                boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2,
                boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] / 2,
                boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] / 2,
            ], dim=1).clamp(0.0, 1.0)

            # Get phrase-level scores (first pass)
            positive_maps_orig = create_positive_map_from_span(
                self.caption_tokenizer,
                token_span=self.token_spans
            ).to(image.device)  # [num_phrases, L_text]
            logits_for_phrases = positive_maps_orig @ logits.T  # [num_phrases, nq]
            max_probs, _ = logits_for_phrases.max(dim=0)       # [nq]
            topk_idx = torch.topk(max_probs, k=min(10, len(max_probs)), largest=True).indices
            top_boxes = boxes[topk_idx]
            top_scores = max_probs[topk_idx]

            # ===== 构建增强文本：添加视觉 token =====
            refined_text_dict = self.text_dict.copy()
            orig_encoded_text = self.text_dict["encoded_text"]  # [1, L_text, d]
            original_text_length = orig_encoded_text.shape[1]
            orig_encoded_text_norm = F.normalize(orig_encoded_text, p=2, dim=-1)
            all_tokens = [orig_encoded_text_norm[0]]  # [L_text, d]

            # 准备视觉 token 及其 phrase 映射
            visual_token_list = []
            visual_token_phrase_ids = []  # 每个视觉 token 对应的 phrase index

            if top_scores.numel() > 0 and top_scores.max() > 0.1:
                phrase_assignments = logits_for_phrases.argmax(dim=0)  # [nq]
                valid_top_idx = topk_idx
                valid_phrase_ids = phrase_assignments[valid_top_idx]
                valid_boxes = top_boxes
                valid_scores = top_scores

                # Group by phrase
                phrase_to_data = {}
                for i, pid in enumerate(valid_phrase_ids):
                    pid = pid.item()
                    if pid not in phrase_to_data:
                        phrase_to_data[pid] = {'boxes': [], 'scores': []}
                    phrase_to_data[pid]['boxes'].append(valid_boxes[i])
                    phrase_to_data[pid]['scores'].append(valid_scores[i])

                # Process each phrase
                for pid, data in phrase_to_data.items():
                    boxes_list = torch.stack(data['boxes'])      # [N, 4]
                    scores_list = torch.stack(data['scores'])    # [N]

                    # NMS
                    keep = nms(boxes_list, scores_list, iou_threshold=0.6)
                    boxes_list = boxes_list[keep]
                    scores_list = scores_list[keep]

                    # Extract RoI features
                    roi_feats = self.extract_roi_visual_feature(
                        image, boxes_list, self.model.features, output_size=7
                    )
                    if roi_feats is None or roi_feats.shape[0] == 0:
                        continue

                    visual_feat = roi_feats.mean(dim=[-1, -2])  # [N, C]
                    z = self.visual_to_text_proj(visual_feat)   # [N, d_model]
                    z = F.normalize(z, p=2, dim=-1)

                    visual_token_list.append(z)
                    visual_token_phrase_ids.extend([pid] * z.shape[0])

            # 拼接视觉 token
            visual_tokens = torch.cat(visual_token_list, dim=0) if visual_token_list else None
            num_visual = visual_tokens.shape[0] if visual_tokens is not None else 0
            L_text = original_text_length
            L_total = L_text + num_visual

            if visual_tokens is not None:
                all_tokens.append(visual_tokens)
            final_embeddings = torch.cat(all_tokens, dim=0)  # [L_total, d]
            # refined_text_dict["encoded_text"] = final_embeddings.unsqueeze(0)

            # 更新 text_token_mask
            original_mask = refined_text_dict["text_token_mask"].squeeze(0)  # [L_text]
            if num_visual > 0:
                visual_mask = torch.ones(num_visual, dtype=torch.bool, device=image.device)
                new_mask = torch.cat([original_mask, visual_mask], dim=0)
            else:
                new_mask = original_mask
            # refined_text_dict["text_token_mask"] = new_mask.unsqueeze(0)
            # ===== 构建增强文本：添加视觉 token =====
            refined_text_dict = {}

            # 1. encoded_text: 拼接原始 + 视觉 tokens
            orig_encoded_text = self.text_dict["encoded_text"]  # [1, L_text, d]
            orig_encoded_text_norm = F.normalize(orig_encoded_text, p=2, dim=-1)
            L_text = orig_encoded_text.shape[1]

            if visual_tokens is not None:
                final_embeddings = torch.cat([orig_encoded_text_norm[0], visual_tokens], dim=0)  # [L_total, d]
            else:
                final_embeddings = orig_encoded_text_norm[0]
            refined_text_dict["encoded_text"] = final_embeddings.unsqueeze(0)  # [1, L_total, d]

            # 2. text_token_mask: 原始 mask + 新增视觉 tokens（全部可见）
            original_mask = self.text_dict["text_token_mask"][0]  # [L_text]
            if visual_tokens is not None:
                visual_mask = torch.ones(visual_tokens.shape[0], dtype=torch.bool, device=image.device)
                new_mask = torch.cat([original_mask, visual_mask], dim=0)  # [L_total]
            else:
                new_mask = original_mask
            refined_text_dict["text_token_mask"] = new_mask.unsqueeze(0)  # [1, L_total]

            # 3. position_ids: 延续原始位置编号
            original_pos_ids = self.text_dict["position_ids"][0]  # [L_text]
            L_total = new_mask.shape[0]
            if visual_tokens is not None:
                visual_pos_ids = torch.arange(L_text, L_total, device=image.device)
                new_pos_ids = torch.cat([original_pos_ids, visual_pos_ids], dim=0)
            else:
                new_pos_ids = original_pos_ids
            refined_text_dict["position_ids"] = new_pos_ids.unsqueeze(0)  # [1, L_total]

            L_total = refined_text_dict["encoded_text"].shape[1]
            full_attn_mask = torch.ones(L_total, L_total, dtype=torch.bool, device=image.device)

            # 如果你想更严格（比如文本不能看视觉），可以做掩码，但一般允许交互更好
            # For now, use full attention.
            refined_text_dict["text_self_attention_masks"] = full_attn_mask.unsqueeze(0)  # [1, L_total, L_total]
            # print(refined_text_dict["text_token_mask"])
            # ===== Second Forward Pass =====
            # input_query_bbox = input_query_label = attn_mask = dn_meta = None
            input_query_bbox = input_query_label = attn_mask = dn_meta = None
            hs2, reference2, _, _, _ = self.model.transformer(
                srcs, masks, input_query_bbox, self.model.poss, input_query_label, attn_mask, refined_text_dict
            )

            layer_hs2 = hs2[-1]
            layer_delta_unsig2 = layer_bbox_embed(layer_hs2)
            layer_ref_sig2 = reference2[-2]
            layer_outputs_unsig2 = layer_delta_unsig2 + inverse_sigmoid(layer_ref_sig2)
            outputs_coord2 = layer_outputs_unsig2.sigmoid()
            outputs_class2 = layer_cls_embed(layer_hs2, refined_text_dict)

            logits2 = outputs_class2.sigmoid()[0]  # [nq, L_total]
            boxes_cxcywh2 = outputs_coord2[0]
            boxes2 = torch.stack([
                boxes_cxcywh2[:, 0] - boxes_cxcywh2[:, 2] / 2,
                boxes_cxcywh2[:, 1] - boxes_cxcywh2[:, 3] / 2,
                boxes_cxcywh2[:, 0] + boxes_cxcywh2[:, 2] / 2,
                boxes_cxcywh2[:, 1] + boxes_cxcywh2[:, 3] / 2,
            ], dim=1).clamp(0.0, 1.0)

            # ===== 构建 token -> phrase 映射（用于 max 聚合）=====
            positive_maps = create_positive_map_from_span(
                self.caption_tokenizer,
                token_span=self.token_spans
            ).to(image.device)  # [num_phrases, L_text]

            # 获取文本部分的 logits (这里不需要切割)
            probs2 = (positive_maps @ logits2.T).T  # [nq, num_phrases]
            # print(positive_maps)
            # ===== 视觉 token -> 计算相似度并映射回短语（高效版）=====
            if visual_token_phrase_ids is not None and len(visual_token_phrase_ids) > 0:
                num_phrases = len(self.token_spans)
                num_visual = len(visual_token_phrase_ids)

                visual_norm = F.normalize(visual_tokens, p=2, dim=-1)  # [num_visual, D]

                # 构建稀疏映射矩阵: [num_phrases, num_visual]
                row_indices = []
                col_indices = []
                for vidx, pid in enumerate(visual_token_phrase_ids):
                    if isinstance(pid, int) and 0 <= pid < num_phrases:
                        row_indices.append(pid)
                        col_indices.append(vidx)

                if len(row_indices) == 0:
                    visual_probs_per_phrase = torch.zeros_like(probs2)
                else:
                    indices = torch.tensor([row_indices, col_indices], dtype=torch.long, device=image.device)
                    values = torch.ones(len(row_indices), dtype=torch.float, device=image.device)
                    phrase_to_visual_matrix = torch.sparse_coo_tensor(
                        indices,
                        values,
                        size=(num_phrases, num_visual)
                    ).coalesce()

                    # 计算所有查询与所有视觉 token 的相似度: [nq, num_visual]
                    sim_q_v = torch.mm(logits2, visual_norm.T)  # [nq, num_visual]

                    # 转置后做稀疏矩阵乘法: [num_phrases, num_visual] × [num_visual, nq] → [num_phrases, nq]
                    # 注意：torch.sparse.mm(A, B) 要求 A 是稀疏，B 是稠密
                    aggregated_sum = torch.sparse.mm(phrase_to_visual_matrix, sim_q_v.T)  # [num_phrases, nq]

                    # 计算每个短语对应的视觉 token 数量（用于平均）
                    counts = torch.sparse.sum(phrase_to_visual_matrix, dim=1).to_dense().clamp(min=1)  # [num_phrases]
                    visual_probs_per_phrase = (aggregated_sum / counts.unsqueeze(1)).T  # [nq, num_phrases]
            else:
                visual_probs_per_phrase = torch.zeros_like(probs2)

            # ===== 融合文本和视觉（可选）=====
            # 方案1: 取 max（保守，保留最强信号）
            fused_probs = torch.max(probs2, visual_probs_per_phrase)

            # ===== 后处理 =====
            max_probs2, _ = fused_probs.max(1)
            filt_mask2 = max_probs2 > self.test_threshold
            fused_probs = fused_probs[filt_mask2]
            boxes2 = boxes2[filt_mask2]

            # 添加背景类
            fused_probs = torch.cat((fused_probs, torch.zeros(fused_probs.size(0), 1).to(fused_probs.device)), dim=1)
            # max_probs2, labels2 = fused_probs.max(1)
            fused_probs = F.softmax(torch.log(fused_probs + 1e-8), dim=1)  # avoid log(0)
            max_probs2, labels2 = fused_probs.max(1)

            return boxes2, labels2, max_probs2, fused_probs

        

    def load_state_dict(self, state_dict, strict: bool = True):
        self.model.load_state_dict(state_dict, strict=strict)
        ##### Note that after the model is loaded, we initialize a text_dict
        self.cal_text_dict()


@META_ARCH_REGISTRY.register()
class GDINO_IOU_VISTOKEN_SUM(nn.Module):
    @configurable
    def __init__(
        self,
        *,
        type: str = "",
        device: str = "",
        classes: tuple = "",
        test_threshold: float = 0.25,
        topk : int = 5,
        nms_iou_threshold : float = 0.6,
        feature_map: int = 0,
        logger
    ):
        super().__init__()
        self.type = type
        model_config_path = load_gdino_backbone_config(self.type)
        args = SLConfig.fromfile(model_config_path)
        args.device = device
        self.test_threshold = test_threshold
        self.target_device = device
        self.topk = topk
        self.nms_iou_threshhold = nms_iou_threshold
        self.feature_map = feature_map
        self.model = build_model(args)
        self.classes = classes
        captions, cat2tokenspan = build_captions_and_token_span(self.classes, True)
        tokenspanlist = [cat2tokenspan[cat] for cat in self.classes]
        # assert([captions[i[0][0]:i[0][1]]  for i in tokenspanlist]==self.classes)
        self.caption = captions
        self.caption = self.caption.lower().strip()
        if not self.caption.endswith("."):
            self.caption = self.caption + "."
        self.token_spans = tokenspanlist
        logger.info("GDINO Model Type: {}".format(type))
        logger.info("Input text prompt:{}".format(self.caption))
        #  # Add a fixed projection head: visual feat (C_v) -> text space (d_model)
        # visual_dim = self.model.backbone[0].num_channels[0]  # e.g., 256 for SwinT
        # text_dim = self.model.d_model  # e.g., 256
        # self.visual_to_text_proj = nn.Linear(visual_dim, text_dim, bias=False)
        visual_dim = gdino_visual_dim(self.type)
        text_dim = 256  # usually 256
        self.visual_to_text_proj = nn.Linear(visual_dim, text_dim, bias=False)
        if visual_dim == text_dim:
            self.visual_to_text_proj.weight.data.copy_(torch.eye(text_dim))
        else:
            nn.init.normal_(self.visual_to_text_proj.weight, std=0.02)
        self.visual_to_text_proj.requires_grad_(False)
        # Optional: initialize with identity if dims match, or random
        if visual_dim == text_dim:
            self.visual_to_text_proj.weight.data.copy_(torch.eye(text_dim))
        else:
            nn.init.normal_(self.visual_to_text_proj.weight, std=0.02)
        self.visual_to_text_proj.requires_grad_(False)  # freeze
        # Freeze the entire Grounding DINO model
        for param in self.model.parameters():
            param.requires_grad_(False)
        # 在 __init__ 中初始化（假设你有一个 caption 或 phrase 的唯一标识）
        self.visual_memory = {}  # key: phrase_str, value: {"feat": tensor, "count": int}

        # 或者如果你只处理一个固定文本（如单 caption 测试）：
        self.ema_visual_feat = None
        self.ema_momentum = 0.9  # 可调
        self.model.eval()  # ensure no dropout/bn updates
        
    @classmethod
    def from_config(cls, cfg):
        return {
            "type": cfg.PRETRINEDMODEL.TYPE,
            "device": cfg.DEVICE,
            "classes":MetadataCatalog.get(cfg.DATASETS.TEST[0]).thing_classes,
            "test_threshold":cfg.PRETRINEDMODEL.TEST_THRESHOLD,
            "topk": cfg.HYPER.topk,
            "nms_iou_threshold": cfg.HYPER.nms_iou_threshold,
            "feature_map": cfg.HYPER.feature_map,
            "logger":setup_logger(cfg.OUTPUT_DIR, name = __name__, distributed_rank = comm.get_rank())
        }

    @property
    def device(self):
        return self.target_device
    
    def forward(self, batched_inputs: List[Dict[str, torch.Tensor]]):
        # print(batched_inputs[0]["image"].shape)
        images = [x["image"].to(self.device) for x in batched_inputs]
        bs = len(images)
        assert bs == 1
        with torch.no_grad():
            boxes, labels, scores, probs = self.get_grounding_output(images[0])
            assert boxes.size(0)==labels.size(0)==scores.size(0)==probs.size(0)
        # print(boxes,labels,scores,probs)
        # print(boxes)
        pred_dict = {
            "boxes": boxes,
            "size": [batched_inputs[0]['height'], batched_inputs[0]['width']],  # H,W
        }
        boxes = self.resize_boxes(pred_dict)
        assert len(boxes) == len(labels), "boxes and labels must have same length"
        assert len(scores) == len(labels), "scores and labels must have same length"
        size = (batched_inputs[0]['height'], batched_inputs[0]['width'])
        output = Instances(size)
        bo = Boxes(boxes)
        bo.clip(size)
        output.pred_boxes = bo
        output.scores = scores
        output.pred_classes = labels
        output.set('probs',probs)
        outputs = {"instances": output}
        return [outputs]
    def resize_boxes(self, tgt):
        H, W = tgt["size"]
        boxes = tgt["boxes"]  # xyxy normalized
        if boxes.numel() == 0:
            return boxes
        scale = torch.tensor([W, H, W, H], device=boxes.device)
        return boxes * scale

    def extract_roi_visual_feature(self, image_tensor, boxes, backbone_features, output_size=7):
        """
        Extract RoI visual features from backbone feature maps.
        boxes: normalized xyxy, shape [N, 4]
        backbone_features: list of NestedTensor from encoder
        """
        device = image_tensor.device
        H, W = image_tensor.shape[-2:]
        
        # Denormalize boxes to absolute coordinates
        boxes_abs = boxes.clone()
        boxes_abs[:, [0, 2]] *= W
        boxes_abs[:, [1, 3]] *= H
        
        # Ensure boxes are valid
        valid_boxes = (boxes_abs[:, 2] > boxes_abs[:, 0]) & (boxes_abs[:, 3] > boxes_abs[:, 1])
        boxes_abs = boxes_abs[valid_boxes]

        if len(boxes_abs) == 0:
            return None  # 或者返回空张量 torch.zeros((0, feat.size(1), output_size, output_size), device=device)

        # Use the highest resolution feature map (index 0)
        feat = backbone_features[self.feature_map].tensors  # [1, C, H_f, W_f]
        
        # Calculate spatial scale based on the ratio between original image and feature map size
        spatial_scale_w = feat.shape[-1] / W
        spatial_scale_h = feat.shape[-2] / H
        spatial_scale = min(spatial_scale_w, spatial_scale_h)  # 使用最小的比例以避免越界

        # Create box list with batch index
        box_batch = []
        for i, box in enumerate(boxes_abs):
            box_batch.append(torch.cat([torch.full((1, 1), float(0), device=device), box.unsqueeze(0)], dim=1))
        if not box_batch:
            return None
        box_batch = torch.cat(box_batch, dim=0)  # [N, 5]

        # Perform ROIAlign
        roi_feats = roi_align(
            input=feat,
            boxes=box_batch,
            output_size=(output_size, output_size),
            spatial_scale=spatial_scale,
            aligned=True
        )
        
        # 如果需要固定大小的特征向量，可以在此处添加池化操作
        # roi_feats = roi_feats.mean(dim=[-1, -2])  # [N, C]
        
        return roi_feats  # 返回 [N, C, output_size, output_size]
    
    def cal_text_dict(self):
        captions = [self.caption]
        # encoder texts
        tokenized = self.model.tokenizer(captions, padding="longest", return_tensors="pt").to(self.device)
        (text_self_attention_masks, position_ids, cate_to_token_mask_list,) = generate_masks_with_special_tokens_and_transfer_map(tokenized, self.model.specical_tokens, self.model.tokenizer)

        if text_self_attention_masks.shape[1] > self.model.max_text_len:
            text_self_attention_masks = text_self_attention_masks[:, : self.model.max_text_len, : self.model.max_text_len]
            position_ids = position_ids[:, : self.model.max_text_len]
            tokenized["input_ids"] = tokenized["input_ids"][:, : self.model.max_text_len]
            tokenized["attention_mask"] = tokenized["attention_mask"][:, : self.model.max_text_len]
            tokenized["token_type_ids"] = tokenized["token_type_ids"][:, : self.model.max_text_len]

        # extract text embeddings
        if self.model.sub_sentence_present:
            tokenized_for_encoder = {k: v for k, v in tokenized.items() if k != "attention_mask"}
            tokenized_for_encoder["attention_mask"] = text_self_attention_masks
            tokenized_for_encoder["position_ids"] = position_ids
        else:
            # import ipdb; ipdb.set_trace()
            tokenized_for_encoder = tokenized

        bert_output = self.model.bert(**tokenized_for_encoder)  # bs, 195, 768

        encoded_text = self.model.feat_map(bert_output["last_hidden_state"])  # bs, 195, d_model
        text_token_mask = tokenized.attention_mask.bool()  # bs, 195
        # text_token_mask: True for nomask, False for mask
        # text_self_attention_masks: True for nomask, False for mask

        if encoded_text.shape[1] > self.model.max_text_len:
            encoded_text = encoded_text[:, : self.model.max_text_len, :]
            text_token_mask = text_token_mask[:, : self.model.max_text_len]
            position_ids = position_ids[:, : self.model.max_text_len]
            text_self_attention_masks = text_self_attention_masks[
                :, : self.model.max_text_len, : self.model.max_text_len
            ]

        self.text_dict = {
            "encoded_text": encoded_text,  # bs, 195, d_model
            "text_token_mask": text_token_mask,  # bs, 195
            "position_ids": position_ids,  # bs, 195
            "text_self_attention_masks": text_self_attention_masks,  # bs, 195,195
        }
        self.caption_tokenizer = self.model.tokenizer(self.caption)
        
    def _get_phrase_embeddings(self) -> torch.Tensor:
        """
        Extract phrase-level embeddings from self.text_dict and self.token_spans.
        Returns:
            phrase_embeds: [N_phrase, d_model]
        """
        encoded_text = self.text_dict["encoded_text"]  # [bs, L, d_model]
        assert encoded_text.shape[0] == 1, "Batch size must be 1 for phrase extraction"
        token_embeddings = encoded_text[0]  # [L, d_model]

        phrase_embeds = []
        for span in self.token_spans:
            phrase_embeds.append(_embedding_from_token_span(token_embeddings, span))

        return torch.stack(phrase_embeds, dim=0)  # [N_phrase, d_model]
    def get_grounding_output(self, image):
        with torch.no_grad():
            samples = image[None]
            if isinstance(samples, (list, torch.Tensor)):
                samples = nested_tensor_from_tensor_list(samples)

            # ===== First Forward Pass (原始文本) =====
            temp_text_dict = self.text_dict.copy()
            self.model.set_image_tensor(samples)

            # Extract multi-scale features
            srcs, masks = [], []
            for l, feat in enumerate(self.model.features):
                src, mask = feat.decompose()
                srcs.append(self.model.input_proj[l](src))
                masks.append(mask)
            if self.model.num_feature_levels > len(srcs):
                _len_srcs = len(srcs)
                for l in range(_len_srcs, self.model.num_feature_levels):
                    if l == _len_srcs:
                        src = self.model.input_proj[l](self.model.features[-1].tensors)
                    else:
                        src = self.model.input_proj[l](srcs[-1])
                    m = samples.mask
                    mask = F.interpolate(m[None].float(), size=src.shape[-2:]).to(torch.bool)[0]
                    pos_l = self.model.backbone[1](NestedTensor(src, mask)).to(src.dtype)
                    srcs.append(src)
                    masks.append(mask)
                    self.model.poss.append(pos_l)

            input_query_bbox = input_query_label = attn_mask = dn_meta = None
            hs, reference, hs_enc, ref_enc, init_box_proposal = self.model.transformer(
                srcs, masks, input_query_bbox, self.model.poss, input_query_label, attn_mask, temp_text_dict
            )

            # Get first-pass outputs
            layer_ref_sig = reference[-2]
            layer_bbox_embed = self.model.bbox_embed[-1]
            layer_hs = hs[-1]
            layer_delta_unsig = layer_bbox_embed(layer_hs)
            layer_outputs_unsig = layer_delta_unsig + inverse_sigmoid(layer_ref_sig)
            outputs_coord = layer_outputs_unsig.sigmoid()

            layer_cls_embed = self.model.class_embed[-1]
            outputs_class = layer_cls_embed(layer_hs, temp_text_dict)

            logits = outputs_class.sigmoid()[0]  # (nq, L_text)
            boxes_cxcywh = outputs_coord[0]      # (nq, 4)
            boxes = torch.stack([
                boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2,
                boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2,
                boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] / 2,
                boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] / 2,
            ], dim=1).clamp(0.0, 1.0)

            # Get phrase-level scores (first pass)
            positive_maps_orig = create_positive_map_from_span(
                self.caption_tokenizer,
                token_span=self.token_spans
            ).to(image.device)  # [num_phrases, L_text]
            logits_for_phrases = positive_maps_orig @ logits.T  # [num_phrases, nq]
            max_probs, _ = logits_for_phrases.max(dim=0)       # [nq]
            topk_idx = torch.topk(max_probs, k=min(self.topk, len(max_probs)), largest=True).indices
            top_boxes = boxes[topk_idx]
            top_scores = max_probs[topk_idx]

            # ===== 构建增强文本：添加视觉 token =====
            refined_text_dict = self.text_dict.copy()
            orig_encoded_text = self.text_dict["encoded_text"]  # [1, L_text, d]
            original_text_length = orig_encoded_text.shape[1]
            orig_encoded_text_norm = F.normalize(orig_encoded_text, p=2, dim=-1)
            all_tokens = [orig_encoded_text_norm[0]]  # [L_text, d]

            # 准备视觉 token 及其 phrase 映射
            visual_token_list = []
            visual_token_phrase_ids = []  # 每个视觉 token 对应的 phrase index

            if top_scores.numel() > 0 and top_scores.max() > 0.1:
                phrase_assignments = logits_for_phrases.argmax(dim=0)  # [nq]
                valid_top_idx = topk_idx
                valid_phrase_ids = phrase_assignments[valid_top_idx]
                valid_boxes = top_boxes
                valid_scores = top_scores

                # Group by phrase
                phrase_to_data = {}
                for i, pid in enumerate(valid_phrase_ids):
                    pid = pid.item()
                    if pid not in phrase_to_data:
                        phrase_to_data[pid] = {'boxes': [], 'scores': []}
                    phrase_to_data[pid]['boxes'].append(valid_boxes[i])
                    phrase_to_data[pid]['scores'].append(valid_scores[i])

                # Process each phrase
                for pid, data in phrase_to_data.items():
                    boxes_list = torch.stack(data['boxes'])      # [N, 4]
                    scores_list = torch.stack(data['scores'])    # [N]

                    # NMS
                    keep = nms(boxes_list, scores_list, iou_threshold=self.nms_iou_threshhold)
                    boxes_list = boxes_list[keep]
                    scores_list = scores_list[keep]

                    # Extract RoI features
                    roi_feats = self.extract_roi_visual_feature(
                        image, boxes_list, self.model.features, output_size=7
                    )
                    if roi_feats is None or roi_feats.shape[0] == 0:
                        continue

                    visual_feat = roi_feats.mean(dim=[-1, -2])  # [N, C]
                    z = self.visual_to_text_proj(visual_feat)   # [N, d_model]
                    z = F.normalize(z, p=2, dim=-1)

                    visual_token_list.append(z)
                    visual_token_phrase_ids.extend([pid] * z.shape[0])

            # 拼接视觉 token
            visual_tokens = torch.cat(visual_token_list, dim=0) if visual_token_list else None
            num_visual = visual_tokens.shape[0] if visual_tokens is not None else 0
            L_text = original_text_length
            L_total = L_text + num_visual

            if visual_tokens is not None:
                all_tokens.append(visual_tokens)
            final_embeddings = torch.cat(all_tokens, dim=0)  # [L_total, d]
            # refined_text_dict["encoded_text"] = final_embeddings.unsqueeze(0)

            # 更新 text_token_mask
            original_mask = refined_text_dict["text_token_mask"].squeeze(0)  # [L_text]
            if num_visual > 0:
                visual_mask = torch.ones(num_visual, dtype=torch.bool, device=image.device)
                new_mask = torch.cat([original_mask, visual_mask], dim=0)
            else:
                new_mask = original_mask
            # refined_text_dict["text_token_mask"] = new_mask.unsqueeze(0)
            # ===== 构建增强文本：添加视觉 token =====
            refined_text_dict = {}

            # 1. encoded_text: 拼接原始 + 视觉 tokens
            orig_encoded_text = self.text_dict["encoded_text"]  # [1, L_text, d]
            orig_encoded_text_norm = F.normalize(orig_encoded_text, p=2, dim=-1)
            L_text = orig_encoded_text.shape[1]

            if visual_tokens is not None:
                final_embeddings = torch.cat([orig_encoded_text_norm[0], visual_tokens], dim=0)  # [L_total, d]
            else:
                final_embeddings = orig_encoded_text_norm[0]
            refined_text_dict["encoded_text"] = final_embeddings.unsqueeze(0)  # [1, L_total, d]

            # 2. text_token_mask: 原始 mask + 新增视觉 tokens（全部可见）
            original_mask = self.text_dict["text_token_mask"][0]  # [L_text]
            if visual_tokens is not None:
                visual_mask = torch.ones(visual_tokens.shape[0], dtype=torch.bool, device=image.device)
                new_mask = torch.cat([original_mask, visual_mask], dim=0)  # [L_total]
            else:
                new_mask = original_mask
            refined_text_dict["text_token_mask"] = new_mask.unsqueeze(0)  # [1, L_total]

            # 3. position_ids: 延续原始位置编号
            original_pos_ids = self.text_dict["position_ids"][0]  # [L_text]
            L_total = new_mask.shape[0]
            if visual_tokens is not None:
                visual_pos_ids = torch.arange(L_text, L_total, device=image.device)
                new_pos_ids = torch.cat([original_pos_ids, visual_pos_ids], dim=0)
            else:
                new_pos_ids = original_pos_ids
            refined_text_dict["position_ids"] = new_pos_ids.unsqueeze(0)  # [1, L_total]

            L_total = refined_text_dict["encoded_text"].shape[1]
            full_attn_mask = torch.ones(L_total, L_total, dtype=torch.bool, device=image.device)

            # 如果你想更严格（比如文本不能看视觉），可以做掩码，但一般允许交互更好
            # For now, use full attention.
            refined_text_dict["text_self_attention_masks"] = full_attn_mask.unsqueeze(0)  # [1, L_total, L_total]
            # print(refined_text_dict["text_token_mask"])
            # ===== Second Forward Pass =====
            # input_query_bbox = input_query_label = attn_mask = dn_meta = None
            hs2, reference2, _, _, _ = self.model.transformer(
                srcs, masks, input_query_bbox, self.model.poss, input_query_label, attn_mask, refined_text_dict
            )

            layer_hs2 = hs2[-1]
            layer_delta_unsig2 = layer_bbox_embed(layer_hs2)
            layer_ref_sig2 = reference2[-2]
            layer_outputs_unsig2 = layer_delta_unsig2 + inverse_sigmoid(layer_ref_sig2)
            outputs_coord2 = layer_outputs_unsig2.sigmoid()
            outputs_class2 = layer_cls_embed(layer_hs2, refined_text_dict)

            logits2 = outputs_class2.sigmoid()[0]  # [nq, L_total]
            boxes_cxcywh2 = outputs_coord2[0]
            boxes2 = torch.stack([
                boxes_cxcywh2[:, 0] - boxes_cxcywh2[:, 2] / 2,
                boxes_cxcywh2[:, 1] - boxes_cxcywh2[:, 3] / 2,
                boxes_cxcywh2[:, 0] + boxes_cxcywh2[:, 2] / 2,
                boxes_cxcywh2[:, 1] + boxes_cxcywh2[:, 3] / 2,
            ], dim=1).clamp(0.0, 1.0)

            # ===== 构建 token -> phrase 映射（用于 max 聚合）=====
            positive_maps = create_positive_map_from_span(
                self.caption_tokenizer,
                token_span=self.token_spans
            ).to(image.device)  # [num_phrases, L_text]
            positive_maps = F.normalize(positive_maps, p=2, dim=-1)
            # 获取文本部分的 logits (这里不需要切割)
            probs2 = (positive_maps @ logits2.T).T  # [nq, num_phrases]
            # print(positive_maps)
            # ===== 视觉 token -> 计算相似度并映射回短语（高效版）=====
            if visual_token_phrase_ids is not None and len(visual_token_phrase_ids) > 0:
                num_phrases = len(self.token_spans)
                num_visual = len(visual_token_phrase_ids)

                visual_norm = F.normalize(visual_tokens, p=2, dim=-1)  # [num_visual, D]

                # 构建稀疏映射矩阵: [num_phrases, num_visual]
                row_indices = []
                col_indices = []
                for vidx, pid in enumerate(visual_token_phrase_ids):
                    if isinstance(pid, int) and 0 <= pid < num_phrases:
                        row_indices.append(pid)
                        col_indices.append(vidx)

                if len(row_indices) == 0:
                    visual_probs_per_phrase = torch.zeros_like(probs2)
                else:
                    indices = torch.tensor([row_indices, col_indices], dtype=torch.long, device=image.device)
                    values = torch.ones(len(row_indices), dtype=torch.float, device=image.device)
                    phrase_to_visual_matrix = torch.sparse_coo_tensor(
                        indices,
                        values,
                        size=(num_phrases, num_visual)
                    ).coalesce()

                    # 计算所有查询与所有视觉 token 的相似度: [nq, num_visual]
                    sim_q_v = torch.mm(logits2, visual_norm.T)  # [nq, num_visual]

                    # 转置后做稀疏矩阵乘法: [num_phrases, num_visual] × [num_visual, nq] → [num_phrases, nq]
                    # 注意：torch.sparse.mm(A, B) 要求 A 是稀疏，B 是稠密
                    aggregated_sum = torch.sparse.mm(phrase_to_visual_matrix, sim_q_v.T)  # [num_phrases, nq]

                    # 计算每个短语对应的视觉 token 数量（用于平均）
                    counts = torch.sparse.sum(phrase_to_visual_matrix, dim=1).to_dense().clamp(min=1)  # [num_phrases]
                    visual_probs_per_phrase = (aggregated_sum / counts.unsqueeze(1)).T  # [nq, num_phrases]
            else:
                visual_probs_per_phrase = torch.zeros_like(probs2)

            # # ===== 融合文本和视觉（可选）=====
            # # 方案1: 取 max（保守，保留最强信号）
            visual_probs_per_phrase = torch.max(probs2, visual_probs_per_phrase)

            # ===== 融合文本和视觉（可选）=====
            # 方案1: 取 max（保守，保留最强信号）
            fused_probs = (probs2 + visual_probs_per_phrase) / 2.0

            # ===== 后处理 =====
            max_probs2, _ = fused_probs.max(1)
            filt_mask2 = max_probs2 > self.test_threshold
            fused_probs = fused_probs[filt_mask2]
            boxes2 = boxes2[filt_mask2]

            # 添加背景类
            fused_probs = torch.cat((fused_probs, torch.zeros(fused_probs.size(0), 1).to(fused_probs.device)), dim=1)
            max_probs2, labels2 = fused_probs.max(1)
            fused_probs = F.softmax(torch.log(fused_probs + 1e-8), dim=1)  # avoid log(0)
            # max_probs2, labels2 = fused_probs.max(1)

            return boxes2, labels2, max_probs2, fused_probs

        

    def load_state_dict(self, state_dict, strict: bool = True):
        self.model.load_state_dict(state_dict, strict=strict)
        ##### Note that after the model is loaded, we initialize a text_dict
        self.cal_text_dict()


@META_ARCH_REGISTRY.register()
class GDINO_IOU_VISTOKEN_ONLY_T(nn.Module):
    @configurable
    def __init__(
        self,
        *,
        type: str = "",
        device: str = "",
        classes: tuple = "",
        test_threshold: float = 0.25,
        topk : int = 5,
        nms_iou_threshold : float = 0.6,
        feature_map: int = 0,
        logger
    ):
        super().__init__()
        self.type = type
        model_config_path = load_gdino_backbone_config(self.type)
        args = SLConfig.fromfile(model_config_path)
        args.device = device
        self.test_threshold = test_threshold
        self.target_device = device
        self.topk = topk
        self.nms_iou_threshhold = nms_iou_threshold
        self.feature_map = feature_map
        self.model = build_model(args)
        self.classes = classes
        captions, cat2tokenspan = build_captions_and_token_span(self.classes, True)
        tokenspanlist = [cat2tokenspan[cat] for cat in self.classes]
        # assert([captions[i[0][0]:i[0][1]]  for i in tokenspanlist]==self.classes)
        self.caption = captions
        self.caption = self.caption.lower().strip()
        if not self.caption.endswith("."):
            self.caption = self.caption + "."
        self.token_spans = tokenspanlist
        logger.info("GDINO Model Type: {}".format(type))
        logger.info("Input text prompt:{}".format(self.caption))
        #  # Add a fixed projection head: visual feat (C_v) -> text space (d_model)
        # visual_dim = self.model.backbone[0].num_channels[0]  # e.g., 256 for SwinT
        # text_dim = self.model.d_model  # e.g., 256
        # self.visual_to_text_proj = nn.Linear(visual_dim, text_dim, bias=False)
        visual_dim = gdino_visual_dim(self.type)
        text_dim = 256  # usually 256
        self.visual_to_text_proj = nn.Linear(visual_dim, text_dim, bias=False)
        if visual_dim == text_dim:
            self.visual_to_text_proj.weight.data.copy_(torch.eye(text_dim))
        else:
            nn.init.normal_(self.visual_to_text_proj.weight, std=0.02)
        self.visual_to_text_proj.requires_grad_(False)
        # Optional: initialize with identity if dims match, or random
        if visual_dim == text_dim:
            self.visual_to_text_proj.weight.data.copy_(torch.eye(text_dim))
        else:
            nn.init.normal_(self.visual_to_text_proj.weight, std=0.02)
        self.visual_to_text_proj.requires_grad_(False)  # freeze
        # Freeze the entire Grounding DINO model
        for param in self.model.parameters():
            param.requires_grad_(False)
        # 在 __init__ 中初始化（假设你有一个 caption 或 phrase 的唯一标识）
        self.visual_memory = {}  # key: phrase_str, value: {"feat": tensor, "count": int}

        # 或者如果你只处理一个固定文本（如单 caption 测试）：
        self.ema_visual_feat = None
        self.ema_momentum = 0.9  # 可调
        self.model.eval()  # ensure no dropout/bn updates
        
    @classmethod
    def from_config(cls, cfg):
        return {
            "type": cfg.PRETRINEDMODEL.TYPE,
            "device": cfg.DEVICE,
            "classes":MetadataCatalog.get(cfg.DATASETS.TEST[0]).thing_classes,
            "test_threshold":cfg.PRETRINEDMODEL.TEST_THRESHOLD,
            "topk": cfg.HYPER.topk,
            "nms_iou_threshold": cfg.HYPER.nms_iou_threshold,
            "feature_map": cfg.HYPER.feature_map,
            "logger":setup_logger(cfg.OUTPUT_DIR, name = __name__, distributed_rank = comm.get_rank())
        }

    @property
    def device(self):
        return self.target_device
    
    def forward(self, batched_inputs: List[Dict[str, torch.Tensor]]):
        # print(batched_inputs[0]["image"].shape)
        images = [x["image"].to(self.device) for x in batched_inputs]
        bs = len(images)
        assert bs == 1
        with torch.no_grad():
            boxes, labels, scores, probs = self.get_grounding_output(images[0])
            assert boxes.size(0)==labels.size(0)==scores.size(0)==probs.size(0)
        # print(boxes,labels,scores,probs)
        # print(boxes)
        pred_dict = {
            "boxes": boxes,
            "size": [batched_inputs[0]['height'], batched_inputs[0]['width']],  # H,W
        }
        boxes = self.resize_boxes(pred_dict)
        assert len(boxes) == len(labels), "boxes and labels must have same length"
        assert len(scores) == len(labels), "scores and labels must have same length"
        size = (batched_inputs[0]['height'], batched_inputs[0]['width'])
        output = Instances(size)
        bo = Boxes(boxes)
        bo.clip(size)
        output.pred_boxes = bo
        output.scores = scores
        output.pred_classes = labels
        output.set('probs',probs)
        outputs = {"instances": output}
        return [outputs]
    def resize_boxes(self, tgt):
        H, W = tgt["size"]
        boxes = tgt["boxes"]  # xyxy normalized
        if boxes.numel() == 0:
            return boxes
        scale = torch.tensor([W, H, W, H], device=boxes.device)
        return boxes * scale

    def extract_roi_visual_feature(self, image_tensor, boxes, backbone_features, output_size=7):
        """
        Extract RoI visual features from backbone feature maps.
        boxes: normalized xyxy, shape [N, 4]
        backbone_features: list of NestedTensor from encoder
        """
        device = image_tensor.device
        H, W = image_tensor.shape[-2:]
        
        # Denormalize boxes to absolute coordinates
        boxes_abs = boxes.clone()
        boxes_abs[:, [0, 2]] *= W
        boxes_abs[:, [1, 3]] *= H
        
        # Ensure boxes are valid
        valid_boxes = (boxes_abs[:, 2] > boxes_abs[:, 0]) & (boxes_abs[:, 3] > boxes_abs[:, 1])
        boxes_abs = boxes_abs[valid_boxes]

        if len(boxes_abs) == 0:
            return None  # 或者返回空张量 torch.zeros((0, feat.size(1), output_size, output_size), device=device)

        # Use the highest resolution feature map (index 0)
        feat = backbone_features[self.feature_map].tensors  # [1, C, H_f, W_f]
        
        # Calculate spatial scale based on the ratio between original image and feature map size
        spatial_scale_w = feat.shape[-1] / W
        spatial_scale_h = feat.shape[-2] / H
        spatial_scale = min(spatial_scale_w, spatial_scale_h)  # 使用最小的比例以避免越界

        # Create box list with batch index
        box_batch = []
        for i, box in enumerate(boxes_abs):
            box_batch.append(torch.cat([torch.full((1, 1), float(0), device=device), box.unsqueeze(0)], dim=1))
        if not box_batch:
            return None
        box_batch = torch.cat(box_batch, dim=0)  # [N, 5]

        # Perform ROIAlign
        roi_feats = roi_align(
            input=feat,
            boxes=box_batch,
            output_size=(output_size, output_size),
            spatial_scale=spatial_scale,
            aligned=True
        )
        
        # 如果需要固定大小的特征向量，可以在此处添加池化操作
        # roi_feats = roi_feats.mean(dim=[-1, -2])  # [N, C]
        
        return roi_feats  # 返回 [N, C, output_size, output_size]
    
    def cal_text_dict(self):
        captions = [self.caption]
        # encoder texts
        tokenized = self.model.tokenizer(captions, padding="longest", return_tensors="pt").to(self.device)
        (text_self_attention_masks, position_ids, cate_to_token_mask_list,) = generate_masks_with_special_tokens_and_transfer_map(tokenized, self.model.specical_tokens, self.model.tokenizer)

        if text_self_attention_masks.shape[1] > self.model.max_text_len:
            text_self_attention_masks = text_self_attention_masks[:, : self.model.max_text_len, : self.model.max_text_len]
            position_ids = position_ids[:, : self.model.max_text_len]
            tokenized["input_ids"] = tokenized["input_ids"][:, : self.model.max_text_len]
            tokenized["attention_mask"] = tokenized["attention_mask"][:, : self.model.max_text_len]
            tokenized["token_type_ids"] = tokenized["token_type_ids"][:, : self.model.max_text_len]

        # extract text embeddings
        if self.model.sub_sentence_present:
            tokenized_for_encoder = {k: v for k, v in tokenized.items() if k != "attention_mask"}
            tokenized_for_encoder["attention_mask"] = text_self_attention_masks
            tokenized_for_encoder["position_ids"] = position_ids
        else:
            # import ipdb; ipdb.set_trace()
            tokenized_for_encoder = tokenized

        bert_output = self.model.bert(**tokenized_for_encoder)  # bs, 195, 768

        encoded_text = self.model.feat_map(bert_output["last_hidden_state"])  # bs, 195, d_model
        text_token_mask = tokenized.attention_mask.bool()  # bs, 195
        # text_token_mask: True for nomask, False for mask
        # text_self_attention_masks: True for nomask, False for mask

        if encoded_text.shape[1] > self.model.max_text_len:
            encoded_text = encoded_text[:, : self.model.max_text_len, :]
            text_token_mask = text_token_mask[:, : self.model.max_text_len]
            position_ids = position_ids[:, : self.model.max_text_len]
            text_self_attention_masks = text_self_attention_masks[
                :, : self.model.max_text_len, : self.model.max_text_len
            ]

        self.text_dict = {
            "encoded_text": encoded_text,  # bs, 195, d_model
            "text_token_mask": text_token_mask,  # bs, 195
            "position_ids": position_ids,  # bs, 195
            "text_self_attention_masks": text_self_attention_masks,  # bs, 195,195
        }
        self.caption_tokenizer = self.model.tokenizer(self.caption)
        
    def _get_phrase_embeddings(self) -> torch.Tensor:
        """
        Extract phrase-level embeddings from self.text_dict and self.token_spans.
        Returns:
            phrase_embeds: [N_phrase, d_model]
        """
        encoded_text = self.text_dict["encoded_text"]  # [bs, L, d_model]
        assert encoded_text.shape[0] == 1, "Batch size must be 1 for phrase extraction"
        token_embeddings = encoded_text[0]  # [L, d_model]

        phrase_embeds = []
        for span in self.token_spans:
            phrase_embeds.append(_embedding_from_token_span(token_embeddings, span))

        return torch.stack(phrase_embeds, dim=0)  # [N_phrase, d_model]
    def get_grounding_output(self, image):
        with torch.no_grad():
            samples = image[None]
            if isinstance(samples, (list, torch.Tensor)):
                samples = nested_tensor_from_tensor_list(samples)

            # ===== First Forward Pass (原始文本) =====
            temp_text_dict = self.text_dict.copy()
            self.model.set_image_tensor(samples)

            # Extract multi-scale features
            srcs, masks = [], []
            for l, feat in enumerate(self.model.features):
                src, mask = feat.decompose()
                srcs.append(self.model.input_proj[l](src))
                masks.append(mask)
            if self.model.num_feature_levels > len(srcs):
                _len_srcs = len(srcs)
                for l in range(_len_srcs, self.model.num_feature_levels):
                    if l == _len_srcs:
                        src = self.model.input_proj[l](self.model.features[-1].tensors)
                    else:
                        src = self.model.input_proj[l](srcs[-1])
                    m = samples.mask
                    mask = F.interpolate(m[None].float(), size=src.shape[-2:]).to(torch.bool)[0]
                    pos_l = self.model.backbone[1](NestedTensor(src, mask)).to(src.dtype)
                    srcs.append(src)
                    masks.append(mask)
                    self.model.poss.append(pos_l)

            input_query_bbox = input_query_label = attn_mask = dn_meta = None
            hs, reference, hs_enc, ref_enc, init_box_proposal = self.model.transformer(
                srcs, masks, input_query_bbox, self.model.poss, input_query_label, attn_mask, temp_text_dict
            )

            # Get first-pass outputs
            layer_ref_sig = reference[-2]
            layer_bbox_embed = self.model.bbox_embed[-1]
            layer_hs = hs[-1]
            layer_delta_unsig = layer_bbox_embed(layer_hs)
            layer_outputs_unsig = layer_delta_unsig + inverse_sigmoid(layer_ref_sig)
            outputs_coord = layer_outputs_unsig.sigmoid()

            layer_cls_embed = self.model.class_embed[-1]
            outputs_class = layer_cls_embed(layer_hs, temp_text_dict)

            logits = outputs_class.sigmoid()[0]  # (nq, L_text)
            boxes_cxcywh = outputs_coord[0]      # (nq, 4)
            boxes = torch.stack([
                boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2,
                boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2,
                boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] / 2,
                boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] / 2,
            ], dim=1).clamp(0.0, 1.0)

            # Get phrase-level scores (first pass)
            positive_maps_orig = create_positive_map_from_span(
                self.caption_tokenizer,
                token_span=self.token_spans
            ).to(image.device)  # [num_phrases, L_text]
            logits_for_phrases = positive_maps_orig @ logits.T  # [num_phrases, nq]
            max_probs, _ = logits_for_phrases.max(dim=0)       # [nq]
            topk_idx = torch.topk(max_probs, k=min(self.topk, len(max_probs)), largest=True).indices
            top_boxes = boxes[topk_idx]
            top_scores = max_probs[topk_idx]

            # ===== 构建增强文本：添加视觉 token =====
            refined_text_dict = self.text_dict.copy()
            orig_encoded_text = self.text_dict["encoded_text"]  # [1, L_text, d]
            original_text_length = orig_encoded_text.shape[1]
            orig_encoded_text_norm = F.normalize(orig_encoded_text, p=1, dim=-1)
            all_tokens = [orig_encoded_text_norm[0]]  # [L_text, d]

            visual_token_list = []
            visual_token_phrase_ids = []

            if top_scores.numel() > 0 and top_scores.max() > 0.1:
                phrase_assignments = logits_for_phrases.argmax(dim=0)  # [nq]
                valid_top_idx = topk_idx
                valid_phrase_ids = phrase_assignments[valid_top_idx]
                valid_boxes = top_boxes
                valid_scores = top_scores

                phrase_to_data = {}
                for i, pid in enumerate(valid_phrase_ids):
                    pid = pid.item()
                    if pid not in phrase_to_data:
                        phrase_to_data[pid] = {'boxes': [], 'scores': []}
                    phrase_to_data[pid]['boxes'].append(valid_boxes[i])
                    phrase_to_data[pid]['scores'].append(valid_scores[i])

                for pid, data in phrase_to_data.items():
                    boxes_list = torch.stack(data['boxes'])
                    scores_list = torch.stack(data['scores'])

                    keep = nms(boxes_list, scores_list, iou_threshold=self.nms_iou_threshhold)
                    boxes_list = boxes_list[keep]
                    scores_list = scores_list[keep]

                    roi_feats = self.extract_roi_visual_feature(
                        image, boxes_list, self.model.features, output_size=7
                    )
                    if roi_feats is None or roi_feats.shape[0] == 0:
                        continue

                    visual_feat = roi_feats.mean(dim=[-1, -2])
                    z = self.visual_to_text_proj(visual_feat)
                    z = F.normalize(z, p=1, dim=-1)

                    visual_token_list.append(z)
                    visual_token_phrase_ids.extend([pid] * z.shape[0])

            visual_tokens = torch.cat(visual_token_list, dim=0) if visual_token_list else None
            num_visual = visual_tokens.shape[0] if visual_tokens is not None else 0
            L_text = original_text_length
            L_total = L_text + num_visual

            if visual_tokens is not None:
                all_tokens.append(visual_tokens)
            final_embeddings = torch.cat(all_tokens, dim=0)

            original_mask = refined_text_dict["text_token_mask"].squeeze(0)
            if num_visual > 0:
                visual_mask = torch.ones(num_visual, dtype=torch.bool, device=image.device)
                new_mask = torch.cat([original_mask, visual_mask], dim=0)
            else:
                new_mask = original_mask

            refined_text_dict = {}

            orig_encoded_text = self.text_dict["encoded_text"]
            orig_encoded_text_norm = F.normalize(orig_encoded_text, p=1, dim=-1)
            L_text = orig_encoded_text.shape[1]

            if visual_tokens is not None:
                final_embeddings = torch.cat([orig_encoded_text_norm[0], visual_tokens], dim=0)
            else:
                final_embeddings = orig_encoded_text_norm[0]
            refined_text_dict["encoded_text"] = final_embeddings.unsqueeze(0)

            # 2. text_token_mask: 原始 mask + 新增视觉 tokens（全部可见）
            original_mask = self.text_dict["text_token_mask"][0]  # [L_text]
            if visual_tokens is not None:
                visual_mask = torch.ones(visual_tokens.shape[0], dtype=torch.bool, device=image.device)
                new_mask = torch.cat([original_mask, visual_mask], dim=0)  # [L_total]
            else:
                new_mask = original_mask
            refined_text_dict["text_token_mask"] = new_mask.unsqueeze(0)  # [1, L_total]

            # 3. position_ids: 延续原始位置编号
            original_pos_ids = self.text_dict["position_ids"][0]  # [L_text]
            L_total = new_mask.shape[0]
            if visual_tokens is not None:
                visual_pos_ids = torch.arange(L_text, L_total, device=image.device)
                new_pos_ids = torch.cat([original_pos_ids, visual_pos_ids], dim=0)
            else:
                new_pos_ids = original_pos_ids
            refined_text_dict["position_ids"] = new_pos_ids.unsqueeze(0)  # [1, L_total]

            L_total = refined_text_dict["encoded_text"].shape[1]
            full_attn_mask = torch.ones(L_total, L_total, dtype=torch.bool, device=image.device)

            # 如果你想更严格（比如文本不能看视觉），可以做掩码，但一般允许交互更好
            # For now, use full attention.
            refined_text_dict["text_self_attention_masks"] = full_attn_mask.unsqueeze(0)  # [1, L_total, L_total]
            # print(refined_text_dict["text_token_mask"])
            # ===== Second Forward Pass =====
            # input_query_bbox = input_query_label = attn_mask = dn_meta = None
            hs2, reference2, _, _, _ = self.model.transformer(
                srcs, masks, input_query_bbox, self.model.poss, input_query_label, attn_mask, refined_text_dict
            )

            layer_hs2 = hs2[-1]
            layer_delta_unsig2 = layer_bbox_embed(layer_hs2)
            layer_ref_sig2 = reference2[-2]
            layer_outputs_unsig2 = layer_delta_unsig2 + inverse_sigmoid(layer_ref_sig2)
            outputs_coord2 = layer_outputs_unsig2.sigmoid()
            outputs_class2 = layer_cls_embed(layer_hs2, refined_text_dict)

            logits2 = outputs_class2.sigmoid()[0]  # [nq, L_total]
            boxes_cxcywh2 = outputs_coord2[0]
            boxes2 = torch.stack([
                boxes_cxcywh2[:, 0] - boxes_cxcywh2[:, 2] / 2,
                boxes_cxcywh2[:, 1] - boxes_cxcywh2[:, 3] / 2,
                boxes_cxcywh2[:, 0] + boxes_cxcywh2[:, 2] / 2,
                boxes_cxcywh2[:, 1] + boxes_cxcywh2[:, 3] / 2,
            ], dim=1).clamp(0.0, 1.0)

            # ===== 构建 token -> phrase 映射（用于 max 聚合）=====
            positive_maps = create_positive_map_from_span(
                self.caption_tokenizer,
                token_span=self.token_spans
            ).to(image.device)  # [num_phrases, L_text]
            positive_maps = F.normalize(positive_maps, p=1, dim=-1)
            # 获取文本部分的 logits (这里不需要切割)
            probs2 = (positive_maps @ logits2.T).T  # [nq, num_phrases]
            # print(positive_maps)
            # ===== 视觉 token -> 计算相似度并映射回短语（高效版）=====
            if visual_token_phrase_ids is not None and len(visual_token_phrase_ids) > 0:
                num_phrases = len(self.token_spans)
                num_visual = len(visual_token_phrase_ids)

                visual_norm = F.normalize(visual_tokens, p=1, dim=-1)  # [num_visual, D]

                # 构建稀疏映射矩阵: [num_phrases, num_visual]
                row_indices = []
                col_indices = []
                for vidx, pid in enumerate(visual_token_phrase_ids):
                    if isinstance(pid, int) and 0 <= pid < num_phrases:
                        row_indices.append(pid)
                        col_indices.append(vidx)

                if len(row_indices) == 0:
                    visual_probs_per_phrase = torch.zeros_like(probs2)
                else:
                    indices = torch.tensor([row_indices, col_indices], dtype=torch.long, device=image.device)
                    values = torch.ones(len(row_indices), dtype=torch.float, device=image.device)
                    phrase_to_visual_matrix = torch.sparse_coo_tensor(
                        indices,
                        values,
                        size=(num_phrases, num_visual)
                    ).coalesce()

                    # 计算所有查询与所有视觉 token 的相似度: [nq, num_visual]
                    sim_q_v = torch.mm(logits2, visual_norm.T)  # [nq, num_visual]

                    # 转置后做稀疏矩阵乘法: [num_phrases, num_visual] × [num_visual, nq] → [num_phrases, nq]
                    # 注意：torch.sparse.mm(A, B) 要求 A 是稀疏，B 是稠密
                    aggregated_sum = torch.sparse.mm(phrase_to_visual_matrix, sim_q_v.T)  # [num_phrases, nq]

                    # 计算每个短语对应的视觉 token 数量（用于平均）
                    counts = torch.sparse.sum(phrase_to_visual_matrix, dim=1).to_dense().clamp(min=1)  # [num_phrases]
                    visual_probs_per_phrase = (aggregated_sum / counts.unsqueeze(1)).T  # [nq, num_phrases]
            else:
                visual_probs_per_phrase = torch.zeros_like(probs2)

            # # ===== 融合文本和视觉（可选）=====
            # # 方案1: 取 max（保守，保留最强信号）
            # visual_probs_per_phrase = torch.max(probs2, visual_probs_per_phrase)
            

            # ===== 融合文本和视觉（可选）=====
            # 方案1: 取 max（保守，保留最强信号）
            # fused_probs = probs2
            fused_probs = torch.max(probs2, visual_probs_per_phrase)

            # ===== 后处理 =====
            max_probs2, _ = fused_probs.max(1)
            filt_mask2 = max_probs2 > self.test_threshold
            fused_probs = fused_probs[filt_mask2]
            boxes2 = boxes2[filt_mask2]

            # 添加背景类
            fused_probs = torch.cat((fused_probs, torch.zeros(fused_probs.size(0), 1).to(fused_probs.device)), dim=1)
            max_probs2, labels2 = fused_probs.max(1)
            fused_probs = F.softmax(torch.log(fused_probs + 1e-8), dim=1)  # avoid log(0)
            # max_probs2, labels2 = fused_probs.max(1)

            return boxes2, labels2, max_probs2, fused_probs

        

    def load_state_dict(self, state_dict, strict: bool = True):
        self.model.load_state_dict(state_dict, strict=strict)
        ##### Note that after the model is loaded, we initialize a text_dict
        self.cal_text_dict()