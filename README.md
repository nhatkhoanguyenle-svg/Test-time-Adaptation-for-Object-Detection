# ViTPrompt: Training-Free Prompt Refinement with Visual Tokens for Open-Vocabulary Detection

<p align="center">
  <a href="https://openaccess.thecvf.com/content/CVPR2026/papers/Qin_ViTPrompt_Training-Free_Prompt_Refinement_with_Visual_Tokens_for_Open-Vocabulary_Detection_CVPR_2026_paper.pdf"><img src="https://img.shields.io/badge/Paper-CVPR%202026-blue" alt="CVPR 2026 Paper"></a>
  <img src="https://img.shields.io/badge/Python-3.7%2B-green" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-1.10%2B-red" alt="PyTorch">
  <img src="https://img.shields.io/badge/License-MIT-yellow" alt="License">
</p>

Official PyTorch implementation of **ViTPrompt** (CVPR 2026), a backpropagation-free test-time adaptation method for open-vocabulary object detection built on frozen Grounding DINO.

📄 **Paper**: [CVF Open Access](https://openaccess.thecvf.com/content/CVPR2026/papers/Qin_ViTPrompt_Training-Free_Prompt_Refinement_with_Visual_Tokens_for_Open-Vocabulary_Detection_CVPR_2026_paper.pdf)

> 📌 **TL;DR:** ViTPrompt runs **two forward passes** on frozen GDINO — the first extracts RoI visual tokens, the second injects them into text queries — jointly refining bounding boxes and phrase scores **without any gradient backpropagation or trainable parameters**.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Installation](#installation)
- [Data Preparation](#data-preparation)
- [Quick Start](#quick-start)
- [Main Results](#main-results)
- [Method Details](#method-details)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)

---

## Overview

Open-vocabulary detectors like Grounding DINO degrade sharply under domain shift (fog, corruption, style transfer). ViTPrompt adapts **at test time** without touching model weights:

1. **Stage 1** — Standard frozen GDINO forward pass → initial proposals + multi-scale features
2. **Stage 2** — Extract RoI visual tokens via RoIAlign, concatenate with text features, run a **second** cross-modal forward pass
3. **Fusion** — Element-wise max of text-branch and visual-branch logits

No backpropagation · No extra trainable parameters · +0.14% FLOPs

---

## Installation

### Step 1: Create Conda Environment

```bash
conda create -n vitprompt python=3.7 -y
conda activate vitprompt
```

### Step 2: Install PyTorch (match your CUDA)

```bash
# CUDA 11.3 (tested)
pip install torch==1.10.1+cu113 torchvision==0.11.2+cu113 \
    -f https://download.pytorch.org/whl/torch_stable.html

# CUDA 10.2 (alternative)
# pip install torch==1.10.1+cu102 torchvision==0.11.2+cu102 \
#     -f https://download.pytorch.org/whl/torch_stable.html
```

### Step 3: Install Detectron2 (from source)

```bash
pip install ninja fvcore iopath
git clone https://github.com/facebookresearch/detectron2.git
cd detectron2
git checkout v0.6
pip install -e .
cd ..
```

Verify: `python -c "import detectron2; print(detectron2.__version__)"` → `0.6`

### Step 4: Install GroundingDINO (from source)

```bash
git clone https://github.com/IDEA-Research/GroundingDINO.git
cd GroundingDINO
pip install -e .
cd ..
```

### Step 5: Install Remaining Dependencies

```bash
pip install -r requirements.txt
```

> If `torch`/`torchvision` conflict (already installed in Step 2), run:
> `pip install -r requirements.txt --no-deps`

---

## Data Preparation

### Model Checkpoints

```bash
mkdir -p weights && cd weights

# Swin-T
wget https://github.com/IDEA-Research/GroundingDINO/releases/download/v1.0.0/groundingdino_swint_ogc.pth

# Swin-B
wget https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0/groundingdino_swinb_cogcoor.pth

cd ..
```

### Datasets

Set the environment variable to your data root:

```bash
export DETECTRON2_DATASETS=/path/to/datasets
```

The expected directory structure is:

```
$DETECTRON2_DATASETS/
├── VOCdevkit/                        # PASCAL VOC 2007 (clean)
│   └── VOC2007/
│       ├── Annotations/
│       ├── ImageSets/Main/test.txt
│       └── JPEGImages/
├── VOCdevkit_fog/                    # PASCAL-C (15 corruptions, one dir each)
├── VOCdevkit_frost/
├── VOCdevkit_snow/
├── ...                               # (brightness, contrast, ..., zoom_blur)
├── coco/
│   └── val2017/                      # COCO 2017 val (clean)
├── coco_corrupted/
│   ├── fog/
│   ├── frost/
│   ├── snow/
│   └── ...                           # (15 corruption subdirs)
└── CityScapes_FoggyCityScapes/
    └── VOC2007/
        ├── Annotations/
        ├── ImageSets/Main/val_foggy_0.02.txt
        └── JPEGImages/
```

**PASCAL-C / COCO-C**: Generate corrupted images using [imagecorruptions](https://github.com/michaelisIL/imagecorruptions) at severity 5:

```bash
pip install imagecorruptions
# Apply to PASCAL VOC 2007 test and COCO 2017 val
```

**FoggyCityscapes**: Use depth-aware synthetic fog on Cityscapes val split.

---

## Quick Start

### Single Corruption

```bash
# ViTPrompt on PASCAL-C Fog (Swin-T)
python main_gdino.py \
    --config-file configs/GDINO/GDINO_PASCAL_C_Fog.yaml \
    --model swinT \
    --method GDINO_IOU_VISTOKEN \
    --output_dir output/pascal_fog
```

**Key arguments:**

| Argument | Default | Description |
|----------|---------|-------------|
| `--config-file` | `configs/GDINO/GDINO_PASCAL_C_Fog.yaml` | Config YAML |
| `--model` | `swinT` | Backbone: `swinT` or `swinB` |
| `--method` | `GDINO_LH` | Meta-architecture: use `GDINO_IOU_VISTOKEN` for ViTPrompt |
| `--output_dir` | `None` | Output directory for results |
| `--thre` | `0.0` | Detection confidence threshold |

### Full Evaluation (All 15 Corruptions)

```bash
# PASCAL-C + COCO-C, Swin-T, 4 GPUs
GPUS=0,1,2,3 bash run_coco_pascal_full_eval.sh

# Swin-B
MODEL=swinB GPUS=0,1,2,3 bash run_coco_pascal_full_eval.sh

# FoggyCityscapes
GPUS=0 bash run_foggy_cityscapes.sh
```

---

## Main Results

### FoggyCityscapes (mAP₅₀)

| Method | Backbone | mAP₅₀ |
|--------|----------|:-----:|
| GDINO | Swin-T | 23.88 |
| TDA | Swin-T | 25.08 |
| BCA+ | Swin-T | 26.65 |
| **ViTPrompt (Ours)** | **Swin-T** | **29.11** |
| GDINO | Swin-B | 31.34 |
| BCA+ | Swin-B | 36.22 |
| **ViTPrompt (Ours)** | **Swin-B** | **37.28** |

### PASCAL-C (mean AP@50, 15 corruptions)

| Method | Swin-T | Swin-B |
|--------|:------:|:------:|
| GDINO | 35.95 | 71.40 |
| BCA+ | 42.52 | 71.28 |
| **ViTPrompt (Ours)** | **43.03** | **71.40** |

---

## Method Details

ViTPrompt (`GDINO_IOU_VISTOKEN`) pipeline:

```
Input image + caption
        │
   ┌────▼────┐
   │ Stage 1 │  Frozen GDINO forward → proposals {b_q, p_q, s_q}
   └────┬────┘
        │
   RoIAlign → visual tokens v_m = RoIAlign(F_1, b_m)
        │
   ┌────▼────┐
   │ Stage 2 │  F_t^aug = concat(F_t, [v_1, ..., v_M])
   │         │  Second GDINO forward → refined boxes + fused logits
   └────┬────┘
        │
   Element-wise max fusion → final detections
```

---

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{qin2026vitprompt,
  title={ViTPrompt: Training-Free Prompt Refinement with Visual Tokens for Open-Vocabulary Detection},
  author={Qin, Yitong and Zhou, Lihua and Wei, Jiwei and Ran, Ran and He, Shiyuan and Ma, Zeyu and Li, Shuaifeng and Li, Nianxin and Shen, Heng Tao},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2026}
}
```

---

## Acknowledgements

This project builds upon [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) and [Detectron2](https://github.com/facebookresearch/detectron2). We thank their authors for the excellent codebases.

## License

This project is released under the [MIT License](LICENSE).
