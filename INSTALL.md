# Installation Guide

Tested environment: **Python 3.7.16, CUDA 11.3, PyTorch 1.10.1**, single/multi-GPU.

## Step 1: Create environment

```bash
conda create -n vitprompt python=3.7 -y
conda activate vitprompt
```

## Step 2: Install PyTorch (match your CUDA version)

```bash
# CUDA 11.3 (tested)
pip install torch==1.10.1+cu113 torchvision==0.11.2+cu113 -f https://download.pytorch.org/whl/torch_stable.html

# CUDA 10.2 (alternative)
# pip install torch==1.10.1+cu102 torchvision==0.11.2+cu102 -f https://download.pytorch.org/whl/torch_stable.html
```

## Step 3: Install Detectron2 (from source, REQUIRED)

```bash
pip install ninja fvcore iopath
git clone https://github.com/facebookresearch/detectron2.git
cd detectron2 && git checkout v0.6 && pip install -e . && cd ..
```

Verify: `python -c "import detectron2; print(detectron2.__version__)"` → `0.6`

## Step 4: Install GroundingDINO (from source, REQUIRED)

```bash
git clone https://github.com/IDEA-Research/GroundingDINO.git
cd GroundingDINO && pip install -e . && cd ..
```

## Step 5: Install remaining dependencies

```bash
pip install -r requirements.txt
```

## Step 6: Download model weights

```bash
mkdir -p weights && cd weights
wget https://github.com/IDEA-Research/GroundingDINO/releases/download/v1.0.0/groundingdino_swint_ogc.pth
wget https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0/groundingdino_swinb_cogcoor.pth
cd ..
```

## Step 7: Verify installation

```bash
python main_gdino.py \
    --config-file configs/GDINO/GDINO_PASCAL_C_Fog.yaml \
    --model swinT \
    --method GDINO_IOU_VISTOKEN \
    --output_dir output/test
```

## Troubleshooting

- **detectron2 import error**: Rebuild from source after changing CUDA/torch versions.
- **CUDA out of memory**: Reduce batch size or use Swin-T.
- **GroundingDINO compile error**: Ensure CUDA toolkit matches PyTorch CUDA (`nvcc --version`).
