# Official MaskCLIP comparison

Source is https://github.com/iamwangyabin/OpenSDI at commit
02c93d4891303637cb5d6852d3de63a099d69843. The ignored clone is in baselines/OpenSDI.
Checkpoints come from https://huggingface.co/nebula/MaskCLIP-weights at revision
765f09adbce63ae201dfa451256fbbc419919450.

The README example checkpoint MaskCLIP_sd15_20241103_17_45_16.pth failed strict
architecture compatibility. Its saved configuration uses 1024-pixel inputs and
a different decoder. It was rejected before dataset evaluation. The next
512-pixel checkpoint, MaskCLIP_sd15_20241108_09_14_22.pth, was chosen by matching
all names and tensor shapes to the released architecture, without inspecting
test performance. The adjacent 20241109 file also has compatible metadata, but
is not part of this experiment. See scripts/inspect_maskclip_header.py.

The adapter in scripts/evaluate_maskclip.py retains the architecture, skips
redundant pretrained initialization and requires strict final state loading.
It omits the training registry and exposes the original classification logits
as a softmax score. Its classification-only forward must agree with a full
forward before scoring the dataset. Mask localization performance is not measured.

Use the project environment with PyTorch and torchvision already installed.
Additional inference dependencies used here are timm==1.0.15, setuptools==80.9.0,
einops==0.8.2, ftfy, regex and OpenAI CLIP commit
d05afc436d78f1c48dc0dbf8e5980a9d471f35f6. IMDLBenCo==0.1.22 was also installed
during setup but its training pipeline is not required by the inference adapter.
No upgrade to the installed GPU PyTorch was made.

From lens-forensics, reproduce using the following commands.

```powershell
git clone https://github.com/iamwangyabin/OpenSDI.git baselines/OpenSDI
git -C baselines/OpenSDI checkout 02c93d4891303637cb5d6852d3de63a099d69843
.venv/Scripts/python.exe -m scripts.download_maskclip
.venv/Scripts/python.exe -m scripts.evaluate_robustness
.venv/Scripts/python.exe -m scripts.evaluate_maskclip
.venv/Scripts/python.exe -m scripts.compare_maskclip_robustness
```

The full local test contains 591 images sourced from the checkpoint's training
dataset. The primary cross-model analysis uses only 159 official-test-origin
images and the same 161 clean official-test-origin validation images to set
all thresholds. The remaining all-750 comparison is descriptive. Neither analysis
is a reproduction of the complete official OpenSDI benchmark. The independent
origin subset was previously examined during LENS development, so the follow-up
remains exploratory.
