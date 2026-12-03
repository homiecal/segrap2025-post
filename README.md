# SegRap2025

I used nnU-Net to compare a ResEnc-M baseline with modality experts, OAR pretraining, and recursive gated convolutions for lymph node CTV segmentation.

## 1. Install

All setup assumes linux machine with an NVIDIA GPU and [uv](https://docs.astral.sh/uv/getting-started/installation/). Setup includes cloning the repo, cloning my forked nnU-Net repo (which includes HD95 and NSD in the nnUNet evaluate functions).

I ran all of my experiments on a HPC cluster with Slurm.

```bash
git clone https://github.com/homiecal/segrap2025-post.git
cd segrap2025-post
git clone --branch segrap2025-post https://github.com/homiecal/nnUNet-segrap2025.git nnUNet
uv sync --locked --python 3.12
source .venv/bin/activate
```

This branch includes the evaluator for area-weighted NSD at 2 mm.

## 2. Download and prepare the data

Download the data [LNCTVSeg-DataSet.zip](https://figshare.com/articles/dataset/LNCTVSeg-DataSet_zip/26793622?file=48684664) from and see [Task02: LN CTV Segmentation on SegRap2025 Challenge Wesbite](https://hilab-git.github.io/SegRap2025_Challenge/dataset.html) for more details, and the **passwords for the zip files**. Set `DATA` to a storage directory containing the extracted `LNCTVSeg-DataSet/` folder.

```bash
export DATA=/path/to/segrap-data
export nnUNet_raw="$DATA/nnUNet_raw"
export nnUNet_preprocessed="$DATA/nnUNet_preprocessed"
export nnUNet_results="$DATA/nnUNet_results"
export nnUNet_extTrainer="$PWD/nnunet_extensions"
export nnUNet_compile=False
mkdir -p "$nnUNet_results"

python scripts/prepare_lnctv.py "$DATA/LNCTVSeg-DataSet"
nnUNetv2_extract_fingerprint -d 8 --verify_dataset_integrity
nnUNetv2_preprocess -d 8 -c 3d_fullres -plans_name nnUNetResEncUNetMPlans
```

Dataset008 has 236 training scans from 118 patients (`volume_0007` and `volume_0024` were removed due to missing labels). CE and NC are separate cases and stay together in each fold. Preparation registers the two NC scans that need alignment and installs the saved plans and folds. [Data preparation details](docs/SEGRAP2025_TASK02_TRAINING_AND_EVALUATION.md#training-data)

## 3. Train one fold

Start with fold 0. Repeat with `FOLD=1`, `2`, `3`, and `4` for the five-model ensemble. Run the experiment you want in the same shell. I trained folds in parallel using a single GPU for each fold.

```bash
FOLD=0
RESENC=nnUNetResEncUNetMPlans
BASE=nnUNetTrainer_250epochs_NoMirroring
train() { nnUNetv2_train 8 3d_fullres "$FOLD" -p "$1" -tr "$2" --npz "${@:3}"; }
```

**ResEnc-M baseline** · 250 epochs, mirroring disabled.

```bash
train "$RESENC" "$BASE"
```

**Modality experts** · Train the mixed model first. Each expert resumes its fold’s mixed checkpoint at epoch 125 and trains to epoch 250.

```bash
train "$RESENC" nnUNetTrainerDataset008MixedResEncM125NoMirror
train "$RESENC" nnUNetTrainerDataset008CEResEncM125x2NoMirror
train "$RESENC" nnUNetTrainerDataset008NCResEncM125x2NoMirror
```

**RGConv** · Train the encoder-only and decoder-only models separately. The encoder command uses the revised residual block for the rerun. The original post’s encoder score came from the earlier gate-only block.

```bash
train nnUNetPlans nnUNetTrainerSegRapResidualGatedEncoder_NoMirror
train nnUNetPlans nnUNetTrainerSegRapResidualGatedDecoder_NoMirror
```

**OAR pretraining** · Pretrain once on SegRap2023, then initialize each Dataset008 fold from that checkpoint. [OAR download and training commands](docs/SEGRAP2025_TASK02_TRAINING_AND_EVALUATION.md#oar-pretraining)

**Mirroring comparison** · For the post’s fold-1 comparison, run the 1000-epoch ResEnc-M with and without mirroring alongside the 250-epoch baseline.

```bash
FOLD=1
train "$RESENC" nnUNetTrainer
train "$RESENC" nnUNetTrainerNoMirroring
train "$RESENC" "$BASE"
```

## 4. Evaluate

Fold validation scores are in `$nnUNet_results/Dataset008_Internal_Cohort_CE_NC/<trainer>__<plans>__3d_fullres/fold_<N>/validation/summary.json`. For the internal holdout and four external cohorts, ensemble all five final checkpoints and score the predictions. [Prediction, expert routing, and evaluation commands](docs/SEGRAP2025_TASK02_TRAINING_AND_EVALUATION.md#holdout-and-external-evaluation)
