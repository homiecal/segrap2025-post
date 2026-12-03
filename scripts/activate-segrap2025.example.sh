#!/usr/bin/env bash
# Set DATA to the directory holding LNCTVSeg-DataSet, then source this file
# from the repository root after installing the environment in the README.

: "${DATA:?Set DATA to the data directory}"
source .venv/bin/activate || return 1

export nnUNet_raw="$DATA/nnUNet_raw"
export nnUNet_preprocessed="$DATA/nnUNet_preprocessed"
export nnUNet_results="$DATA/nnUNet_results"
export nnUNet_predictions="$DATA/predictions"
export nnUNet_extTrainer="$PWD/nnunet_extensions"
export nnUNet_compile=False
