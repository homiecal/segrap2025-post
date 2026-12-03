# SegRap experiment commands

Run these examples from the repository root after completing the [README setup](../README.md).

## Training data

The public archive contains `Internal_Cohort/` and `Testing_Cohort_1/` through `Testing_Cohort_4/`. Keep it after preparation because Dataset008 links to its scans. The saved training folds exclude `volume_0007` and `volume_0024`.

During data preparation, `scripts/prepare_lnctv.py` automatically rigidly registers the NC scans for `volume_0008` and `volume_0055` to the voxel grid shared by their paired CE scans and labels. The training plans use a 48 × 192 × 192 patch and a batch size of 2.

## OAR pretraining

Download the 120-case training scans and the one-hot labels from the [SegRap2023 organizers](https://segrap2023.grand-challenge.org/dataset/). Extract both archives into `$DATA/SegRap2023/` so that it contains `SegRap2023_Training_Set_120cases/` and `SegRap2023_Training_Set_120cases_OneHot_Labels/`.

Prepare Dataset001, transfer the Dataset008 ResEnc-M plans, and pretrain OAR fold 0 for 1000 epochs.

```bash
OAR=Dataset001_SegRap2023_OAR
OAR_PLAN=nnUNetResEncMFromDataset008
OAR_TRAINER=nnUNetTrainer_1000epochs_NoMirroring
python scripts/prepare_segrap2023_oar.py "$DATA/SegRap2023"
nnUNetv2_extract_fingerprint -d 1 --verify_dataset_integrity
nnUNetv2_move_plans_between_datasets -s 8 -t 1 -sp "$RESENC" -tp "$OAR_PLAN"
cp "$nnUNet_raw/$OAR/dataset.json" "$nnUNet_preprocessed/$OAR/dataset.json"
nnUNetv2_preprocess -d 1 -c 3d_fullres -plans_name "$OAR_PLAN"
nnUNetv2_train 1 3d_fullres 0 -p "$OAR_PLAN" -tr "$OAR_TRAINER"
```

Fine-tune each fold on the six CTV labels using the same best OAR checkpoint. The separate results directory keeps these models alongside the scratch baseline.

```bash
WEIGHTS="$nnUNet_results/$OAR/${OAR_TRAINER}__${OAR_PLAN}__3d_fullres/fold_0/checkpoint_best.safetensors"
for FOLD in 0 1 2 3 4; do
    nnUNet_results="$nnUNet_results/from-oar" train "$RESENC" "$BASE" -pretrained_weights "$WEIGHTS"
done
```

## Holdout and external evaluation

Choose a trained model and cohort. This example scores the baseline on the paired internal holdout. For a fine-tuned model, select the corresponding folder under `$nnUNet_results/from-oar/`.

```bash
DS=Dataset008_Internal_Cohort_CE_NC
MODEL="$nnUNet_results/$DS/${BASE}__${RESENC}__3d_fullres"
COHORT=$DS
OUT="$DATA/predictions/baseline/$COHORT"
python scripts/stage_segrap_holdout.py "$nnUNet_raw" "$COHORT" "$OUT/inputs" --model-folder "$MODEL"
nnUNetv2_predict_from_modelfolder -m "$MODEL" -i "$OUT/inputs/images" -o "$OUT" -f 0 1 2 3 4 -chk checkpoint_final.safetensors
nnUNetv2_evaluate_folder "$OUT/inputs/labels" "$OUT" -djfile "$MODEL/dataset.json" -pfile "$MODEL/plans.json"
```

Read Dice, HD95 (mm), and NSD at 2 mm from `$OUT/summary.json`. Repeat with a distinct output directory for each model and cohort. The external cohort names are:

- `Dataset002_Testing_Cohort_1_CE`
- `Dataset003_Testing_Cohort_2_NC`
- `Dataset004_Testing_Cohort_3_CE`
- `Dataset005_Testing_Cohort_4_CE`

For external modality experts, use the model matching the cohort suffix. For the paired internal holdout, stage once, predict each modality with its own expert and evaluate their combined predictions:

```bash
OUT="$DATA/predictions/experts/$DS"
python scripts/stage_segrap_holdout.py "$nnUNet_raw" "$DS" "$OUT/inputs"
for modality in CE NC; do
    trainer="nnUNetTrainerDataset008${modality}ResEncM125x2NoMirror"
    MODEL="$nnUNet_results/$DS/${trainer}__${RESENC}__3d_fullres"
    mkdir -p "$OUT/inputs/$modality"
    ln -sfn "$OUT"/inputs/images/*_"${modality}"_0000.nii.gz "$OUT/inputs/$modality/"
    nnUNetv2_predict_from_modelfolder -m "$MODEL" -i "$OUT/inputs/$modality" -o "$OUT" -f 0 1 2 3 4 -chk checkpoint_final.safetensors
done
nnUNetv2_evaluate_folder "$OUT/inputs/labels" "$OUT" -djfile "$MODEL/dataset.json" -pfile "$MODEL/plans.json"
```
