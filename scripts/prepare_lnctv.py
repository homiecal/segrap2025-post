"""Stage the public LNCTVSeg release using the experiment's case names, plans and folds."""

import argparse
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import SimpleITK as sitk

DATASET = "Dataset008_Internal_Cohort_CE_NC"
CONFIG = Path(__file__).resolve().parents[1] / "configs" / DATASET
CORRECTED_NC = {"volume_0008", "volume_0055"}


def _register_and_resample(ce: sitk.Image, nc: sitk.Image) -> sitk.Image:
    """Rigidly align the moving NC scan to the fixed CE grid shared by the label."""
    ce_float = sitk.Cast(ce, sitk.sitkFloat32)
    nc_float = sitk.Cast(nc, sitk.sitkFloat32)
    initial_transform = sitk.CenteredTransformInitializer(
        ce_float,
        nc_float,
        sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.GEOMETRY,
    )

    registration = sitk.ImageRegistrationMethod()
    registration.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    registration.SetMetricSamplingStrategy(registration.RANDOM)
    registration.SetMetricSamplingPercentage(0.01, seed=42)
    registration.SetInterpolator(sitk.sitkLinear)
    registration.SetOptimizerAsGradientDescent(
        learningRate=1.0,
        numberOfIterations=200,
        convergenceMinimumValue=1e-6,
        convergenceWindowSize=10,
    )
    registration.SetOptimizerScalesFromPhysicalShift()
    registration.SetShrinkFactorsPerLevel([4, 2, 1])
    registration.SetSmoothingSigmasPerLevel([2, 1, 0])
    registration.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    registration.SetInitialTransform(initial_transform, inPlace=False)

    transform = registration.Execute(ce_float, nc_float)
    return sitk.Resample(
        nc,
        ce,
        transform,
        sitk.sitkLinear,
        -1024.0,
        nc.GetPixelID(),
    )


def prepare(release, raw, preprocessed, corrected_nc=None):
    internal = release.resolve() / "Internal_Cohort"
    folds = json.loads((CONFIG / "splits_final.json").read_text())
    training = sorted(set(folds[0]["train"] + folds[0]["val"]))
    testing = sorted(
        f"{label.name.removesuffix('.nii.gz')}_{modality}"
        for label in (internal / "labelsTs").glob("*.nii.gz")
        for modality in ("NC", "CE")
    )
    if len(testing) != 60:
        raise ValueError(f"Expected 30 paired internal holdout patients under {internal}")
    raw.mkdir(parents=True, exist_ok=True)
    preprocessed.mkdir(parents=True, exist_ok=True)

    # Each completed directory is published together. Keep pre-existing data intact.
    if not (raw / DATASET).exists():
        with TemporaryDirectory(dir=raw) as staging:
            dataset = Path(staging) / DATASET
            for split, cases in (("Tr", training), ("Ts", testing)):
                images = dataset / f"images{split}"
                labels = dataset / f"labels{split}"
                images.mkdir(parents=True)
                labels.mkdir()
                for case in cases:
                    patient, modality = case.rsplit("_", 1)
                    channel = {"NC": "0000", "CE": "0001"}[modality]
                    source = internal / images.name / f"{patient}_{channel}.nii.gz"
                    label = internal / labels.name / f"{patient}.nii.gz"
                    (labels / f"{case}.nii.gz").symlink_to(label.resolve(strict=True))
                    target = images / f"{case}_0000.nii.gz"
                    if split == "Tr" and modality == "NC" and patient in CORRECTED_NC:
                        if corrected_nc is None:
                            ce = internal / images.name / f"{patient}_0001.nii.gz"
                            print(f"Registering {patient} NC to CE", flush=True)
                            corrected = _register_and_resample(
                                sitk.ReadImage(str(ce)), sitk.ReadImage(str(source))
                            )
                            sitk.WriteImage(corrected, str(target))
                            continue
                        source = corrected_nc / target.name
                    target.symlink_to(source.resolve(strict=True))
            shutil.copyfile(CONFIG / "dataset.json", dataset / "dataset.json")
            dataset.rename(raw / DATASET)
    else:
        for split, cases in (("Tr", training), ("Ts", testing)):
            for case in cases:
                for path in (raw / DATASET / f"images{split}" / f"{case}_0000.nii.gz",
                             raw / DATASET / f"labels{split}" / f"{case}.nii.gz"):
                    if not path.is_file():
                        raise ValueError(f"Incomplete existing dataset: {path}")
    destination = preprocessed / DATASET
    destination.mkdir(exist_ok=True)
    for src in CONFIG.glob("*.json"):
        dst = destination / src.name
        if dst.exists() and json.loads(dst.read_text()) != json.loads(src.read_text()):
            raise ValueError(f"Existing experiment settings differ: {dst}")
        if not dst.exists():
            shutil.copyfile(src, dst)

    for index, modality in enumerate(("CE", "NC", "CE", "CE"), start=1):
        source = release.resolve() / f"Testing_Cohort_{index}"
        target = raw / f"Dataset00{index + 1}_Testing_Cohort_{index}_{modality}"
        if not (source / "imagesTs").is_dir() or not (source / "labelsTs").is_dir():
            raise FileNotFoundError(source)
        if not target.exists():
            target.symlink_to(source, target_is_directory=True)
    print(f"Ready: {DATASET} ({len(training)} training scans, {len(testing)} holdout scans)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="Extracted LNCTVSeg-DataSet directory")
    parser.add_argument("--corrected-nc", type=Path, help="Existing Dataset008 imagesTr with the two corrected NC scans")
    args = parser.parse_args()
    prepare(args.release, Path(os.environ["nnUNet_raw"]), Path(os.environ["nnUNet_preprocessed"]), args.corrected_nc)
