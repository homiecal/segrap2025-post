"""Stage the single-channel CT evaluation cohorts with symlinks."""

import argparse
import json
from pathlib import Path

FOLDS = (0, 1, 2, 3, 4)
CHECKPOINT = 'checkpoint_final.safetensors'

COHORTS = {
    'Dataset002_Testing_Cohort_1_CE': [('Dataset002_Testing_Cohort_1_CE', '0001', '')],
    'Dataset003_Testing_Cohort_2_NC': [('Dataset003_Testing_Cohort_2_NC', '0000', '')],
    'Dataset004_Testing_Cohort_3_CE': [('Dataset004_Testing_Cohort_3_CE', '0001', '')],
    'Dataset005_Testing_Cohort_4_CE': [('Dataset005_Testing_Cohort_4_CE', '0001', '')],
    'Dataset008_Internal_Cohort_CE_NC': [('Dataset008_Internal_Cohort_CE_NC', '0000', '')],
    'Dataset008_Internal_Holdout_CE_NC': [
        ('Dataset006_Internal_Cohort_NC', '0000', '_NC'),
        ('Dataset007_Internal_Cohort_CE', '0001', '_CE'),
    ],
}


def stage_cohort(raw_root: Path, cohort: str, destination: Path) -> int:
    links = {}
    for dataset, channel, modality_suffix in COHORTS[cohort]:
        root = raw_root.resolve() / dataset
        suffix = f'_{channel}.nii.gz'
        images = {p.name[:-len(suffix)]: p for p in (root / 'imagesTs').glob(f'*{suffix}')}
        labels = {p.name[:-7]: p for p in (root / 'labelsTs').glob('*.nii.gz')}
        if not labels or images.keys() != labels.keys():
            raise ValueError(f'{dataset} does not have matching {channel} images and labels in imagesTs and labelsTs')
        for case, label in labels.items():
            stem = f'{case}{modality_suffix}'
            links[destination / 'images' / f'{stem}_0000.nii.gz'] = images[case]
            links[destination / 'labels' / f'{stem}.nii.gz'] = label

    for kind in ('images', 'labels'):
        directory = destination / kind
        directory.mkdir(parents=True, exist_ok=True)
        unexpected = set(directory.glob('*.nii.gz')) - links.keys()
        if unexpected:
            raise ValueError(f'Unexpected staged inputs in {directory}')
    for link, source in links.items():
        if link.is_symlink() and link.resolve() == source.resolve():
            continue
        if link.exists() or link.is_symlink():
            raise FileExistsError(f'Staged input already exists with a different target: {link}')
        link.symlink_to(source)
    return len(links) // 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw_root', type=Path)
    parser.add_argument('cohort', choices=COHORTS)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--model-folder', type=Path, help='Record the model used for this evaluation.')
    args = parser.parse_args()
    if args.model_folder:
        output = args.destination.parent
        recipe_path = output / 'evaluation_recipe.json'
        recipe = {
            'cohort': args.cohort,
            'raw_root': str(args.raw_root.resolve()),
            'model_folder': str(args.model_folder.resolve(strict=True)),
            'folds': list(FOLDS),
            'checkpoint': CHECKPOINT,
            'mirroring_axes_policy': 'checkpoint',
        }
        if recipe_path.exists():
            if json.loads(recipe_path.read_text()) != recipe:
                parser.error('The output folder belongs to a different evaluation recipe.')
        elif any(output.glob('*.nii.gz')):
            parser.error('Use a fresh output folder for predictions without an evaluation recipe.')
    count = stage_cohort(args.raw_root, args.cohort, args.destination)
    if args.model_folder and not recipe_path.exists():
        recipe_path.write_text(json.dumps(recipe, indent=2) + '\n')
    print(f'{args.cohort}: staged {count} image/label pairs')


if __name__ == '__main__':
    main()
