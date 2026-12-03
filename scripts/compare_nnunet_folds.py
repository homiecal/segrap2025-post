"""Export loss histories and whole-volume scores for runs on the same fold."""

import argparse
import csv
import json
from pathlib import Path

from nnunetv2.utilities.checkpoints import load_checkpoint_file


def read_fold(directory, expected_epochs, expected_cases, fold):
    checkpoint = load_checkpoint_file(
        str(directory / 'checkpoint_final.safetensors'),
        keys=('logging', 'trainer_name', 'current_epoch', 'init_args', 'inference_allowed_mirroring_axes'),
    )
    if checkpoint['current_epoch'] != expected_epochs or checkpoint['init_args']['fold'] != fold:
        raise ValueError(f'Unexpected epoch count or fold in {directory}')

    history = checkpoint['logging']
    metrics = ('train_losses', 'val_losses', 'lrs', 'mean_fg_dice')
    if any(len(history[key]) != expected_epochs for key in metrics):
        raise ValueError(f'Incomplete per-epoch history in {directory}')

    summary_path = directory / 'validation' / 'summary.json'
    summary = json.loads(summary_path.read_text())
    cases = [Path(case['reference_file']).name for case in summary['metric_per_case']]
    if len(cases) != len(expected_cases) or set(cases) != expected_cases:
        raise ValueError(f'Validation cases do not match the saved fold in {summary_path}')
    axes = checkpoint['inference_allowed_mirroring_axes']
    return {
        'trainer': checkpoint['trainer_name'],
        'epochs': expected_epochs,
        'inference_mirroring_axes': list(axes) if axes is not None else None,
        'validation_summary': str(summary_path),
        'foreground_mean': {k: summary['foreground_mean'][k] for k in ('Dice', 'HD95', 'NSD2mm')},
        'per_label_dice': {label: scores['Dice'] for label, scores in summary['mean'].items()},
    }, history


def export_comparison(fold_dirs, expected_epochs, splits_file, fold, output):
    splits = json.loads(splits_file.read_text())
    expected_cases = {f'{case}.nii.gz' for case in splits[fold]['val']}
    results = [read_fold(directory, epochs, expected_cases, fold)
               for directory, epochs in zip(fold_dirs, expected_epochs, strict=True)]
    if len({run['trainer'] for run, _ in results}) != len(results):
        raise ValueError('Comparison requires distinct trainer names')

    output.mkdir(parents=True, exist_ok=True)
    with (output / 'loss_history.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('trainer', 'epoch', 'train_loss', 'validation_loss', 'learning_rate', 'patch_dice'))
        for run, history in results:
            for i, values in enumerate(zip(history['train_losses'], history['val_losses'], history['lrs'],
                                           history['mean_fg_dice'], strict=True), start=1):
                writer.writerow((run['trainer'], i, *(float(value) for value in values)))

    scores = {'fold': fold, 'validation_cases': len(expected_cases), 'models': [run for run, _ in results]}
    (output / 'fold_scores.json').write_text(json.dumps(scores, indent=2) + '\n')

    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 7), layout='constrained')
    for run, history in results:
        epochs = range(1, run['epochs'] + 1)
        for ax, key in zip(axes, ('train_losses', 'val_losses'), strict=True):
            ax.plot(epochs, history[key], label=run['trainer'], linewidth=1)
    axes[0].set_ylabel('Training loss')
    axes[1].set_ylabel('Patch validation loss')
    axes[1].set_xlabel('Epoch')
    axes[0].legend()
    fig.savefig(output / 'loss_curves.png', dpi=150)
    plt.close(fig)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fold_dirs', nargs='+', type=Path)
    parser.add_argument('--expected-epochs', nargs='+', type=int, required=True)
    parser.add_argument('--splits', type=Path, required=True)
    parser.add_argument('--fold', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if len(args.fold_dirs) != len(args.expected_epochs):
        parser.error('Provide one expected epoch count per fold directory.')
    scores = export_comparison(args.fold_dirs, args.expected_epochs, args.splits, args.fold, args.output)
    for model in scores['models']:
        print(f"{model['trainer']}: Dice {model['foreground_mean']['Dice']:.6f}")


if __name__ == '__main__':
    main()
