"""Browse saved validation predictions by trainer, fold, and case."""

import json
from pathlib import Path

import ipywidgets as widgets
from IPython.display import display
from matplotlib import pyplot as plt

from playground.visualise import visualise_volume


def show_fold_validation(data_root, results_root, default_dataset_id, default_validation_trainer, *, axis='z', initial_slice=0):
    """Browse saved validation predictions by trainer, fold, and case."""
    dataset_results = results_root / default_dataset_id

    def validation_folds(trainer_directory: Path) -> list[Path]:
        """Find folds with saved out-of-fold predictions."""
        return sorted(
            fold_directory
            for fold_directory in trainer_directory.glob("fold_*")
            if fold_directory.is_dir()
            and any((fold_directory / "validation").glob("*.nii.gz"))
        )


    trainer_directories = sorted(
        trainer_directory
        for trainer_directory in dataset_results.iterdir()
        if trainer_directory.is_dir() and validation_folds(trainer_directory)
    )
    if not trainer_directories:
        raise FileNotFoundError(
            f"No trainer validation predictions found under {dataset_results}"
        )

    default_trainer_directory = next(
        (
            trainer_directory
            for trainer_directory in trainer_directories
            if trainer_directory.name == default_validation_trainer
        ),
        trainer_directories[0],
    )
    validation_trainer_selector = widgets.Dropdown(
        options=[
            (trainer_directory.name, str(trainer_directory))
            for trainer_directory in trainer_directories
        ],
        value=str(default_trainer_directory),
        description="Trainer:",
        layout=widgets.Layout(width="80%"),
    )
    validation_fold_selector = widgets.Dropdown(
        options=[],
        description="Fold:",
        layout=widgets.Layout(width="40%"),
    )
    validation_case_selector = widgets.Dropdown(
        options=[],
        description="Volume:",
        layout=widgets.Layout(width="40%"),
    )
    validation_output = widgets.Output()
    validation_figures = []
    validation_slice_links = []
    updating_validation_selectors = False


    def refresh_validation_cases(change=None):
        """Populate the case list for the selected fold."""
        nonlocal updating_validation_selectors

        if updating_validation_selectors:
            return
        validation_directory = Path(validation_fold_selector.value) / "validation"
        prediction_paths = sorted(validation_directory.glob("*.nii.gz"))
        if not prediction_paths:
            raise FileNotFoundError(
                f"No validation predictions found in {validation_directory}"
            )

        current_prediction = validation_case_selector.value
        updating_validation_selectors = True
        try:
            validation_case_selector.options = [
                (path.name.removesuffix(".nii.gz"), str(path))
                for path in prediction_paths
            ]
            available_predictions = {str(path) for path in prediction_paths}
            validation_case_selector.value = (
                current_prediction
                if current_prediction in available_predictions
                else str(prediction_paths[0])
            )
        finally:
            updating_validation_selectors = False
        display_validation_case()


    def refresh_validation_folds(change=None):
        """Populate the fold list for the selected trainer."""
        nonlocal updating_validation_selectors

        trainer_directory = Path(validation_trainer_selector.value)
        folds = validation_folds(trainer_directory)
        if not folds:
            raise FileNotFoundError(
                f"No validation folds found under {trainer_directory}"
            )

        current_fold = validation_fold_selector.value
        updating_validation_selectors = True
        try:
            validation_fold_selector.options = [
                (fold_directory.name, str(fold_directory))
                for fold_directory in folds
            ]
            available_folds = {str(fold_directory) for fold_directory in folds}
            validation_fold_selector.value = (
                current_fold
                if current_fold in available_folds
                else str(folds[0])
            )
        finally:
            updating_validation_selectors = False
        refresh_validation_cases()


    def display_validation_case(change=None):
        """Draw the saved validation prediction beside the manual mask."""
        if updating_validation_selectors:
            return

        validation_output.clear_output(wait=True)
        for link in validation_slice_links:
            link.unlink()
        validation_slice_links.clear()
        for figure in validation_figures:
            plt.close(figure)
        validation_figures.clear()

        prediction_path = Path(validation_case_selector.value)
        case_id = prediction_path.name.removesuffix(".nii.gz")
        dataset_root = data_root / default_dataset_id
        image_path = dataset_root / "imagesTr" / f"{case_id}_0000.nii.gz"
        ground_truth_path = dataset_root / "labelsTr" / f"{case_id}.nii.gz"
        for source_path in (image_path, ground_truth_path):
            if not source_path.is_file():
                raise FileNotFoundError(
                    f"Validation case {case_id} is missing its source file: "
                    f"{source_path}"
                )

        dataset_metadata = json.loads((dataset_root / "dataset.json").read_text())
        class_labels = {
            int(label_id): label_name
            for label_name, label_id in dataset_metadata["labels"].items()
        }

        with validation_output:
            ground_truth_figure, ground_truth_slider = visualise_volume(
                image_path,
                ground_truth_path,
                label_names=class_labels,
                axis=axis,
                initial_slice=initial_slice,
                show=False,
            )
            prediction_figure, prediction_slider = visualise_volume(
                image_path,
                prediction_path,
                label_names=class_labels,
                axis=axis,
                initial_slice=initial_slice,
                show=False,
            )
            validation_figures.extend([ground_truth_figure, prediction_figure])
            validation_slice_links.append(
                widgets.jslink(
                    (ground_truth_slider, "value"),
                    (prediction_slider, "value"),
                )
            )
            display(
                widgets.HBox(
                    [
                        widgets.VBox(
                            [
                                widgets.HTML("<b>Ground truth</b>"),
                                ground_truth_slider,
                                ground_truth_figure.canvas,
                            ],
                            layout=widgets.Layout(width="50%"),
                        ),
                        widgets.VBox(
                            [
                                widgets.HTML("<b>Validation prediction</b>"),
                                prediction_slider,
                                prediction_figure.canvas,
                            ],
                            layout=widgets.Layout(width="50%"),
                        ),
                    ],
                    layout=widgets.Layout(width="100%"),
                )
            )


    validation_trainer_selector.observe(refresh_validation_folds, names="value")
    validation_fold_selector.observe(refresh_validation_cases, names="value")
    validation_case_selector.observe(display_validation_case, names="value")
    display(
        widgets.VBox(
            [
                widgets.HTML("<h3>nnU-Net validation predictions</h3>"),
                validation_trainer_selector,
                widgets.HBox([validation_fold_selector, validation_case_selector]),
                validation_output,
            ]
        )
    )
    refresh_validation_folds()
