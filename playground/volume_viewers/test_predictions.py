"""Compare manual test masks with saved predictions and optional probability maps."""

import json
from dataclasses import dataclass
from pathlib import Path

import ipywidgets as widgets
from IPython.display import display
from matplotlib import pyplot as plt

from playground.visualise import visualise_probability_overlay, visualise_volume


@dataclass(frozen=True)
class ImageLabelPair:
    image_id: str
    case_id: str
    image_path: Path
    label_path: Path


def discover_image_label_pairs(root: str | Path) -> list[ImageLabelPair]:
    """Find image files and pair each contrast image with its case label."""
    root = Path(root)
    image_paths = sorted((root / "imagesTs").glob("*.nii.gz"))
    label_paths = sorted((root / "labelsTs").glob("*.nii.gz"))
    labels = {path.name.removesuffix(".nii.gz"): path for path in label_paths}

    pairs = []
    missing_labels = []
    image_case_ids = set()
    for image_path in image_paths:
        image_id = image_path.name.removesuffix(".nii.gz")
        if len(image_id) <= 5 or image_id[-5] != "_":
            raise ValueError(
                f"Image filename must end with a 5-character contrast suffix: "
                f"{image_path.name}"
            )

        case_id = image_id[:-5]
        image_case_ids.add(case_id)
        label_path = labels.get(case_id)
        if label_path is None:
            missing_labels.append(image_path.name)
            continue
        pairs.append(
            ImageLabelPair(
                image_id=image_id,
                case_id=case_id,
                image_path=image_path,
                label_path=label_path,
            )
        )

    if missing_labels:
        raise ValueError(
            "No matching label found for image(s): " + ", ".join(missing_labels)
        )

    orphaned_labels = sorted(set(labels) - image_case_ids)
    if orphaned_labels:
        raise ValueError(
            "No matching image found for label(s): " + ", ".join(orphaned_labels)
        )

    return pairs



def _prediction_image_pairs(dataset_root: Path, prediction_folder: Path) -> list[ImageLabelPair]:
    """Pair staged single-channel CTs with their labels and available predictions."""
    inputs = prediction_folder / "inputs"
    images = inputs / "images"
    labels = inputs / "labels"
    if not (images.is_dir() and labels.is_dir()):
        return discover_image_label_pairs(dataset_root)

    pairs = []
    for image in sorted(images.glob("*_0000.nii.gz")):
        case_id = image.name.removesuffix("_0000.nii.gz")
        label = labels / f"{case_id}.nii.gz"
        if image.is_file() and label.is_file() and (prediction_folder / label.name).is_file():
            pairs.append(ImageLabelPair(image.name.removesuffix(".nii.gz"), case_id, image, label))
    return pairs


def show_test_predictions(data_root, predictions_root, default_dataset_id, default_image_id, *, axis='z', initial_slice=0):
    """Compare manual test masks with saved predictions and optional probability maps."""
    dataset_ids = sorted(
        path.name
        for path in data_root.iterdir()
        if path.is_dir() and (path / "imagesTs").is_dir() and (path / "labelsTs").is_dir()
    )
    if not dataset_ids:
        raise FileNotFoundError(f"No testing datasets found under {data_root}")

    prediction_dataset_ids = {}
    prediction_folder_options = []
    for metadata in sorted(predictions_root.rglob("dataset.json")):
        path = metadata.parent
        matching_dataset_ids = [
            dataset_id
            for dataset_id in dataset_ids
            if path.name == dataset_id or path.name.startswith(f"{dataset_id}_")
        ]
        if path.name == "Dataset008_Internal_Holdout_CE_NC":
            matching_dataset_ids = [
                dataset_id for dataset_id in dataset_ids
                if dataset_id == "Dataset008_Internal_Cohort_CE_NC"
            ]
        if not matching_dataset_ids or not any(path.glob("*.nii.gz")):
            continue
        option_value = str(path)
        prediction_dataset_ids[option_value] = max(matching_dataset_ids, key=len)
        prediction_folder_options.append((str(path.relative_to(predictions_root)), option_value))

    if not prediction_folder_options:
        raise FileNotFoundError(f"No prediction folders found under {predictions_root}")

    default_prediction_folder = next(
        (
            option_value
            for _, option_value in prediction_folder_options
            if prediction_dataset_ids[option_value] == default_dataset_id
        ),
        prediction_folder_options[0][1],
    )

    dataset_selector = widgets.Dropdown(
        options=prediction_folder_options,
        value=default_prediction_folder,
        description="Dataset:",
        layout=widgets.Layout(width="60%"),
    )
    image_selector = widgets.Dropdown(
        options=[],
        description="Image ID:",
        layout=widgets.Layout(width="60%"),
    )
    comparison_output = widgets.Output()
    probability_output = widgets.Output()
    current_figures = []
    slice_links = []
    updating_image_options = False
    pairs_by_image_path = {}


    def refresh_image_options(change=None):
        """Populate the case list for the selected prediction folder."""
        nonlocal updating_image_options

        dataset_id = prediction_dataset_ids.get(
            dataset_selector.value, dataset_selector.value
        )
        dataset_root = data_root / dataset_id
        prediction_folder = Path(dataset_selector.value)
        pairs = sorted(
            _prediction_image_pairs(dataset_root, prediction_folder),
            key=lambda pair: (pair.case_id, pair.image_id),
        )
        if not pairs:
            raise FileNotFoundError(f"No image/label pairs found for {prediction_folder}")
        pairs_by_image_path.clear()
        pairs_by_image_path.update((str(pair.image_path), pair) for pair in pairs)
        updating_image_options = True
        try:
            current_image_path = image_selector.value
            image_selector.options = [
                (
                    pair.case_id if pair.case_id.endswith(("_CE", "_NC"))
                    else f"{pair.case_id} (contrast {pair.image_id[-4:]})",
                    str(pair.image_path),
                )
                for pair in pairs
            ]
            if current_image_path in pairs_by_image_path:
                image_selector.value = current_image_path
            elif default_image_id in {pair.case_id for pair in pairs}:
                image_selector.value = str(
                    next(
                        pair.image_path
                        for pair in pairs
                        if pair.case_id == default_image_id
                    )
                )
            else:
                image_selector.value = str(pairs[0].image_path)
        finally:
            updating_image_options = False
        if change is not None:
            display_selected_case()


    def prediction_directories(
        dataset_id: str, selected_directory: Path | None = None
    ) -> list[Path]:
        """Resolve the prediction folders for a dataset."""
        if selected_directory is not None:
            return [selected_directory]

        dataset_directory = predictions_root / dataset_id
        directories = [dataset_directory]
        if predictions_root.is_dir():
            directories.extend(
                sorted(
                    path
                    for path in predictions_root.iterdir()
                    if path.is_dir()
                    and path.name.startswith(f"{dataset_id}_")
                    and path != dataset_directory
                )
            )
        return directories


    def find_prediction_path(
        dataset_id: str,
        case_id: str,
        image_id: str,
        selected_directory: Path | None = None,
    ) -> Path:
        """Find the mask using either the image ID or the case ID."""
        candidates = [
            directory / filename
            for directory in prediction_directories(dataset_id, selected_directory)
            for filename in (
                f"{image_id}.nii.gz",
                f"{image_id}_prediction.nii.gz",
                f"{case_id}.nii.gz",
                f"{case_id}_prediction.nii.gz",
            )
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        checked = "\n".join(f"  - {path}" for path in candidates)
        raise FileNotFoundError(
            f"No prediction found for {dataset_id}/{image_id}. Checked:\n{checked}"
        )


    def find_probability_path(
        dataset_id: str, case_id: str, selected_directory: Path | None = None
    ) -> Path | None:
        """Find the optional saved probability map for the selected case."""
        for directory in prediction_directories(dataset_id, selected_directory):
            candidate = directory / f"{case_id}.npz"
            if candidate.is_file():
                return candidate
        return None


    def display_selected_case(change=None):
        """Draw synchronized ground-truth and prediction overlays."""
        if updating_image_options:
            return

        comparison_output.clear_output(wait=True)
        probability_output.clear_output(wait=True)
        for link in slice_links:
            link.unlink()
        slice_links.clear()
        for figure in current_figures:
            plt.close(figure)
        current_figures.clear()

        pair = pairs_by_image_path[image_selector.value]
        image_path = pair.image_path
        selected_value = dataset_selector.value
        dataset_id = prediction_dataset_ids.get(selected_value, selected_value)
        selected_prediction_directory = (
            Path(selected_value) if selected_value in prediction_dataset_ids else None
        )
        prediction_metadata_directory = (
            selected_prediction_directory or predictions_root / dataset_id
        )
        image_id = pair.image_id
        case_id = pair.case_id
        ground_truth_path = pair.label_path
        prediction_path = find_prediction_path(
            dataset_id, case_id, image_id, selected_prediction_directory
        )
        dataset_metadata = json.loads(
            (prediction_metadata_directory / "dataset.json").read_text()
        )
        class_labels = {
            int(label_id): label_name
            for label_name, label_id in dataset_metadata["labels"].items()
        }

        with comparison_output:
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
            current_figures.extend([ground_truth_figure, prediction_figure])
            slice_links.append(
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
                                widgets.HTML("<b>Prediction</b>"),
                                prediction_slider,
                                prediction_figure.canvas,
                            ],
                            layout=widgets.Layout(width="50%"),
                        ),
                    ],
                    layout=widgets.Layout(width="100%"),
                )
            )

        with probability_output:
            probability_path = find_probability_path(
                dataset_id, case_id, selected_prediction_directory
            )
            if probability_path is None:
                display(
                    widgets.HTML(
                        "No probability file found. Run inference with "
                        "<code>--save_probabilities</code> to enable the heatmap."
                    )
                )
            else:
                (
                    probability_figure,
                    probability_slider,
                    probability_class_selector,
                ) = visualise_probability_overlay(
                    image_path,
                    ground_truth_path,
                    probability_path,
                    class_labels,
                    axis=axis,
                    initial_slice=initial_slice,
                    show=False,
                )
                current_figures.append(probability_figure)
                display(
                    widgets.VBox(
                        [
                            widgets.HTML(
                                "<b>Class probability heatmap "
                                "(cyan outline: ground truth)</b>"
                            ),
                            probability_class_selector,
                            probability_slider,
                            probability_figure.canvas,
                        ]
                    )
                )

    dataset_selector.observe(refresh_image_options, names="value")
    image_selector.observe(display_selected_case, names="value")
    display(widgets.VBox([dataset_selector, image_selector, comparison_output]))
    display(
        widgets.VBox(
            [
                widgets.HTML("<h3>Probability prediction view</h3>"),
                probability_output,
            ]
        )
    )
    refresh_image_options()
    display_selected_case()
