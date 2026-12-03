"""Browse Voxtell segmentations alongside their source images and labels."""

import json
from pathlib import Path

import ipywidgets as widgets
from IPython.display import display
from matplotlib import pyplot as plt

from playground.visualise import visualise_volume


def _prediction_label(image_id, prediction_path):
    name = prediction_path.name.removeprefix(f"{image_id}_").removesuffix(".nii.gz")
    label = " ".join(name.replace("_", " ").split())
    return label[:1].upper() + label[1:]


def _discover_prediction_cases(data_root, predictions_root, prediction_suffix):
    """Find prediction masks paired with source images by their filename prefix."""
    mask_pattern = (
        f"*{prediction_suffix}.nii.gz" if prediction_suffix is not None else "*.nii.gz"
    )
    dataset_cases = {}

    for dataset_directory in sorted(predictions_root.iterdir()):
        if not dataset_directory.is_dir():
            continue
        cases = []
        for split_name in ("imagesTr", "imagesTs"):
            split_directory = dataset_directory / split_name
            source_images = sorted(
                (data_root / dataset_directory.name / split_name).glob("*.nii.gz"),
                key=lambda path: len(path.name),
                reverse=True,
            )
            for prediction_path in sorted(split_directory.glob(mask_pattern)):
                image_path = next(
                    (
                        image
                        for image in source_images
                        if prediction_path.name.startswith(
                            f"{image.name.removesuffix('.nii.gz')}_"
                        )
                    ),
                    None,
                )
                if image_path is None:
                    continue
                image_id = image_path.name.removesuffix(".nii.gz")
                cases.append((split_name, image_id, image_path, prediction_path))
        if cases:
            dataset_cases[dataset_directory.name] = cases

    return dataset_cases


def show_voxtell_predictions(
    data_root,
    predictions_root,
    *,
    prediction_suffix=None,
    axis="z",
    initial_slice=0,
):
    """Browse paired Voxtell masks, optionally filtering by filename suffix."""
    data_root = Path(data_root)
    predictions_root = Path(predictions_root)
    dataset_cases = _discover_prediction_cases(
        data_root, predictions_root, prediction_suffix
    )

    if not dataset_cases:
        raise FileNotFoundError(
            f"No Voxtell masks paired with source images found under {predictions_root}"
        )

    dataset_selector = widgets.Dropdown(
        options=sorted(dataset_cases),
        description="Dataset:",
        layout=widgets.Layout(width="60%"),
    )
    case_selector = widgets.Dropdown(
        options=[],
        description="Prediction:",
        layout=widgets.Layout(width="60%"),
    )
    output = widgets.Output()
    current_figures = []
    slice_links = []
    updating_cases = False


    def display_case(change=None):
        """Show the selected Voxtell mask beside its ground truth."""
        if updating_cases:
            return

        output.clear_output(wait=True)
        for link in slice_links:
            link.unlink()
        slice_links.clear()
        for figure in current_figures:
            plt.close(figure)
        current_figures.clear()

        split_name, image_id, image_path, prediction_path = next(
            case
            for case in dataset_cases[dataset_selector.value]
            if case[3] == Path(case_selector.value)
        )
        case_id = image_id[:-5] if len(image_id) > 5 and image_id[-5] == "_" else image_id
        split_suffix = split_name.removeprefix("images")
        dataset_root = data_root / dataset_selector.value
        ground_truth_path = (
            dataset_root / f"labels{split_suffix}" / f"{case_id}.nii.gz"
        )
        if not ground_truth_path.is_file():
            ground_truth_path = None

        class_labels = {}
        metadata_path = dataset_root / "dataset.json"
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text())
            class_labels = {
                int(label_id): label_name
                for label_name, label_id in metadata.get("labels", {}).items()
            }

        panels = []
        sliders = []
        panel_count = 1 + int(ground_truth_path is not None)
        panel_width = f"{100 / panel_count}%"

        with output:
            if ground_truth_path is not None:
                ground_truth_figure, ground_truth_slider = visualise_volume(
                    image_path,
                    ground_truth_path,
                    label_names=class_labels,
                    axis=axis,
                    initial_slice=initial_slice,
                    show=False,
                )
                current_figures.append(ground_truth_figure)
                sliders.append(ground_truth_slider)
                panels.append(
                    widgets.VBox(
                        [
                            widgets.HTML("<b>Ground truth</b>"),
                            ground_truth_slider,
                            ground_truth_figure.canvas,
                        ],
                        layout=widgets.Layout(width=panel_width),
                    )
                )
            prediction_figure, prediction_slider = visualise_volume(
                image_path,
                prediction_path,
                axis=axis,
                initial_slice=initial_slice,
                show=False,
            )
            current_figures.append(prediction_figure)
            prediction_label = _prediction_label(image_id, prediction_path)
            sliders.append(prediction_slider)
            panels.append(
                widgets.VBox(
                    [
                        widgets.HTML(
                            f"<b>Voxtell prediction: "
                            f"{prediction_label}</b>"
                        ),
                        prediction_slider,
                        prediction_figure.canvas,
                    ],
                    layout=widgets.Layout(width=panel_width),
                )
            )
            if sliders[:-1]:
                slice_links.append(
                    widgets.jslink((sliders[0], "value"), (prediction_slider, "value"))
                )
            display(widgets.HBox(panels, layout=widgets.Layout(width="100%")))


    def refresh_cases(change=None):
        """List the Voxtell outputs for the selected dataset."""
        nonlocal updating_cases

        current_case = case_selector.value
        cases = dataset_cases[dataset_selector.value]
        updating_cases = True
        try:
            case_selector.options = [
                (
                    f"{split_name.removeprefix('images')}: {image_id} - "
                    f"{_prediction_label(image_id, prediction_path)}",
                    str(prediction_path),
                )
                for split_name, image_id, _, prediction_path in cases
            ]
            available_cases = {str(case[3]) for case in cases}
            case_selector.value = (
                current_case
                if current_case in available_cases
                else str(cases[0][3])
            )
        finally:
            updating_cases = False
        display_case()


    dataset_selector.observe(refresh_cases, names="value")
    case_selector.observe(display_case, names="value")
    display(widgets.VBox([dataset_selector, case_selector, output]))
    refresh_cases()
    return dataset_selector, case_selector
