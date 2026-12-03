"""Browse manual training or testing masks overlaid on their source CTs."""

import json
from pathlib import Path

import ipywidgets as widgets
from IPython.display import display
from matplotlib import pyplot as plt

from playground.visualise import visualise_volume


def show_ground_truth(data_root, default_dataset_id, *, axis='z', initial_slice=0):
    """Browse manual training or testing masks overlaid on their source CTs."""
    def ground_truth_splits(dataset_id: str) -> list[tuple[str, Path, Path]]:
        """Find the dataset splits that have both images and manual labels."""
        dataset_root = data_root / dataset_id
        return [
            (split_name, dataset_root / f"images{split}", dataset_root / f"labels{split}")
            for split_name, split in (("Training", "Tr"), ("Testing", "Ts"))
            if (dataset_root / f"images{split}").is_dir()
            and (dataset_root / f"labels{split}").is_dir()
        ]


    ground_truth_dataset_ids = sorted(
        dataset_directory.name
        for dataset_directory in data_root.iterdir()
        if dataset_directory.is_dir()
        and ground_truth_splits(dataset_directory.name)
    )
    if not ground_truth_dataset_ids:
        raise FileNotFoundError(f"No labeled datasets found under {data_root}")

    default_ground_truth_dataset = (
        default_dataset_id
        if default_dataset_id in ground_truth_dataset_ids
        else ground_truth_dataset_ids[0]
    )
    ground_truth_dataset_selector = widgets.Dropdown(
        options=ground_truth_dataset_ids,
        value=default_ground_truth_dataset,
        description="Dataset:",
        layout=widgets.Layout(width="60%"),
    )
    ground_truth_split_selector = widgets.Dropdown(
        options=[],
        description="Split:",
        layout=widgets.Layout(width="40%"),
    )
    ground_truth_case_selector = widgets.Dropdown(
        options=[],
        description="Volume:",
        layout=widgets.Layout(width="40%"),
    )
    ground_truth_output = widgets.Output()
    ground_truth_figure = None
    ground_truth_case_ids = {}
    updating_ground_truth_selectors = False


    def display_ground_truth_case(change=None):
        """Draw the selected manual mask over its CT."""
        nonlocal ground_truth_figure

        if updating_ground_truth_selectors:
            return

        ground_truth_output.clear_output(wait=True)
        if ground_truth_figure is not None:
            plt.close(ground_truth_figure)
            ground_truth_figure = None

        image_path = Path(ground_truth_case_selector.value)
        case_id = ground_truth_case_ids[str(image_path)]
        split_name, _, labels_directory = next(
            split
            for split in ground_truth_splits(ground_truth_dataset_selector.value)
            if split[0] == ground_truth_split_selector.value
        )
        ground_truth_path = labels_directory / f"{case_id}.nii.gz"
        if not ground_truth_path.is_file():
            raise FileNotFoundError(
                f"No ground-truth label found for {case_id} in {labels_directory}"
            )

        dataset_root = data_root / ground_truth_dataset_selector.value
        dataset_metadata_path = dataset_root / "dataset.json"
        class_labels = {}
        if dataset_metadata_path.is_file():
            dataset_metadata = json.loads(dataset_metadata_path.read_text())
            class_labels = {
                int(label_id): label_name
                for label_name, label_id in dataset_metadata["labels"].items()
            }

        with ground_truth_output:
            ground_truth_figure, slice_slider = visualise_volume(
                image_path,
                ground_truth_path,
                label_names=class_labels,
                axis=axis,
                initial_slice=initial_slice,
                show=False,
            )
            display(
                widgets.VBox(
                    [
                        widgets.HTML(
                            f"<b>{ground_truth_dataset_selector.value} / "
                            f"{split_name} / {case_id}</b>"
                        ),
                        slice_slider,
                        ground_truth_figure.canvas,
                    ]
                )
            )


    def refresh_ground_truth_cases(change=None):
        """Populate the case list for the selected dataset split."""
        nonlocal updating_ground_truth_selectors

        if updating_ground_truth_selectors:
            return
        split = next(
            split
            for split in ground_truth_splits(ground_truth_dataset_selector.value)
            if split[0] == ground_truth_split_selector.value
        )
        _, images_directory, labels_directory = split
        image_options = []
        ground_truth_case_ids.clear()
        for label_path in sorted(labels_directory.glob("*.nii.gz")):
            case_id = label_path.name.removesuffix(".nii.gz")
            image_paths = sorted(images_directory.glob(f"{case_id}_*.nii.gz"))
            if not image_paths:
                unchanneled_image = images_directory / f"{case_id}.nii.gz"
                if unchanneled_image.is_file():
                    image_paths = [unchanneled_image]
            if not image_paths:
                raise FileNotFoundError(
                    f"No image found for ground-truth case {case_id} in "
                    f"{images_directory}"
                )
            for image_path in image_paths:
                image_value = str(image_path)
                image_options.append((f"{case_id} ({image_path.name})", image_value))
                ground_truth_case_ids[image_value] = case_id
        if not image_options:
            raise FileNotFoundError(f"No ground-truth volumes found in {labels_directory}")

        current_image = ground_truth_case_selector.value
        available_images = {image_path for _, image_path in image_options}
        updating_ground_truth_selectors = True
        try:
            ground_truth_case_selector.options = image_options
            ground_truth_case_selector.value = (
                current_image
                if current_image in available_images
                else image_options[0][1]
            )
        finally:
            updating_ground_truth_selectors = False
        display_ground_truth_case()


    def refresh_ground_truth_splits(change=None):
        """Populate the split list for the selected dataset."""
        nonlocal updating_ground_truth_selectors

        splits = ground_truth_splits(ground_truth_dataset_selector.value)
        if not splits:
            raise FileNotFoundError(
                f"No labeled training or testing split found for "
                f"{ground_truth_dataset_selector.value}"
            )

        current_split = ground_truth_split_selector.value
        available_splits = {split_name for split_name, _, _ in splits}
        updating_ground_truth_selectors = True
        try:
            ground_truth_split_selector.options = [
                split_name for split_name, _, _ in splits
            ]
            ground_truth_split_selector.value = (
                current_split
                if current_split in available_splits
                else splits[0][0]
            )
        finally:
            updating_ground_truth_selectors = False
        refresh_ground_truth_cases()


    ground_truth_dataset_selector.observe(refresh_ground_truth_splits, names="value")
    ground_truth_split_selector.observe(refresh_ground_truth_cases, names="value")
    ground_truth_case_selector.observe(display_ground_truth_case, names="value")
    display(
        widgets.VBox(
            [
                widgets.HTML("<h3>Ground-truth viewer (independent)</h3>"),
                widgets.HBox(
                    [ground_truth_dataset_selector, ground_truth_split_selector]
                ),
                ground_truth_case_selector,
                ground_truth_output,
            ]
        )
    )
    refresh_ground_truth_splits()
