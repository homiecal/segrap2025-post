"""Load and interactively inspect a 3D NIfTI image and optional segmentation."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path

import ipywidgets as widgets
import nibabel as nib
import numpy as np
from IPython import get_ipython
from IPython.display import display
from matplotlib import pyplot as plt
from matplotlib.contour import QuadContourSet
from matplotlib.patches import Patch

AXES = {"x": 0, "y": 1, "z": 2}


def load_volume(path: str | Path) -> np.ndarray:
    """Load a 3D NIfTI volume from ``path``."""
    volume, _ = _load_volume(path)
    return volume


def _load_volume(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    nifti = nib.load(str(path))
    volume = np.asanyarray(nifti.dataobj)
    if volume.ndim != 3:
        raise ValueError(f"Expected a 3D NIfTI volume at {path}, got shape {volume.shape}")
    return volume, np.asarray(nifti.affine)


def visualise_volume(
    image_path: str | Path,
    mask_path: str | Path | None = None,
    *,
    axis: str = "z",
    initial_slice: int = 0,
    label_names: Mapping[int, str] | None = None,
    show: bool = True,
) -> tuple[plt.Figure, widgets.IntSlider]:
    """Display a 3D image with an optional segmentation overlay and slice slider.

    Slice indices refer to voxel axes (x, y, z), not physical coordinates.
    Set ``show=False`` when composing the figure into a larger widget layout.
    """
    if axis not in AXES:
        raise ValueError(f"axis must be one of {tuple(AXES)}, got {axis!r}")

    image, image_affine = _load_volume(image_path)
    if mask_path is None:
        mask = None
    else:
        mask, mask_affine = _load_volume(mask_path)
    if mask is not None and mask.shape != image.shape:
        raise ValueError(
            f"Image and mask shapes must match, got {image.shape} and {mask.shape}"
        )
    if mask is not None and not np.allclose(image_affine, mask_affine):
        raise ValueError("Image and mask NIfTI affines must match for an aligned overlay")

    axis_index = AXES[axis]
    slice_count = image.shape[axis_index]
    if not 0 <= initial_slice < slice_count:
        raise ValueError(
            f"initial_slice must be between 0 and {slice_count - 1}, "
            f"got {initial_slice}"
        )

    image_slices = np.moveaxis(image, axis_index, -1)
    mask_slices = np.moveaxis(mask, axis_index, -1) if mask is not None else None
    label_ids = (
        np.unique(mask[mask != 0])
        if mask is not None
        else np.empty(0, dtype=np.int32)
    )
    colors = _label_colors(label_ids, label_names)

    with plt.ioff():
        figure, axes = plt.subplots()
    figure.subplots_adjust(bottom=0.2, right=0.8)
    image_plot = axes.imshow(image_slices[..., initial_slice], cmap="gray")
    contours: list[QuadContourSet] = []
    if mask_slices is not None:
        contours = _draw_mask_contours(
            axes,
            mask_slices[..., initial_slice],
            label_ids,
            colors,
        )

        if len(label_ids):
            axes.legend(
                handles=[
                    Patch(
                        color=color,
                        label=(
                            f"{label_id}: {label_names[label_id]}"
                            if label_names and label_id in label_names
                            else str(label_id)
                        ),
                    )
                    for label_id, color in zip(label_ids, colors)
                ],
                title="Class",
                loc="upper left",
                bbox_to_anchor=(1.02, 1),
            )

    title = axes.set_title(_slice_title(axis, initial_slice, slice_count))
    axes.set_axis_off()
    slider = widgets.IntSlider(
        min=0,
        max=slice_count - 1,
        value=initial_slice,
        description=f"{axis.upper()} slice",
        continuous_update=True,
    )

    def update_slice(change: dict[str, object]) -> None:
        slice_index = int(change["new"])
        image_plot.set_data(image_slices[..., slice_index])
        if mask_slices is not None:
            for contour in contours:
                contour.remove()
            contours[:] = _draw_mask_contours(
                axes,
                mask_slices[..., slice_index],
                label_ids,
                colors,
            )
        title.set_text(_slice_title(axis, slice_index, slice_count))
        figure.canvas.draw_idle()

    slider.observe(update_slice, names="value")
    if show:
        ipython = get_ipython()
        if ipython is None:
            plt.show()
        else:
            display(widgets.VBox([slider, figure.canvas]))
    return figure, slider


def visualise_probability_overlay(
    image_path: str | Path,
    ground_truth_path: str | Path,
    probabilities_path: str | Path,
    class_labels: Mapping[int, str],
    *,
    axis: str = "z",
    initial_slice: int = 0,
    show: bool = True,
) -> tuple[plt.Figure, widgets.IntSlider, widgets.Dropdown]:
    """Display class probabilities over an image with the selected ground-truth contour.

    nnU-Net's SimpleITK exporter stores probabilities in ``(class, z, y, x)``
    order; this function converts them to the ``(x, y, z)`` order used by nibabel.
    """
    if axis not in AXES:
        raise ValueError(f"axis must be one of {tuple(AXES)}, got {axis!r}")

    image, image_affine = _load_volume(image_path)
    ground_truth, ground_truth_affine = _load_volume(ground_truth_path)
    if ground_truth.shape != image.shape:
        raise ValueError(
            f"Image and ground-truth shapes must match, got {image.shape} "
            f"and {ground_truth.shape}"
        )
    if not np.allclose(image_affine, ground_truth_affine):
        raise ValueError("Image and ground-truth NIfTI affines must match")

    with np.load(probabilities_path) as archive:
        if "probabilities" not in archive.files:
            raise ValueError(f"No 'probabilities' array found in {probabilities_path}")
        probabilities = archive["probabilities"]

    if probabilities.ndim != 4:
        raise ValueError(
            "Expected probabilities with shape (class, z, y, x), "
            f"got {probabilities.shape}"
        )
    if probabilities.shape[1:] != image.shape[::-1]:
        raise ValueError(
            "Probability volume shape does not match the image after converting "
            f"from (z, y, x): got {probabilities.shape[1:]} and expected "
            f"{image.shape[::-1]}"
        )

    ordered_labels = sorted(class_labels.items())
    if [label_id for label_id, _ in ordered_labels] != list(
        range(probabilities.shape[0])
    ):
        raise ValueError(
            "Class labels must map each probability channel to a consecutive "
            f"label ID starting at 0; got {[label_id for label_id, _ in ordered_labels]}"
        )

    axis_index = AXES[axis]
    slice_count = image.shape[axis_index]
    if not 0 <= initial_slice < slice_count:
        raise ValueError(
            f"initial_slice must be between 0 and {slice_count - 1}, "
            f"got {initial_slice}"
        )

    image_slices = np.moveaxis(image, axis_index, -1)
    ground_truth_slices = np.moveaxis(ground_truth, axis_index, -1)
    probabilities_xyz = probabilities.transpose(0, 3, 2, 1)
    probability_slices = [
        np.moveaxis(probabilities_xyz[channel], axis_index, -1)
        for channel in range(probabilities.shape[0])
    ]

    with plt.ioff():
        figure, axes = plt.subplots()
    figure.subplots_adjust(bottom=0.2, right=0.85)
    axes.imshow(image_slices[..., initial_slice], cmap="gray")
    selected_label_id = next(
        (label_id for label_id, _ in ordered_labels if label_id != 0),
        0,
    )
    probability_plot = axes.imshow(
        probability_slices[selected_label_id][..., initial_slice],
        cmap="magma",
        vmin=0,
        vmax=1,
        alpha=0.65,
    )
    figure.colorbar(
        probability_plot,
        ax=axes,
        fraction=0.046,
        pad=0.04,
        label="Predicted probability",
    )

    contours = _draw_mask_contours(
        axes,
        (ground_truth_slices[..., initial_slice] == selected_label_id).astype(
            np.uint8
        ),
        np.array([1]),
        np.array([[0, 1, 1, 1]]),
    )
    title = axes.set_title("")
    axes.set_axis_off()
    _set_probability_title(
        title,
        axis,
        initial_slice,
        slice_count,
        selected_label_id,
        class_labels[selected_label_id],
    )

    slice_slider = widgets.IntSlider(
        min=0,
        max=slice_count - 1,
        value=initial_slice,
        description=f"{axis.upper()} slice",
        continuous_update=True,
    )
    class_selector = widgets.Dropdown(
        options=[
            (f"{label_id}: {label_name}", label_id)
            for label_id, label_name in ordered_labels
        ],
        value=selected_label_id,
        description="Class:",
        layout=widgets.Layout(width="60%"),
    )

    def update_slice(change: dict[str, object]) -> None:
        slice_index = int(change["new"])
        image_plot = axes.images[0]
        image_plot.set_data(image_slices[..., slice_index])
        probability_plot.set_data(
            probability_slices[class_selector.value][..., slice_index]
        )
        for contour in contours:
            contour.remove()
        contours[:] = _draw_mask_contours(
            axes,
            (ground_truth_slices[..., slice_index] == class_selector.value).astype(
                np.uint8
            ),
            np.array([1]),
            np.array([[0, 1, 1, 1]]),
        )
        _set_probability_title(
            title,
            axis,
            slice_index,
            slice_count,
            class_selector.value,
            class_labels[class_selector.value],
        )
        figure.canvas.draw_idle()

    def update_class(change: dict[str, object]) -> None:
        label_id = int(change["new"])
        probability_plot.set_data(probability_slices[label_id][..., slice_slider.value])
        for contour in contours:
            contour.remove()
        contours[:] = _draw_mask_contours(
            axes,
            (
                ground_truth_slices[..., slice_slider.value] == label_id
            ).astype(np.uint8),
            np.array([1]),
            np.array([[0, 1, 1, 1]]),
        )
        _set_probability_title(
            title,
            axis,
            slice_slider.value,
            slice_count,
            label_id,
            class_labels[label_id],
        )
        figure.canvas.draw_idle()

    slice_slider.observe(update_slice, names="value")
    class_selector.observe(update_class, names="value")

    if show:
        ipython = get_ipython()
        controls = widgets.VBox([class_selector, slice_slider])
        if ipython is None:
            plt.show()
        else:
            display(widgets.VBox([controls, figure.canvas]))
    return figure, slice_slider, class_selector


def _set_probability_title(
    title: plt.Text,
    axis: str,
    slice_index: int,
    slice_count: int,
    label_id: int,
    label_name: str,
) -> None:
    title.set_text(
        f"Class {label_id}: {label_name} probability + GT contour — "
        f"{_slice_title(axis, slice_index, slice_count)}"
    )


def _draw_mask_contours(
    axes: plt.Axes,
    mask_slice: np.ndarray,
    label_ids: np.ndarray,
    colors: np.ndarray,
) -> list[QuadContourSet]:
    contour_sets = []
    if min(mask_slice.shape) < 2:
        return contour_sets

    for label_id, color in zip(label_ids, colors):
        label_slice = mask_slice == label_id
        if np.any(label_slice):
            contour_sets.append(
                axes.contour(
                    label_slice.astype(np.uint8),
                    levels=[0.5],
                    colors=[color],
                    linewidths=1.5,
                )
            )
    return contour_sets


def _label_colors(
    label_ids: np.ndarray,
    label_names: Mapping[int, str] | None,
) -> np.ndarray:
    groups: dict[int, tuple[str, str]] = {}
    for label_id in label_ids:
        name = label_names.get(int(label_id), "") if label_names else ""
        if name[:2].upper() in {"L_", "R_"}:
            groups[int(label_id)] = (name[2:], name[0].upper())
        else:
            groups[int(label_id)] = (f"label-{label_id}", "")

    group_ids = {
        group_name: index
        for index, group_name in enumerate(
            sorted({group_name for group_name, _ in groups.values()})
        )
    }
    color_indices = [
        group_ids[group_name] * 2 + (side == "L")
        for group_name, side in groups.values()
    ]
    return plt.get_cmap("tab20")(np.asarray(color_indices) % 20)


def _slice_title(axis: str, index: int, count: int) -> str:
    return f"{axis.upper()} slice {index + 1} / {count}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Path to a 3D NIfTI image")
    parser.add_argument("--mask", type=Path, help="Optional path to a segmentation NIfTI")
    parser.add_argument("--axis", choices=AXES, default="z", help="Voxel axis to browse")
    parser.add_argument(
        "--slice",
        dest="initial_slice",
        type=int,
        default=0,
        help="Initial zero-based slice index",
    )
    args = parser.parse_args()
    visualise_volume(
        args.image,
        args.mask,
        axis=args.axis,
        initial_slice=args.initial_slice,
    )


if __name__ == "__main__":
    main()
