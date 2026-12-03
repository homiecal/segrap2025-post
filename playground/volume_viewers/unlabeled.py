"""Browse predictions over CTs for cases without manual labels."""

import json

import ipywidgets as widgets
import nibabel as nib
from IPython.display import display
from matplotlib import pyplot as plt

from playground.visualise import visualise_volume


def show_unlabeled_predictions(images, predictions):
    """Show a case dropdown and axial slice slider for saved segmentation masks."""
    cases = [
        path.name.removesuffix(".nii.gz")
        for path in sorted(predictions.glob("*.nii.gz"))
        if (images / f"{path.name.removesuffix('.nii.gz')}_0000.nii.gz").is_file()
    ]
    if not cases:
        raise FileNotFoundError(f"No paired CTs and predictions found in {predictions}")

    metadata = json.loads((predictions / "dataset.json").read_text())
    labels = {int(index): name for name, index in metadata["labels"].items()}
    selector = widgets.Dropdown(options=cases, description="Case")
    output = widgets.Output()
    current_figure = None

    def show_case(change=None):
        """Replace the overlay when a different case is selected."""
        nonlocal current_figure
        if current_figure is not None:
            plt.close(current_figure)
        case = selector.value
        image = images / f"{case}_0000.nii.gz"
        prediction = predictions / f"{case}.nii.gz"
        current_figure, slider = visualise_volume(
            image,
            prediction,
            initial_slice=nib.load(prediction).shape[2] // 2,
            label_names=labels,
            show=False,
        )
        with output:
            output.clear_output(wait=True)
            display(widgets.VBox([slider, current_figure.canvas]))

    selector.observe(show_case, names="value")
    display(widgets.VBox([selector, output]))
    show_case()
    return selector
