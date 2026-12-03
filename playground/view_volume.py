# %% [markdown]
# # SegRap volume viewer
#
# In VS Code, click **Run Cell** above a code cell to open the Jupyter Interactive
# Window. Select the SegRap2025 Python environment as the kernel.
# Run the setup cell, then run the one viewer cell you want.

# %%
import os
import sys
from pathlib import Path

from IPython import get_ipython

shell = get_ipython()
if shell is None or getattr(shell, "kernel", None) is None:
    raise RuntimeError(
        "Open the file in VS Code and click Run Cell above this cell. "
        "Select a Jupyter kernel in the Interactive Window. "
        "The Python terminal REPL cannot display these widgets."
    )

# VS Code can start the kernel in the repo root, playground/, or the home directory.
working_dir = Path.cwd()
for candidate in (working_dir, *working_dir.parents):
    if (candidate / "playground/view_volume.py").is_file():
        if str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
        break
else:
    raise FileNotFoundError("Open the SegRap repo folder in VS Code before running the viewer.")

shell.run_line_magic("matplotlib", "widget")
raw = Path(os.environ["nnUNet_raw"])
predictions = Path(os.environ.get("nnUNet_predictions", raw.parent / "predictions"))
results = Path(os.environ["nnUNet_results"])
default_dataset = "Dataset008_Internal_Cohort_CE_NC"
default_trainer = "nnUNetTrainer_250epochs_NoMirroring__nnUNetResEncUNetMPlans__3d_fullres"

# %% [markdown]
# ## Unlabeled pilot
# Browse the five Dataset009 CTs with their predicted CTV contours.

# %%
from playground.volume_viewers.unlabeled import show_unlabeled_predictions

show_unlabeled_predictions(
    raw / "Dataset009_Supplementary_Unlabeled/imagesTs",
    predictions / "Dataset009_Supplementary_Unlabeled_pilot5",
)

# %% [markdown]
# ## Voxtell predictions
# Compare Voxtell segmentations with the matching source images and labels.

# %%
from playground.volume_viewers.voxtell import show_voxtell_predictions

show_voxtell_predictions(raw, predictions / "voxtell")

# %% [markdown]
# ## Test predictions
# Compare ground truth and predictions side by side. When a probability file
# exists for the case, this viewer also shows a class-probability heatmap.

# %%
from playground.volume_viewers.test_predictions import show_test_predictions

show_test_predictions(raw, predictions, default_dataset, "volume_0026")

# %% [markdown]
# ## Cross-validation predictions
# Pick a trainer, fold, and case to compare its saved validation mask with
# the manual label.

# %%
from playground.volume_viewers.fold_validation import show_fold_validation

show_fold_validation(raw, results, default_dataset, default_trainer)

# %% [markdown]
# ## Manual masks
# Browse CTs and ground-truth masks by dataset and training or testing split.

# %%
from playground.volume_viewers.ground_truth import show_ground_truth

show_ground_truth(raw, default_dataset)
