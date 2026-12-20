"""Class definitions shared by training, inference and the Streamlit app.

Pixel values in a mask PNG:
    0 = background (no defect)
    1 = scratch
    2 = scale
    3 = roll mark
    4 = edge crack

The 4 defect colours match the Jindal Stainless SPARK 2026 deck
(red scratch / green scale / blue roll mark / yellow edge crack).
"""

CLASS_NAMES = {
    0: "background",
    1: "scratch",
    2: "scale",
    3: "roll_mark",
    4: "edge_crack",
}

CLASS_LABELS = {
    0: "Background",
    1: "Scratch",
    2: "Scale",
    3: "Roll Mark",
    4: "Edge Crack",
}

DEFECT_CLASS_IDS = [1, 2, 3, 4]
NUM_CLASSES = 5
BACKGROUND_ID = 0

# RGB visualisation colours (also shown in the legend in the app / overlays)
CLASS_COLORS_RGB = {
    0: (0, 0, 0),
    1: (255, 42, 42),    # scratch - red
    2: (0, 230, 118),    # scale - green
    3: (0, 145, 234),    # roll mark - blue
    4: (255, 214, 0),    # edge crack - yellow
}

DEFAULT_TILE_SIZE = 256
DEFAULT_TILE_STRIDE = 256        # training tiles (non-overlapping)
DEFAULT_INFERENCE_STRIDE = 192   # overlap inference (256 tile => 64px overlap)

# Relative oversampling boost per defect class for rare-defect-aware sampling.
# Edge cracks / roll marks are the rarest in the Severstal-style data, so they
# get the largest weight. Tune these on the validation split only.
RARE_CLASS_BOOST = {1: 1.5, 2: 2.0, 3: 3.0, 4: 5.0}
DEFECT_TILE_BOOST = 3.0
