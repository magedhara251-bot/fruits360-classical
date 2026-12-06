"""The project settings live here; class selection never uses model scores."""
from pathlib import Path
import numpy as np

N_CLASSES = 50  # Change this single variable to change the project class count.
SEED = 42
TUNING_PER_CLASS = 150
FINAL_PER_CLASS = 400  # 0 means every available training image of the selected classes.
MIN_SOURCE_IMAGES = 300  # Ensure the final subset can be larger than the tuning subset.
ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
NEW_IMAGES = ROOT / "data" / "new_labeled"
PHONE_HOLDOUT = ROOT / "data" / "phone_holdout"
PROJECT_NAME = "Fruit Recognition System"
COURSE_NAME = "Pattern Recognition"
TEAM_NAMES = [
    "ساره ماجد اسحق",
    "ساندي أشرف فاروق",
    "ميرولا ميهاب ماهر",
    "ساره أميل علي",
    "حبيبة احمد طلعت",
]


def choose_classes(available: dict[str, int]) -> list[str]:
    """Include confusing variety families, then seeded sample from eligible classes."""
    eligible = sorted(c for c, count in available.items() if count >= MIN_SOURCE_IMAGES)
    if len(eligible) < N_CLASSES:
        raise ValueError(f"Need {N_CLASSES} classes with >={MIN_SOURCE_IMAGES} training images; found {len(eligible)}.")
    similar = []
    # Keep several deliberately similar labels; the rest broaden the experiment.
    for prefix, count in [("Apple ", 4), ("Pear ", 4), ("Cherry ", 3), ("Peach ", 3), ("Tomato ", 4)]:
        similar.extend([c for c in eligible if c.startswith(prefix)][:count])
    if N_CLASSES < len(similar):
        similar = similar[:N_CLASSES]
    remaining = [c for c in eligible if c not in similar]
    rng = np.random.default_rng(SEED)
    chosen = similar + rng.choice(remaining, N_CLASSES - len(similar), replace=False).tolist()
    return sorted(chosen)
