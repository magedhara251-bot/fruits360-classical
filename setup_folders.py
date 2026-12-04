"""Create the separate, labeled folders for new training images and phone holdout."""
import json

from config import ARTIFACTS, NEW_IMAGES, PHONE_HOLDOUT


def setup():
    """Create empty per-class folders; never create or fabricate user photographs."""
    classes = json.loads((ARTIFACTS / "class_list.json").read_text())
    for root in (NEW_IMAGES, PHONE_HOLDOUT):
        for label in classes:
            folder = root / label; folder.mkdir(parents=True, exist_ok=True)
            (folder / ".gitkeep").touch(exist_ok=True)
    print(f"Prepared {len(classes)} class folders in each of:\n{NEW_IMAGES}\n{PHONE_HOLDOUT}")


if __name__ == "__main__":
    setup()
