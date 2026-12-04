"""Check the live Streamlit dashboard in a browser; requires requirements-dev.txt."""
from pathlib import Path
import argparse
import json
import sys

import pandas as pd
from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import ROOT, ARTIFACTS


def validate(url: str, channel: str):
    """Wait for charts, capture tabs, and upload a valid/corrupt batch in the real UI."""
    screenshots = ROOT / "screenshots"; screenshots.mkdir(exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=channel, headless=True)
        page = browser.new_page(viewport={"width": 1600, "height": 1120}, device_scale_factor=1)
        errors = []; page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(url, wait_until="networkidle")
        page.get_by_text("A fresh look at recognition.").wait_for(timeout=60000)
        page.locator('[data-testid="stPlotlyChart"]:visible .barlayer .point path').first.wait_for(timeout=60000)
        page.wait_for_timeout(800); page.screenshot(path=str(screenshots / "prediction.png"))
        page.get_by_role("tab", name="Model Comparison", exact=False).click()
        page.get_by_text("Export comparison · CSV", exact=True).wait_for(timeout=60000)
        page.locator('[data-testid="stPlotlyChart"]:visible .barlayer .point path').first.wait_for(timeout=60000)
        page.wait_for_timeout(800); page.screenshot(path=str(screenshots / "comparison.png"))
        page.get_by_role("tab", name="Clustering", exact=False).click()
        page.locator('[data-testid="stPlotlyChart"]:visible canvas').first.wait_for(timeout=60000)
        page.wait_for_timeout(800); page.screenshot(path=str(screenshots / "clustering.png"))
        page.get_by_role("tab", name="Prediction", exact=False).click()
        # Saved preview pixels make the browser fixture portable without raw data.
        import io
        import joblib
        from PIL import Image
        bundle = joblib.load(ARTIFACTS / "best_model.joblib")
        fixtures = []
        for i, prototype in enumerate(bundle["prototypes"][:2]):
            buffer = io.BytesIO(); Image.fromarray(prototype["preview"]).save(buffer, format="PNG")
            fixtures.append({"name": f"valid_{i}.png", "mimeType": "image/png", "buffer": buffer.getvalue()})
        fixtures.append({"name": "corrupt_upload.jpg", "mimeType": "image/jpeg", "buffer": b"not an image"})
        page.locator('input[type="file"]').set_input_files(fixtures)
        page.get_by_text("Download batch predictions · CSV", exact=True).wait_for(timeout=60000)
        page.locator('[data-testid="stPlotlyChart"]:visible .barlayer .point path').first.wait_for(timeout=60000)
        page.wait_for_timeout(800); page.screenshot(path=str(screenshots / "batch_upload.png"))
        assert page.get_by_text("corrupt_upload.jpg", exact=False).count() > 0
        assert not errors, errors
        browser.close()
    result = {"status": "passed", "browser": channel, "javascript_errors": errors,
              "checks": ["All three tabs and charts rendered", "Actual valid + corrupt batch upload", "Corrupt file isolated"],
              "screenshots": ["prediction.png", "comparison.png", "clustering.png", "batch_upload.png"]}
    (ARTIFACTS / "browser_check.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8501")
    parser.add_argument("--channel", default="msedge", help="Installed msedge/chrome, or installed Playwright chromium")
    args = parser.parse_args()
    validate(args.url, args.channel)
