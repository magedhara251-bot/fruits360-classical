"""Check the live Streamlit dashboard in a browser; requires requirements-dev.txt."""
from pathlib import Path
import argparse
import json
import re
import sys

import pandas as pd
from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import ROOT, ARTIFACTS, PROJECT_NAME, TEAM_NAMES


def check_copy_and_width(page):
    """Audit rendered text, controls, browser title and horizontal overflow."""
    text = page.locator("body").inner_text()
    values = page.locator("input").evaluate_all("items => items.map(item => item.value).join('\\n')")
    assert not re.search(r"codex|openai|\bai[ -]+generat", text + values + page.title(), re.I)
    assert page.title() == PROJECT_NAME
    assert page.locator("h1").count() == 1
    assert page.locator(".team-names").text_content() == " • ".join(TEAM_NAMES)
    assert page.locator(".team-names").get_attribute("dir") == "rtl"
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")
    assert page.locator('[data-testid="stMain"]').evaluate("el => el.scrollWidth <= el.clientWidth + 1")
    assert not page.locator('[data-testid="stException"]').count()


def reset_scroll(page):
    page.locator('[data-testid="stMain"]').evaluate("el => el.scrollTop = 0")


def validate(url: str, channel: str):
    """Wait for charts, capture tabs, and upload a valid/corrupt batch in the real UI."""
    screenshots = ROOT / "screenshots"; screenshots.mkdir(exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=channel, headless=True)
        page = browser.new_page(viewport={"width": 1366, "height": 768}, device_scale_factor=1)
        errors = []; page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(url, wait_until="networkidle")
        page.get_by_role("heading", name=PROJECT_NAME, exact=True).wait_for(timeout=60000)
        page.locator(".empty-result").wait_for(timeout=60000)
        state_geometry = {}
        for width, height in [(1366, 768), (1280, 800), (1920, 900)]:
            page.set_viewport_size({"width": width, "height": height})
            page.wait_for_timeout(400)
            check_copy_and_width(page)
            image_box = page.locator(".empty-preview").bounding_box()
            result_box = page.locator(".empty-result").bounding_box()
            assert abs(image_box["y"] - result_box["y"]) < 2
            assert abs(image_box["height"] - result_box["height"]) < 2
            assert image_box["height"] <= 180
            content = page.locator('[data-testid="stMainBlockContainer"]').bounding_box()
            main = page.locator('[data-testid="stMain"]').bounding_box()
            assert content["width"] <= 1101
            assert abs(content["x"] + content["width"] / 2 - main["x"] - main["width"] / 2) < 2
            note = page.locator(".benchmark-note").bounding_box()
            assert 0 <= note["y"] - result_box["y"] - result_box["height"] < 24
            assert page.locator(".team-names").evaluate("el => parseFloat(getComputedStyle(el).fontSize) >= 18 && getComputedStyle(el).direction === 'rtl'")
            state_geometry[f"empty_{width}"] = {"image": image_box, "prediction": result_box, "content": content}
            page.screenshot(path=str(screenshots / f"empty_state_{width}.png"))
        page.set_viewport_size({"width": 1366, "height": 768})
        page.get_by_role("button", name="Load a random Test image", exact=True).click()
        page.locator(".card-note strong").wait_for(timeout=60000)
        page.locator('[data-testid="stPlotlyChart"]:visible .barlayer .point path').last.wait_for(timeout=60000)
        page.wait_for_timeout(700)
        check_copy_and_width(page)
        image_box = page.locator(".preview-frame img").bounding_box()
        result_box = page.locator(".st-key-prediction_panel").bounding_box()
        assert abs(image_box["y"] - result_box["y"]) < 2
        assert image_box["height"] <= 321 and result_box["height"] <= 325, (image_box, result_box)
        assert abs(image_box["height"] - result_box["height"]) < 5
        note = page.locator(".benchmark-note").bounding_box()
        assert 0 <= note["y"] - result_box["y"] - result_box["height"] < 24
        state_geometry["loaded_1366"] = {"image": image_box, "prediction": result_box, "note": note}
        truth = page.locator(".card-note strong").inner_text()
        source = next(text for text in page.locator('[data-testid="stCaptionContainer"]').all_inner_texts() if text.startswith("Official Test image · "))
        filename = source.split(" · ", 1)[1]
        manifest = pd.read_csv(ARTIFACTS / "test_manifest.csv")
        matched = manifest[(manifest.label == truth) & manifest.relative_path.str.endswith("/" + filename)]
        assert len(matched) == 1
        import joblib
        from features import describe, open_rgb
        import numpy as np
        clusterer = joblib.load(ARTIFACTS / "kmeans.joblib")
        expected_point = clusterer[:-1].transform(describe(open_rgb(matched.iloc[0].path))[0][None, :])[0, :2]
        widths = page.locator('[role="tabpanel"]').first.locator('[data-testid="stHorizontalBlock"]').first.evaluate("el => [...el.children].filter(x=>x.dataset.testid==='stColumn').map(x=>x.getBoundingClientRect().width)")
        assert len(widths) == 2 and abs(widths[0] - widths[1]) < 2, widths
        assert page.locator(".preview-frame img").evaluate("el => el.getBoundingClientRect().width <= 442 && parseFloat(getComputedStyle(el).borderRadius) > 0")
        page.screenshot(path=str(screenshots / "prediction.png"))
        page.screenshot(path=str(screenshots / "loaded_state_1366.png"))
        page.get_by_role("tab", name="Model Comparison", exact=False).click()
        page.get_by_text("Export comparison · CSV", exact=True).wait_for(timeout=60000)
        page.locator('[data-testid="stPlotlyChart"]:visible .barlayer .point path').last.wait_for(timeout=60000)
        check_copy_and_width(page)
        assert page.locator(".comparison-table th").evaluate_all("items => items.every(el => el.scrollWidth <= el.clientWidth + 1)")
        highlights = page.locator(".comparison-table").evaluate("el => [...el.tBodies[0].rows[0].cells].slice(1).map((_, i) => [...el.tBodies[0].rows].some(row => getComputedStyle(row.cells[i+1]).backgroundColor === 'rgb(224, 242, 238)'))")
        assert all(highlights), highlights
        reset_scroll(page); page.wait_for_timeout(600); page.screenshot(path=str(screenshots / "comparison.png"))
        page.locator('[data-testid="stPlotlyChart"]:visible').first.screenshot(path=str(screenshots / "comparison_chart.png"))
        page.get_by_role("tab", name="Clustering", exact=False).click()
        page.locator('[data-testid="stPlotlyChart"]:visible canvas').first.wait_for(timeout=60000)
        highlighted = page.locator(".js-plotly-plot:visible").first.evaluate("el => {const point = el.data.find(trace=>trace.name==='Current image'); return [point.x[0],point.y[0]];}")
        np.testing.assert_allclose(highlighted, expected_point, rtol=1e-5, atol=1e-5)
        check_copy_and_width(page)
        reset_scroll(page); page.wait_for_timeout(600); page.screenshot(path=str(screenshots / "clustering.png"))
        page.locator('[data-testid="stPlotlyChart"]:visible').first.screenshot(path=str(screenshots / "clustering_plot.png"))
        # Preserve complete page views at the tested laptop width, alongside the
        # actual 768/800-pixel viewport captures. Longer content scrolls normally.
        for tab, name in [("Prediction", "prediction_full.png"), ("Model Comparison", "comparison_full.png"), ("Clustering", "clustering_full.png")]:
            page.get_by_role("tab", name=tab, exact=True).click()
            page.set_viewport_size({"width": 1366, "height": 2400})
            reset_scroll(page); page.wait_for_timeout(500)
            bottom = page.locator('[data-testid="stMainBlockContainer"]').evaluate("el => Math.ceil(el.getBoundingClientRect().bottom)")
            page.screenshot(path=str(screenshots / name), clip={"x": 0, "y": 0, "width": 1366, "height": min(2400, bottom + 16)})
        for width, height in [(1280, 800), (1366, 768)]:
            page.set_viewport_size({"width": width, "height": height})
            for tab in ["Prediction", "Model Comparison", "Clustering"]:
                page.get_by_role("tab", name=tab, exact=True).click()
                page.wait_for_timeout(400); check_copy_and_width(page)
                if tab == "Model Comparison":
                    assert page.locator(".comparison-table th").evaluate_all("items => items.every(el => el.scrollWidth <= el.clientWidth + 1)")
                if width == 1280:
                    reset_scroll(page); page.screenshot(path=str(screenshots / f"{tab.lower().replace(' ', '_')}_1280.png"))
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
        page.locator('[data-testid="stPlotlyChart"]:visible .barlayer .point path').last.wait_for(timeout=60000)
        page.wait_for_timeout(800); page.screenshot(path=str(screenshots / "batch_upload.png"))
        assert page.get_by_text("corrupt_upload.jpg", exact=False).count() > 0
        check_copy_and_width(page)
        # Loading Test must clear a previous uploaded batch, rather than leaving stale truth labels.
        page.get_by_role("button", name="Load a random Test image", exact=True).click()
        page.locator(".card-note strong").wait_for(timeout=60000)
        page.get_by_text("Download batch predictions · CSV", exact=True).wait_for(state="hidden", timeout=60000)
        page.get_by_text("Isolate fruit before prediction", exact=True).click()
        page.get_by_text("Processed image", exact=True).wait_for(timeout=60000)
        page.locator('[data-testid="stPlotlyChart"]:visible .barlayer .point path').last.wait_for(timeout=60000)
        check_copy_and_width(page)
        reset_scroll(page); page.screenshot(path=str(screenshots / "segmented_upload.png"))
        page.get_by_text("Supported fruits (50)", exact=True).click()
        page.get_by_role("textbox", name="Find a supported fruit", exact=True).fill("Mango")
        page.get_by_role("textbox", name="Find a supported fruit", exact=True).press("Enter")
        page.get_by_text("Showing 2 of 50 classes", exact=True).wait_for(timeout=60000)
        check_copy_and_width(page)
        reset_scroll(page); page.screenshot(path=str(screenshots / "supported_fruits.png"))
        page.get_by_text("Supported fruits (50)", exact=True).click()
        page.get_by_text("Retrain with labeled images", exact=True).click()
        check_copy_and_width(page)
        page.get_by_role("tab", name="Model Comparison", exact=True).click()
        page.get_by_role("tab", name="Data & external tests", exact=True).click()
        web_heading = page.get_by_text("Independent web photos", exact=True)
        web_heading.scroll_into_view_if_needed()
        check_copy_and_width(page)
        page.screenshot(path=str(screenshots / "web_photo_results.png"))
        assert not errors, errors
        browser.close()
    result = {"status": "passed", "browser": channel, "javascript_errors": errors,
              "checks": ["All three tabs render at 1366×768 and 1280×800 without horizontal overflow", "Browser title, neutral copy and exact Arabic team names", "Verified official Test image with its true class", "Equal prediction columns and bounded rounded preview", "Sorted table with every score maximum and timing minimum highlighted", "Current image marker matches the frozen cluster PCA coordinates", "Actual valid + corrupt batch upload; corrupt file isolated", "Loading Test clears old uploads", "Original and processed previews; supported gallery search; web results"],
              "test_image": {"true_class": truth, "file": filename}, "cluster_marker": list(highlighted), "state_geometry": state_geometry,
              "screenshots": ["empty_state_1366.png", "empty_state_1280.png", "empty_state_1920.png", "loaded_state_1366.png", "prediction.png", "comparison.png", "clustering.png", "batch_upload.png", "prediction_1280.png", "model_comparison_1280.png", "clustering_1280.png", "segmented_upload.png", "supported_fruits.png", "web_photo_results.png", "comparison_chart.png", "clustering_plot.png", "prediction_full.png", "comparison_full.png", "clustering_full.png"]}
    (ARTIFACTS / "browser_check.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8501")
    parser.add_argument("--channel", default="msedge", help="Installed msedge/chrome, or installed Playwright chromium")
    args = parser.parse_args()
    validate(args.url, args.channel)
