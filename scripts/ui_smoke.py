"""Manual UI smoke test against a running instance. Requires playwright + chromium."""
import os
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = os.environ.get("BASE_URL", "http://10.248.16.58:8007")
out = Path("runtime")
out.mkdir(exist_ok=True)

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True, args=["--no-sandbox"])
    page = browser.new_page(viewport={"width": 1280, "height": 1000}, device_scale_factor=2)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)

    page.goto(BASE, wait_until="networkidle")
    page.locator("#health[data-state=ready]").wait_for(timeout=10000)
    page.screenshot(path=str(out / "ui-desktop-empty.png"), full_page=True)

    with page.expect_response("**/api/predict") as resp:
        page.get_by_role("button", name="Рассчитать Response").click()
    assert resp.value.status == 200, resp.value.status
    pred = resp.value.json()
    page.locator("#resultBody").wait_for(state="visible")
    text = page.locator("#probNum").inner_text()
    assert abs(float(text.replace(",", ".")) - pred["probability"] * 100) < 0.05, text
    page.screenshot(path=str(out / "ui-desktop-result.png"), full_page=True)

    # switch a field, expect a different prediction
    page.locator("#Previously_Insured").select_option("1")
    with page.expect_response("**/api/predict") as changed:
        page.get_by_role("button", name="Рассчитать Response").click()
    assert changed.value.json()["probability"] != pred["probability"]

    # client-side validation
    page.locator("#Age").fill("-5")
    page.get_by_role("button", name="Рассчитать Response").click()
    page.locator(".field.invalid").first.wait_for(timeout=3000)

    # mobile
    page.reload(wait_until="networkidle")
    page.set_viewport_size({"width": 390, "height": 844})
    overflow = page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
    page.screenshot(path=str(out / "ui-mobile.png"), full_page=True)

    print({
        "health": "ready",
        "predict": pred,
        "validation_inline": True,
        "mobile_no_horizontal_overflow": overflow,
        "js_errors": errors,
    })
    browser.close()
