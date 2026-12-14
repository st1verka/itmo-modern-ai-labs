from playwright.sync_api import sync_playwright
import json
from pathlib import Path

folder = Path("evidence")
folder.mkdir(exist_ok=True)
with sync_playwright() as pw:
    import sys
    browser = pw.chromium.launch(channel="msedge" if sys.platform=="win32" else "chrome")
    page = browser.new_page(viewport={"width": 1180, "height": 720})
    page.goto("http://localhost:8000/docs")
    post = page.locator(".opblock-post")
    post.wait_for()
    page.screenshot(path=folder/"docs.png")
    post.locator(".opblock-summary").click()
    post.locator(".try-out__btn").click()
    for i, prompt in enumerate(["ROMEO:", "KING:", "I love", ""]):
        post.locator("textarea").first.fill(json.dumps(
            dict(prompt=prompt, max_new_tokens=16), indent=2))
        with page.expect_response("**/predict") as pending:
            post.locator("button.execute").click()
        response = pending.value
        print(response.status, response.text())
        assert response.status == (200 if prompt else 422)
        result = post.locator(".live-responses-table")
        result.get_by_text(str(response.status), exact=True).first.wait_for()
        page.wait_for_timeout(500)
        result.evaluate("el => el.scrollIntoView({block:'center'})")
        page.screenshot(path=folder/f"response{i}.png")
    browser.close()
