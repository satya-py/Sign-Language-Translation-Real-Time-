"""Optional browser end-to-end test (Playwright) against a running server.

Not part of the offline suite: it starts only when both are true —
Playwright is importable, and E2E_BASE_URL points at a live server, e.g.

    set E2E_BASE_URL=http://127.0.0.1:8000
    pytest tests/test_e2e_browser.py -q

It walks the main demo story: open the translator, switch the whole interface
to Hindi, confirm the translated UI, type the doctor's reply, and check that
the learn page renders its translated example sentences.
"""

import os

import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get("E2E_BASE_URL"),
    reason="set E2E_BASE_URL to a running server to enable browser E2E",
)

playwright = pytest.importorskip("playwright.sync_api")


def test_language_switch_and_reply_flow():
    from playwright.sync_api import sync_playwright

    base = os.environ["E2E_BASE_URL"].rstrip("/")
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page()
        page.goto(base + "/")
        page.wait_for_selector("#langSwitch")

        # switch the interface to Hindi and confirm every layer translated
        page.click('#langSwitch [data-lang="hindi"]')
        page.wait_for_function("document.querySelector('nav a.active') && document.querySelector('nav a.active').textContent.includes('अनुवादक')")
        assert "अंतिम वाक्य" in page.inner_text("body")
        assert "कैमरा चालू करें" == page.inner_text("#start")

        # the doctor's reply panel still works and is announced loudly
        page.fill("#reply", "मुझे दवा दें")
        page.click("#send")
        assert "मुझे दवा दें" in page.inner_text("#replyOut")

        # the learn page shows translated example sentences
        page.goto(base + "/learn")
        page.wait_for_selector('[data-phrase="0"]')
        assert page.inner_text('[data-phrase="0"]') != ""

        browser.close()
