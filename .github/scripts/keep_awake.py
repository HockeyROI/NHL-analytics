"""Open the Streamlit app in a real headless browser so Community Cloud never
puts it to sleep. If it already fell asleep, click the wake-up button."""
import sys

from playwright.sync_api import sync_playwright

URL = "https://hockeyroi.streamlit.app/"

with sync_playwright() as p:
    b = p.chromium.launch()
    page = b.new_page()
    page.goto(URL, wait_until="domcontentloaded", timeout=90_000)
    page.wait_for_timeout(10_000)
    btn = page.get_by_role("button", name="get this app back up", exact=False)
    if btn.count():
        print("app was asleep: waking it")
        btn.first.click()
        page.wait_for_timeout(120_000)          # let it boot
    else:
        print("app awake")
    b.close()
sys.exit(0)
