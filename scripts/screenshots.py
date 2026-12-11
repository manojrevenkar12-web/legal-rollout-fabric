"""Screenshots of the dashboard for the README: python scripts/screenshots.py [base_url] [out_dir]. Needs Playwright and a running `next start`."""
import asyncio
import os
import sys

from playwright.async_api import async_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:3000"
OUT = sys.argv[2] if len(sys.argv) > 2 else "docs/screens"


async def main() -> None:
    async with async_playwright() as p:
        exe = os.environ.get("CHROME")
        b = await p.chromium.launch(**({"executable_path": exe} if exe else {}), args=["--no-sandbox"])
        page = await b.new_page(viewport={"width": 1280, "height": 900}, reduced_motion="reduce")
        await page.goto(BASE, wait_until="networkidle")
        await page.get_by_role("heading", level=1).wait_for()
        await page.screenshot(path=f"{OUT}/occupancy.png")
        box = await page.locator("#h-evals").bounding_box()
        await page.mouse.wheel(0, box["y"] - 40)
        await page.wait_for_timeout(200)
        await page.screenshot(path=f"{OUT}/evals.png")
        await page.get_by_role("button", name="Change-of-control consents").click()
        await page.locator("ul li button[aria-expanded]").first.click()
        box = await page.locator("#h-episodes").bounding_box()
        await page.evaluate(f"window.scrollTo(0, {box['y'] - 20} + window.scrollY)")
        await page.wait_for_timeout(300)
        await page.screenshot(path=f"{OUT}/episodes.png")
        await b.close()


asyncio.run(main())
