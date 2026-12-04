import assert from "node:assert/strict";
import { mkdir } from "node:fs/promises";
import { createRequire } from "node:module";
import { join } from "node:path";

const require = createRequire(import.meta.url);
const { chromium } = require(process.env.SIMS_PLAYWRIGHT_MODULE || "playwright");
const url = new URL(process.env.SIMS_WEB_URL || "http://127.0.0.1:4173");
const imageFolder = process.env.SIMS_CHECK_IMAGE_DIR;
const levels = ["DEBUG", "INFO", "WARNING", "ERROR"];
const browser = await chromium.launch({
  ...(process.env.SIMS_BROWSER_PATH ? { executablePath: process.env.SIMS_BROWSER_PATH } : {}),
});

try {
  const page = await browser.newPage({ viewport: { width: 1240, height: 900 } });
  await page.route("**/internal/operator/logs?*", async (route) => {
    const first = levels.indexOf(new URL(route.request().url()).searchParams.get("level"));
    await route.fulfill({ json: {
      items: levels.slice(first).map((level) => ({
        event_id: level.toLowerCase(),
        severity_text: level,
        logged_at: "2026-04-06T09:00:00Z",
        component: "building",
        stage: "collection",
        event_name: `Sample ${level.toLowerCase()} event`,
        run_id: "sample_building_run",
      })),
      has_more: false,
    } });
  });
  url.searchParams.set("page", "logs");
  url.hash = "operator=sample_key";
  await page.goto(url.href);
  await page.getByLabel("Minimum level").selectOption("DEBUG");
  const rows = page.locator("tbody .log-level");
  await rows.last().filter({ hasText: "ERROR" }).waitFor();
  await page.waitForFunction(() => document.querySelectorAll("tbody .log-level").length === 4);
  assert.deepEqual(await rows.allTextContents(), levels);
  if (imageFolder) await mkdir(imageFolder, { recursive: true });
  for (const theme of ["light", "dark"]) {
    if (await page.locator(".sims-app").getAttribute("data-theme") !== theme) {
      await page.getByRole("button", { name: `Switch to ${theme} theme` }).click();
    }
    const colors = await rows.evaluateAll((chips) => chips.map((chip) => {
      const style = getComputedStyle(chip);
      return [style.color, style.backgroundColor].join(" ");
    }));
    assert.equal(new Set(colors).size, levels.length, `Log levels need distinct styles in ${theme} mode.`);
    const event = page.getByRole("button", { name: "Sample error event", exact: true });
    await event.click();
    const detail = page.getByRole("complementary", { name: "Event details" }).locator(".log-level");
    assert.equal(await detail.textContent(), "ERROR");
    assert.equal(await detail.evaluate((chip) => {
      const style = getComputedStyle(chip);
      return [style.color, style.backgroundColor].join(" ");
    }), colors.at(-1));
    if (imageFolder) await page.screenshot({ path: join(imageFolder, `log_levels_${theme}.png`) });
    await page.getByRole("button", { name: "Close", exact: true }).click();
  }
  console.log("PASS four log levels in both themes and the event details");
} finally {
  await browser.close();
}
