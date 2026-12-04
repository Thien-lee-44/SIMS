import assert from "node:assert/strict";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { chromium } = require(process.env.SIMS_PLAYWRIGHT_MODULE || "playwright");
const url = new URL(process.env.SIMS_WEB_URL || "http://127.0.0.1:4173");
const browser = await chromium.launch({
  ...(process.env.SIMS_BROWSER_PATH ? { executablePath: process.env.SIMS_BROWSER_PATH } : {}),
});

try {
  const page = await browser.newPage();
  const logQueries = [];
  await page.route("**/internal/operator/logs?*", async (route) => {
    const query = new URL(route.request().url()).searchParams;
    logQueries.push(query);
    await route.fulfill({ json: {
      items: [{
        event_id: "reading_saved", event_name: "Reading saved", run_id: "building_run",
        logged_at: "2026-04-06T09:00:00Z", component: "building", stage: "collection",
        severity_text: "INFO",
      }],
      has_more: query.get("offset") === "0" && !query.get("run_id"),
    } });
  });
  await page.route("**/simulation/run", (route) => route.fulfill({ status: 404 }));
  await page.route("**/internal/operator/reviews?*", async (route) => {
    const search = new URL(route.request().url()).searchParams.get("search");
    if (search) await new Promise((resolve) => setTimeout(resolve, 450));
    await route.fulfill(search === "broken"
      ? { status: 503 }
      : { json: { items: [], has_more: false } });
  });
  url.hash = "operator=sample_key";

  if (process.env.SIMS_CHECK_PAGE !== "admin") {
    url.searchParams.set("page", "logs");
    await page.goto(url.href);
    await page.getByLabel("Component").fill("building");
    await page.getByLabel("Incident ID").fill("building_incident");
    await page.waitForResponse((reply) => reply.url().includes("incident_id=building_incident"));
    await page.getByRole("button", { name: "Next", exact: true }).click();
    await page.getByText(/page 2/).waitFor();
    await page.getByRole("button", { name: "Reading saved" }).click();
    const runReply = page.waitForResponse((reply) => reply.url().includes("run_id=building_run"));
    await page.getByRole("button", { name: "View this run" }).click();
    await runReply;
    const query = logQueries.at(-1);
    assert.equal(query.get("offset"), "0");
    assert.equal(query.get("level"), "DEBUG");
    assert.equal(query.get("component"), null);
    assert.equal(query.get("incident_id"), null);
    console.log("PASS Logs opens a run from the first page without unrelated filters");
  }

  if (process.env.SIMS_CHECK_PAGE !== "logs") {
    url.searchParams.set("page", "admin");
    await page.goto(url.href);
    const search = page.getByRole("searchbox", { name: "Find a run" });
    await search.fill("office");
    await page.getByText("Loading saved responses…").waitFor();
    assert.equal(await search.evaluate((input) => input === document.activeElement), true);
    await page.getByText("No saved runs match these filters.").waitFor();
    await search.fill("broken");
    await page.getByRole("heading", { name: "Saved responses unavailable" }).waitFor();
    await search.clear();
    await page.getByText("No saved runs match these filters.").waitFor();
    console.log("PASS Admin keeps the search field usable during loading and after an error");
  }
} finally {
  await browser.close();
}
