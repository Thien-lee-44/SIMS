// Run against an open operator session. SIMS_VIEWER_URL includes its private fragment.
// SIMS_PLAYWRIGHT_MODULE can point to an existing Playwright installation.
import assert from "node:assert/strict";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { chromium } = require(process.env.SIMS_PLAYWRIGHT_MODULE || "playwright");
const url = process.env.SIMS_VIEWER_URL;
assert.ok(url, "Set SIMS_VIEWER_URL to the operator link.");
const browser = await chromium.launch({
  headless: true,
  ...(process.env.SIMS_BROWSER_PATH ? { executablePath: process.env.SIMS_BROWSER_PATH } : {}),
  args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
});

try {
  for (const width of [1440, 390]) {
    const page = await browser.newPage({ viewport: { width, height: 900 } });
    const requests = [];
    page.on("request", (request) => requests.push(request.url()));
    await page.goto(new URL("/?page=home", url).href, { waitUntil: "networkidle" });
    assert.ok(!requests.some((request) => /map_page-.*\.(css|js)|three_viewport-/.test(request)), "Home must not load Building styles or 3D code.");
    await page.waitForFunction(() => !document.querySelector('.hero-copy[data-enter]'));
    await page.evaluate(() => { window.homePreview = document.querySelector('.hero-product img'); });
    const header = await page.locator('.site-nav').boundingBox();
    assert.equal(header?.height, 64, 'Every page uses the shared 64px navigation bar.');
    async function navigate(name) {
      const link = page.getByRole('navigation', { name: 'Main navigation' }).getByRole('link', { name, exact: true });
      if (!await link.isVisible()) await page.getByRole('button', { name: 'Open menu', exact: true }).click();
      await link.click();
      assert.equal(await page.evaluate(() => scrollY), 0, 'Navigation resets scroll before showing the page.');
    }
    await page.evaluate(() => scrollTo(0, document.body.scrollHeight));
    await navigate('About');
    await page.waitForFunction(() => !document.querySelector('.about-hero[data-enter]'));
    await navigate('Home');
    assert.equal(await page.evaluate(() => window.homePreview === document.querySelector('.hero-product img')), true, 'Returning to Home keeps its decoded preview.');
    assert.equal(await page.locator('.hero-copy').getAttribute('data-enter'), null, 'Home entrance runs once per visit.');
    await page.goBack();
    await page.waitForFunction(() => document.querySelector('.sims-app').dataset.page === 'about');
    assert.equal(await page.evaluate(() => scrollY), 0);
    assert.equal(await page.locator('.about-hero').getAttribute('data-enter'), null, 'Back navigation does not replay the About entrance.');
    await navigate('Building');
    await page.locator('.floor-plan-drawing').first().waitFor();
    await navigate('Home');
    assert.deepEqual(await page.locator('.site-nav').boundingBox(), header, 'Loading Building must not change the shared header.');
    for (const [theme, background] of [['light', 'rgb(242, 242, 242)'], ['dark', 'rgb(8, 13, 20)']]) {
      if (await page.locator('.sims-app').getAttribute('data-theme') !== theme) await page.getByRole('button', { name: `Switch to ${theme} theme` }).click();
      assert.equal(await page.locator('.sims-app').evaluate((node) => getComputedStyle(node).backgroundColor), background, 'Shared theme tokens must reach the page.');
      assert.equal(await page.locator('html').evaluate((node) => getComputedStyle(node).backgroundColor), background, 'The scrollbar gutter must match the page theme.');
    }
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await page.emulateMedia({ reducedMotion: 'reduce' });
    await navigate('About');
    assert.equal(await page.locator('.about-hero').evaluate((node) => getComputedStyle(node).animationName), 'none');
    console.log(`PASS navigation ${width}px, scroll, entrance, shared header and deferred Building assets`);
    await page.close();
  }
  for (const [width, height] of [[2560, 1310], [1440, 900], [1366, 768], [1092, 614], [910, 512], [768, 1024], [390, 844], [320, 700]]) {
    const page = await browser.newPage({ viewport: { width, height } });
    const errors = [];
    page.on("pageerror", (error) => errors.push(error.message));
    await page.goto(url, { waitUntil: "networkidle" });
    await page.getByRole("tab", { name: /Incident chat/ }).waitFor();
    await page.locator(".floor-plan-drawing").first().waitFor();
    for (const theme of ["light", "dark"]) {
      if (await page.locator(".sims-app").getAttribute("data-theme") !== theme) {
        await page.getByRole("button", { name: `Switch to ${theme} theme` }).click();
      }
      const size = await page.evaluate(() => ({ width: document.documentElement.scrollWidth, height: document.documentElement.scrollHeight }));
      assert.ok(size.width <= width && size.height <= height, `Page overflow at ${width} × ${height}, ${theme}`);
      const key = await page.locator(".floor-plan-key").boundingBox();
      assert.ok(key && key.y + key.height <= height, "The map key must stay in the viewport.");
      await page.getByRole("tab", { name: /Incident chat/ }).click();
      assert.ok(await page.getByRole("heading", { name: "Incident chat" }).isVisible());
      assert.equal(await page.locator(".inspector .report-chat").count(), 0);
      const chat = await page.locator(".report-chat").boundingBox();
      assert.ok(chat && chat.width >= Math.min(600, width - 40), "Reports must use the central workspace.");
      await page.getByRole("tab", { name: "Building map", exact: true }).click();
    }
    await page.reload({ waitUntil: "networkidle" });
    await page.getByRole("tab", { name: /Incident chat/ }).waitFor();
    if (!await page.getByRole("link", { name: "Home", exact: true }).isVisible()) {
      await page.getByRole("button", { name: "Open menu", exact: true }).click();
    }
    await page.getByRole("link", { name: "Home", exact: true }).click();
    if (!await page.getByRole("link", { name: "Building", exact: true }).isVisible()) {
      await page.getByRole("button", { name: "Open menu", exact: true }).click();
    }
    await page.getByRole("link", { name: "Building", exact: true }).click();
    await page.getByRole("tab", { name: /Incident chat/ }).waitFor();
    if (width > 1100) {
      const handle = page.getByRole("separator", { name: "Resize Selection", exact: true });
      await handle.focus();
      const before = Number(await handle.getAttribute("aria-valuenow"));
      await page.keyboard.press("ArrowLeft");
      assert.equal(Number(await handle.getAttribute("aria-valuenow")), before + 16);
      await page.getByRole("button", { name: "Selection", exact: true }).click();
      assert.equal(await page.locator(".inspector").isVisible(), false);
    } else {
      await page.getByRole("button", { name: "Selection", exact: true }).click();
      assert.ok(await page.locator(".inspector").isVisible());
      await page.getByRole("button", { name: "Selection", exact: true }).click();
    }
    assert.deepEqual(errors, []);
    console.log(`PASS workspace ${width} × ${height}, both themes, session reload and panels`);
    await page.close();
  }
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  await page.goto(url, { waitUntil: "networkidle" });
  await page.getByRole("tab", { name: /Incident chat/ }).click();
  const systemReports = page.getByRole("tabpanel", { name: "System reports", exact: true });
  const peopleReports = page.getByRole("tabpanel", { name: "People reports", exact: true });
  const list = systemReports.getByRole("list", { name: "System reports", exact: true });
  await list.waitFor();
  const count = await systemReports.locator(".report-chat-card").count();
  assert.ok(count > 2, "Use an operator run with at least three saved reports for the report checks.");
  await list.evaluate((node) => { node.scrollTop = 100; });
  await page.waitForTimeout(100);
  await list.evaluate((node) => { node.scrollTop = 0; });
  await page.waitForTimeout(100);
  // Add one report to the browser reply only; the running service and database stay unchanged.
  await page.route("**/simulation/run", async (route) => {
    const response = await route.fetch();
    const run = await response.json();
    const report = run.reports.findLast(({ origin }) => origin === "simulation");
    assert.ok(report, "Use an operator run with system reports.");
    run.reports.push({ ...report, id: "browser_report_arrival_check" });
    await route.fulfill({ response, json: run });
  });
  await page.getByRole("button", { name: /1 new report/ }).waitFor();
  assert.equal(await list.evaluate((node) => node.scrollTop), 0, "New reports must not move an earlier report out of view.");
  await page.unroute("**/simulation/run");
  await systemReports.getByRole("button", { name: /Show .* on map/ }).first().click();
  assert.ok(await page.locator("#workspace-map").isVisible());
  assert.ok(await page.locator(".selected-object").isVisible());
  await page.getByRole("button", { name: "Split view", exact: true }).click();
  await page.locator(".three-map-stage canvas").waitFor();
  const divider = page.getByRole("separator", { name: "Resize map views", exact: true });
  await divider.focus();
  await page.keyboard.press("ArrowRight");
  assert.equal(Number(await divider.getAttribute("aria-valuenow")), 52);
  await page.getByRole("tab", { name: /Incident chat/ }).click();
  assert.equal(await list.evaluate((node) => node.scrollTop), 0, "Switching tabs must retain the report reading position.");

  let runId;
  let savedReport;
  const reportDrafts = [];
  await page.route("**/simulation/run", async (route) => {
    const response = await route.fetch();
    const run = await response.json();
    runId = run.run_id;
    run.status = "running";
    if (savedReport) run.reports.push(savedReport);
    await route.fulfill({ response, json: run });
  });
  await page.route("**/simulation/reports", async (route) => {
    const request = route.request();
    assert.equal(request.method(), "POST");
    assert.ok((await request.headerValue("authorization"))?.startsWith("Bearer "));
    const requestId = await request.headerValue("idempotency-key");
    assert.match(requestId ?? "", /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/);
    const draft = request.postDataJSON();
    reportDrafts.push({ draft, requestId });
    if (reportDrafts.length === 1) {
      await route.fulfill({ status: 503, json: { detail: "Could not confirm the save." } });
      return;
    }
    savedReport = {
      id: "browser_person_report", entity_id: draft.room_id,
      origin: "operator", source: "operator_report", text: draft.text,
      simulation_second: 0, observed_at: "2025-01-15T10:30:00Z", received_at: "2025-01-15T10:30:00Z",
    };
    await route.fulfill({ status: 201, json: savedReport });
  });
  await page.getByRole("tab", { name: "System reports", exact: true }).focus();
  await page.keyboard.press("ArrowRight");
  assert.equal(await peopleReports.isVisible(), true);
  assert.equal(await systemReports.isVisible(), false);
  const reportFloor = peopleReports.getByRole("combobox", { name: "Floor", exact: true });
  const reportRoom = peopleReports.getByRole("combobox", { name: "Room", exact: true });
  const description = peopleReports.getByRole("textbox", { name: "Description", exact: true });
  const sendReport = peopleReports.getByRole("button", { name: "Send report", exact: true });
  await page.waitForFunction(() => !document.querySelector(".report-chat-form fieldset").disabled);
  assert.equal(await reportRoom.isDisabled(), true, "The person must choose a floor first.");
  const floorId = await reportFloor.locator("option").nth(1).getAttribute("value");
  assert.ok(floorId);
  await reportFloor.selectOption(floorId);
  const roomId = await reportRoom.locator("option").nth(1).getAttribute("value");
  assert.ok(roomId);
  await reportRoom.selectOption(roomId);
  assert.equal(await sendReport.isDisabled(), true, "A description is required.");
  const note = "There is smoke near the door.";
  await description.fill(`  ${note}  `);
  await sendReport.click();
  await peopleReports.getByRole("alert").waitFor();
  assert.equal(await description.inputValue(), `  ${note}  `, "A report draft stays available after an error.");
  await sendReport.click();
  await peopleReports.getByText(note, { exact: true }).waitFor();
  assert.deepEqual(reportDrafts[0], reportDrafts[1], "Retry the same draft with its original request key.");
  assert.deepEqual(reportDrafts[1].draft, { run_id: runId, floor_id: floorId, room_id: roomId, text: note });
  assert.equal(await description.inputValue(), "");
  await page.getByRole("tab", { name: "System reports", exact: true }).click();
  assert.equal(await systemReports.getByText(note, { exact: true }).count(), 0, "Do not mix reports from people with system reports.");
  await page.unroute("**/simulation/reports");
  await page.unroute("**/simulation/run");
  await page.route("**/simulation/options", (route) => route.fulfill({ status: 403, json: { detail: "Operator session expired." } }));
  await page.reload({ waitUntil: "networkidle" });
  await page.getByRole("alert").filter({ hasText: "Operator session expired." }).waitFor();
  assert.equal(await page.evaluate(() => sessionStorage.getItem("sims-simulation-session")), null);
  await page.close();
  console.log("PASS report separation, submission, arrival, reading position, Show on map, split divider and expired session");
} finally {
  await browser.close();
}
