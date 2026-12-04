import assert from "node:assert/strict";
import { after, beforeEach, test } from "node:test";
import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const output = mkdtempSync(join(tmpdir(), "sims-session-test-"));
execFileSync(process.execPath, [
  join(root, "node_modules/typescript/bin/tsc"),
  "--ignoreConfig", "--module", "commonjs", "--target", "ES2022", "--lib", "ES2022,DOM",
  "--skipLibCheck", "--outDir", output,
  join(root, "src/pages/operator_api.ts"),
  join(root, "src/buildings/runs/simulation.ts"),
]);
const require = createRequire(import.meta.url);
const session = require(join(output, "buildings/runs/simulation_session.js"));
const api = require(join(output, "pages/operator_api.js"));
const simulation = require(join(output, "buildings/runs/simulation.js"));
after(() => rmSync(output, { recursive: true, force: true }));

beforeEach(() => {
  globalThis.window = new EventTarget();
  globalThis.location = new URL("http://127.0.0.1:8088/?page=building");
  const data = new Map();
  globalThis.sessionStorage = {
    getItem: (key) => data.get(key) ?? null,
    setItem: (key, value) => data.set(key, value),
    removeItem: (key) => data.delete(key),
  };
  globalThis.history = { replaceState: (_state, _unused, url) => {
    globalThis.location = new URL(url, location);
  } };
});
function signIn(key = "test_operator") {
  location.hash = "simulation=" + key;
  assert.equal(session.readSimulationSession(), key);
  location.hash = "";
}
const signal = () => new AbortController().signal;

test("one tab session survives page navigation and reads all three surfaces", async () => {
  signIn();
  const paths = [];
  globalThis.fetch = async (path, options) => {
    assert.equal(options.headers.Authorization, "Bearer test_operator");
    paths.push(path);
    return Response.json({ items: [], status: "idle" });
  };
  location.search = "?page=admin";
  await api.readBuildingResult("incidents?analysed_only=true", signal());
  location.search = "?page=logs";
  await api.readOperator("logs", signal());
  location.search = "?page=building";
  await simulation.readSimulationRun(session.readSimulationSession(), signal());
  assert.deepEqual(paths, ["/simulation/incidents?analysed_only=true", "/internal/operator/logs", "/simulation/run"]);
});

test("signed out pages do not request private records", async () => {
  globalThis.fetch = async () => { throw new Error("Private fetch must not happen"); };
  assert.equal(await api.readBuildingResult("incidents", signal()), null);
  await assert.rejects(api.readOperator("logs", signal()), /Sign in/);
});

test("a changed session rejects a delayed response without clearing the new session", async () => {
  signIn("first_operator");
  let finish;
  globalThis.fetch = () => new Promise((resolve) => { finish = resolve; });
  const request = api.readOperator("logs", signal());
  signIn("next_operator");
  finish(new Response(null, { status: 403 }));
  await assert.rejects(request, { name: "AbortError" });
  assert.equal(session.readSimulationSession(), "next_operator");
});

test("a changed session also rejects data after JSON parsing starts", async () => {
  signIn();
  let finish;
  globalThis.fetch = async () => ({ ok: true, status: 200, json: () => new Promise((resolve) => { finish = resolve; }) });
  const request = api.readBuildingResult("reports/first_incident", signal());
  await Promise.resolve();
  signIn("next_operator");
  finish({ reports: ["old report"] });
  await assert.rejects(request, { name: "AbortError" });
});

test("a denied current session is cleared once across all readers", async () => {
  location.hash = "operator=test_operator";
  session.readSimulationSession();
  let changes = 0;
  const unsubscribe = session.subscribeSimulationSession(() => { changes += 1; });
  globalThis.fetch = async () => new Response(null, { status: 403 });
  await assert.rejects(api.readOperator("logs", signal()), /denied/);
  assert.equal(session.readSimulationSession(), null);
  assert.equal(location.hash, "");
  assert.ok(changes > 0);
  assert.equal(await api.readBuildingResult("incidents", signal()), null);
  unsubscribe();
});

test("simulation results from an old session cannot replace the current incident", async () => {
  signIn();
  let finish;
  globalThis.fetch = () => new Promise((resolve) => { finish = resolve; });
  const request = simulation.readSimulationRun("test_operator", signal());
  signIn("next_operator");
  finish(Response.json({ incident_id: "previous_incident" }));
  await assert.rejects(request, { name: "AbortError" });
});


test("sign-in verifies the credential before saving it", async () => {
  globalThis.fetch = async (path, options) => {
    assert.equal(path, "/internal/operator/session");
    assert.equal(options.headers.Authorization, "Bearer test_operator");
    assert.equal(session.readSimulationSession(), null);
    return Response.json({ authenticated: true });
  };
  await api.signInOperator("test_operator", signal());
  assert.equal(session.readSimulationSession(), "test_operator");
});

test("a rejected sign-in does not create a session", async () => {
  globalThis.fetch = async () => new Response(null, { status: 403 });
  await assert.rejects(api.signInOperator("wrong_key", signal()), /not accepted/);
  assert.equal(session.readSimulationSession(), null);
});
