// Automated browser checks: the real app (lexical embedder, throwaway database) talking to the fake model
// server, driven by a real Chromium. They cover what unit tests cannot: that the page works end to end and fits
// on a phone. A layout bug (the page wider than a 375 px screen) was only ever found by hand before this.
//
//   node --test tests/e2e/browser.test.js
//
// Needs `playwright` (npm install --no-save playwright) with a Chromium (npx playwright install chromium), and the
// Python requirements. PYTHON=python3.12 picks another interpreter. This is separate from tests/e2e/README.md,
// which is a manual checklist against the neural embedder.

const { test, before, after } = require("node:test");
const assert = require("node:assert/strict");
const { spawn, spawnSync } = require("node:child_process");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { chromium } = require("playwright");

const ROOT = path.resolve(__dirname, "..", "..");
const PYTHON = process.env.PYTHON || "python";
const APP_PORT = Number(process.env.E2E_APP_PORT || 8011);
const LLM_PORT = Number(process.env.E2E_LLM_PORT || 8766);
const BASE = `http://127.0.0.1:${APP_PORT}`;

const POLICY =
  "Customers may return unused items within 45 days of delivery for a full refund. " +
  "Refunds are issued within 5 business days after the warehouse receives the item. " +
  "Shipping is free on orders over 50 dollars.";

const WIDTHS = [320, 360, 375, 390, 414, 480, 600, 768, 1280];

let browser;
let workdir;
const children = [];
const consoleProblems = []; // unexpected browser console errors, checked by the last test

function start(args, env) {
  const child = spawn(PYTHON, args, { cwd: ROOT, env: { ...process.env, ...env }, stdio: ["ignore", "pipe", "pipe"] });
  child.output = "";
  child.stdout.on("data", (d) => (child.output += d));
  child.stderr.on("data", (d) => (child.output += d));
  children.push(child);
  return child;
}

async function waitFor(url, what, child) {
  const deadline = Date.now() + 60_000;
  while (Date.now() < deadline) {
    if (child.exitCode !== null) throw new Error(`${what} exited early:\n${child.output}`);
    try {
      if ((await fetch(url)).status < 500) return;
    } catch (e) { /* not up yet */ }
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error(`${what} did not start in 60 s:\n${child.output}`);
}

before(async () => {
  workdir = fs.mkdtempSync(path.join(os.tmpdir(), "answertrail-browser-"));
  const env = {
    DATABASE_PATH: path.join(workdir, "db.sqlite3"),
    DJANGO_DEBUG: "1",
    EMBEDDING_BACKEND: "hash",
    LLM_BASE_URL: `http://127.0.0.1:${LLM_PORT}/v1`,
    LLM_API_KEY: "e2e-key",
    LLM_MODEL: "good",
    LLM_FALLBACK_MODELS: "",
    ASK_RATE: "1000/min",
    DAILY_MODEL_QUESTIONS: "0",
    ANTHROPIC_API_KEY: "",
  };
  const migrate = spawnSync(PYTHON, ["manage.py", "migrate", "-v0"], { cwd: ROOT, env: { ...process.env, ...env } });
  assert.equal(migrate.status, 0, `migrate failed:\n${migrate.stderr}`);
  const llm = start(["tests/fake_llm.py", String(LLM_PORT)], {});
  const app = start(["manage.py", "runserver", `127.0.0.1:${APP_PORT}`, "--noreload"], env);
  await waitFor(`http://127.0.0.1:${LLM_PORT}/v1/models`, "fake model server", llm);
  await waitFor(`${BASE}/`, "app", app);
  browser = await chromium.launch();
});

after(async () => {
  if (browser) await browser.close();
  for (const c of children) c.kill();
  if (workdir) fs.rmSync(workdir, { recursive: true, force: true });
});

async function newPage(width = 1280, height = 800) {
  const context = await browser.newContext({ viewport: { width, height } });
  const page = await context.newPage();
  page.on("pageerror", (e) => consoleProblems.push(`pageerror: ${e}`));
  page.on("console", (m) => {
    // a wrong password (400) and a revoked token (401) are expected network messages, not page bugs
    if (m.type() === "error" && !/status of (400|401)\b/.test(m.text())) consoleProblems.push(`console: ${m.text()}`);
  });
  await page.goto(BASE);
  return page;
}

let userCounter = 0;
async function signedIn(width, height) {
  const page = await newPage(width, height);
  const username = `browser${Date.now()}${userCounter++}`;
  const token = await page.evaluate(async (u) => {
    const r = await fetch("/api/auth/register/", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ username: u, password: "pw12345678x" }),
    });
    return (await r.json()).token;
  }, username);
  await page.evaluate(([t, u]) => { localStorage.setItem("token", t); localStorage.setItem("username", u); }, [token, username]);
  await page.reload();
  await page.waitForSelector("#app", { state: "visible" });
  return { page, token };
}

async function upload(page, name = "policy.txt", text = POLICY) {
  await page.setInputFiles("#file-input", { name, mimeType: "text/plain", buffer: Buffer.from(text) });
  await page.waitForFunction(() => /passage/.test(document.querySelector("#doc-list li")?.innerText || ""), null, { timeout: 30_000 });
}

async function ask(page, question) {
  await page.fill("#input", question);
  await page.keyboard.press("Enter");
  await page.waitForSelector("#stop", { state: "hidden", timeout: 20_000 });
  await page.waitForTimeout(300);
  return page.locator(".msg.assistant").last();
}

test("wrong password shows an error, then registering signs in", async () => {
  const page = await newPage();
  assert.ok(await page.locator("#auth").isVisible(), "the sign-in page is shown first");
  await page.fill("#username", "nobody-here");
  await page.fill("#password", "wrong-password-1");
  await page.click("#auth-submit");
  await page.waitForSelector("#auth-error", { state: "visible" });
  await page.click("#tab-register");
  await page.fill("#username", `fresh${Date.now()}`);
  await page.fill("#password", "pw12345678x");
  await page.click("#auth-submit");
  await page.waitForSelector("#app", { state: "visible" });
  assert.ok(await page.locator("#app").isVisible());
  await page.context().close();
});

test("an uploaded document is indexed and listed", async () => {
  const { page } = await signedIn();
  await upload(page);
  const row = await page.locator("#doc-list li").first().innerText();
  assert.match(row, /policy\.txt/);
  assert.match(row, /passage/);
  await page.context().close();
});

test("a question is answered from the document, with a citation that shows its source", async () => {
  const { page } = await signedIn();
  await upload(page);
  await page.selectOption("#mode", "documents");
  const answer = await ask(page, "What is the refund window?");
  const text = await answer.innerText();
  assert.match(text, /wörld/, "the streamed text arrives with its non-ASCII characters intact");
  assert.match(text, /from your documents/i);
  await answer.locator(".cite").first().click();
  await page.waitForTimeout(300);
  assert.match(await page.locator("body").innerText(), /45 days/, "clicking [1] shows the passage it came from");
  await page.context().close();
});

test("general mode answers without citations and is labelled as such", async () => {
  const { page } = await signedIn();
  await page.selectOption("#mode", "general");
  const answer = await ask(page, "hello friend");
  assert.match(await answer.innerText(), /general knowledge/i);
  assert.equal(await answer.locator(".cite").count(), 0);
  await page.context().close();
});

test("New chat clears the conversation", async () => {
  const { page } = await signedIn();
  await page.selectOption("#mode", "general");
  await ask(page, "hello friend");
  assert.ok((await page.locator(".msg").count()) > 0);
  await page.click("#new-chat");
  await page.waitForTimeout(300);
  assert.equal(await page.locator(".msg").count(), 0);
  await page.context().close();
});

test("rename, re-index and delete a document", async () => {
  const { page } = await signedIn();
  await upload(page);
  await page.click('#doc-list li button:has-text("Rename")');
  await page.fill("#doc-list li input", "Returns policy");
  await page.keyboard.press("Enter");
  await page.waitForFunction(() => document.querySelector("#doc-list li .title")?.textContent === "Returns policy");
  const reindexed = page.waitForResponse((r) => /\/reindex\/$/.test(r.url()));
  const relisted = page.waitForResponse((r) => r.url().endsWith("/api/documents/") && r.request().method() === "GET");
  await page.click('#doc-list li button:has-text("Re-index")');
  await reindexed;
  await relisted;
  // while a document is being indexed its buttons are disabled (and the list refreshes every 2 s): wait until done
  await page.waitForFunction(() => {
    const li = document.querySelector("#doc-list li");
    return li && /passage/.test(li.innerText) && !/Indexing/.test(li.innerText) && !li.querySelector('button[aria-label^="Delete"]').disabled;
  });
  await page.click('#doc-list li button:has-text("Delete")');
  await page.click('#doc-list li button:has-text("Sure")');
  await page.waitForFunction(() => document.querySelectorAll("#doc-list li").length === 0);
  await page.context().close();
});

test("signing out revokes the token on the server", async () => {
  const { page, token } = await signedIn();
  await page.click("#logout-btn");
  await page.waitForSelector("#auth", { state: "visible" });
  const status = await page.evaluate(async (t) => (await fetch("/api/documents/", { headers: { Authorization: `Token ${t}` } })).status, token);
  assert.equal(status, 401);
  await page.context().close();
});

// The page must fit the screen at every width, signed out and signed in: no sideways scroll, and the controls a
// phone user needs (the top-bar buttons and Send) fully on screen.
for (const width of WIDTHS) {
  test(`the page fits a ${width}px screen`, async () => {
    const out = await newPage(width, 700);
    const signedOut = await out.evaluate(() => document.documentElement.scrollWidth <= document.documentElement.clientWidth);
    assert.ok(signedOut, "the sign-in page scrolls sideways");
    await out.context().close();

    const { page } = await signedIn(width, 700);
    await page.waitForTimeout(300);
    const result = await page.evaluate(() => {
      const root = document.documentElement;
      const inside = (el) => { const b = el.getBoundingClientRect(); return b.left >= -0.5 && b.right <= root.clientWidth + 0.5; };
      return {
        noSidewaysScroll: root.scrollWidth <= root.clientWidth,
        topbarButtonsVisible: [...document.querySelectorAll(".topbar button")].filter((b) => b.offsetParent !== null).every(inside),
        sendVisible: inside(document.querySelector("#send")),
        inputVisible: inside(document.querySelector("#input")),
      };
    });
    assert.deepEqual(result, { noSidewaysScroll: true, topbarButtonsVisible: true, sendVisible: true, inputVisible: true });
    await page.context().close();
  });
}

test("no unexpected errors were logged by any page", async () => {
  assert.deepEqual(consoleProblems, []);
});
