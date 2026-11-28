import { test, expect, type Page } from "@playwright/test";
import { Buffer } from "node:buffer";
import { createHash } from "node:crypto";
import { asset, BUCKET, SHA, TRIAL, triangleGlb } from "../tests/fixture";

const cors = { "access-control-allow-origin": "*", "access-control-expose-headers": "Link, Content-Length" };
const buffer = Buffer.from(triangleGlb());
const second = Buffer.from(triangleGlb({ extras: { variant: "b" } }));
const jobs = [asset("job-a"), asset("job-b", "sprint3d",
  createHash("sha256").update(second).digest("hex"), second.byteLength), asset("job-c")];

async function mockBucket(page: Page, options: { bad?: string; delay?: string } = {}) {
  const requests: string[] = [];
  const tree = "https://huggingface.co/api/buckets/" + BUCKET + "/tree";
  const rows = jobs.map((job, i) => ({
    type: "file", path: "sprint3d/jobs/" + job.job_id + ".json", size: 300,
    uploadedAt: "2026-01-0" + (i + 1) + "T00:00:00Z",
  }));
  await page.route("https://huggingface.co/**", async route => {
    const url = new URL(route.request().url());
    const full = url.origin + url.pathname;
    const json = (value: unknown, headers: Record<string, string> = {}) =>
      route.fulfill({ status: 200, contentType: "application/json", headers: { ...cors, ...headers }, body: JSON.stringify(value) });
    if (full === tree + "/sprint3d/jobs") {
      if (url.searchParams.get("cursor")) return json(rows.slice(1));
      return json(rows.slice(0, 1), { link: "<" + tree + "/sprint3d/jobs?cursor=next>; rel=\"next\"" });
    }
    if (full === tree + "/sprint3d/trials") return json([{ type: "directory", path: TRIAL, size: 0 }]);
    if (full === tree + "/" + TRIAL + "/jobs") return json([
      { type: "file", path: TRIAL + "/jobs/trial-a.json", size: 300 },
    ]);
    if (full.endsWith("/jobs/trial-a.json")) return json(asset("trial-a", TRIAL));
    const job = jobs.find(item => full.endsWith("/jobs/" + item.job_id + ".json"));
    if (job) return json(options.bad === job.job_id ? { ...job, url: "https://example.com/wrong.glb" } : job);
    if (full.endsWith(".glb")) {
      requests.push(full);
      if (options.delay && full.includes(options.delay)) {
        await new Promise(resolve => setTimeout(resolve, 900));
      }
      // The stale request can be cancelled by the browser before its response.
      try {
        await route.fulfill({ status: 200, contentType: "model/gltf-binary", headers: cors, body: full === jobs[1].url ? second : buffer });
      } catch {
        if (!options.delay || !full.includes(options.delay)) throw new Error("Unexpected GLB fulfil failure");
      }
      return;
    }
    await route.fulfill({ status: 404, headers: cors, body: "not found" });
  });
  return requests;
}

test("auto-select latest, pagination, rendering, mode switches and same-SHA reuse", async ({ page }) => {
  const requests = await mockBucket(page);
  await page.goto("/");
  await expect(page.locator("#count")).toHaveText("4 / 4 件");
  await expect(page.locator("#scope")).toHaveValue("all");
  await expect(page.locator("#overlay")).toBeHidden();
  await expect(page.locator("#original")).toHaveAttribute("href", jobs[2].url);
  expect(requests).toEqual([jobs[2].url]);
  await page.locator("#search").fill("job-a");
  await expect(page.locator("#count")).toHaveText("1 / 4 件");
  await page.getByRole("button", { name: /job-a/ }).click();
  await expect(page.locator("#overlay")).toBeHidden();
  await expect(page.locator("#metadata")).toContainText("三角面数");
  await expect(page.locator("#view-status")).toContainText("1 triangles");
  await expect(page.locator("#viewport canvas")).toHaveCount(1);
  for (const mode of ["clay", "wire", "normal", "pbr"]) {
    const button = page.locator("[data-mode=" + mode + "]");
    await button.click();
    await expect(button).toHaveAttribute("aria-pressed", "true");
  }
  await expect(page.locator("#original")).toHaveAttribute("href", jobs[0].url);
  const downloadPromise = page.waitForEvent("download");
  await page.locator("#screenshot").click();
  const download = await downloadPromise;
  expect(download.suggestedFilename()).toBe("job-a.png");
  await page.locator("#search").clear();
  await page.getByRole("button", { name: /job-c/ }).click();
  await expect(page.locator("#overlay")).toBeHidden();
  await expect(page.locator("#original")).toHaveAttribute("href", jobs[2].url);
  expect(requests).toHaveLength(1);
  await page.getByRole("button", { name: /job-b/ }).click();
  await expect(page.locator("#overlay")).toBeHidden();
  await expect(page.locator("#original")).toHaveAttribute("href", jobs[1].url);
  expect(requests).toHaveLength(2);
  await expect(page.locator("#viewport canvas")).toHaveCount(1);
});

test("all collection retains filter when choosing a trial model", async ({ page }) => {
  await mockBucket(page);
  await page.goto("/#job=job-a");
  await expect(page.locator("#count")).toHaveText("4 / 4 件");
  await page.locator('[data-job="trial-a"]').click();
  await expect(page.locator("#scope")).toHaveValue("all");
  await expect(page.locator("#overlay")).toBeHidden();
  await expect(page.locator("#original")).toHaveAttribute("href", asset("trial-a", TRIAL).url);
  await page.locator("#scope").selectOption("sprint3d");
  await expect(page.locator("#count")).toHaveText("3 / 3 件");
});

test("trial share link selects only the trial namespace", async ({ page }) => {
  const requests = await mockBucket(page);
  await page.goto("/#scope=" + encodeURIComponent(TRIAL) + "&job=trial-a");
  await expect(page.locator("#scope")).toHaveValue(TRIAL);
  await expect(page.locator("#overlay")).toBeHidden();
  await expect(page.locator("#metadata")).toContainText("trial-a");
  expect(requests).toEqual([asset("trial-a", TRIAL).url]);
});

test("invalid index blocks model fetching and original link", async ({ page }) => {
  const requests = await mockBucket(page, { bad: "job-a" });
  await page.goto("/#job=job-a");
  await expect(page.locator("#overlay-title")).toHaveText("无法预览作品");
  await expect(page.locator("#overlay-detail")).toContainText("receipt");
  await expect(page.locator("#original")).toHaveAttribute("aria-disabled", "true");
  expect(requests).toHaveLength(0);
});

test("rapid switching does not allow an older GLB to replace the current model", async ({ page }) => {
  const requests = await mockBucket(page, { delay: SHA });
  await page.goto("/#job=job-a");
  await expect(page.locator("#count")).toHaveText("4 / 4 件");
  await expect.poll(() => requests.length).toBe(1);
  await page.getByRole("button", { name: /job-b/ }).click();
  await expect(page.locator("#overlay")).toBeHidden();
  await expect(page.locator("#original")).toHaveAttribute("href", jobs[1].url);
  await expect(page.locator("#metadata")).toContainText(jobs[1].sha256);
  await expect(page.locator("#viewport canvas")).toHaveCount(1);
  expect(requests).toEqual([jobs[0].url, jobs[1].url]);
});

async function report(page: Page, selector: string) {
  const data = await page.locator(selector).getAttribute("data-report");
  if (!data) throw new Error("Missing diagnostic report");
  return JSON.parse(data);
}

test("load timing, adaptive quality, idle rendering and repeated disposal", async ({ page }) => {
  await mockBucket(page);
  await page.goto("/#job=job-a");
  await expect(page.locator("#overlay")).toBeHidden();
  const load = await report(page, "#load-metrics");
  expect(load.reused).toBe(false);
  for (const field of ["indexMs", "queueMs", "transferMs", "firstByteMs", "decodeMs",
    "prepareMs", "firstRenderMs", "selectionMs"]) {
    expect(Number.isFinite(load[field])).toBe(true);
    expect(load[field]).toBeGreaterThanOrEqual(0);
  }
  expect(load.selectionMs).toBeGreaterThanOrEqual(load.totalMs);
  const canvas = page.locator("#viewport canvas");
  await expect(canvas).toHaveCount(1);
  const baseline = await report(page, "#render-metrics");
  expect(baseline.drawCalls).toBeGreaterThan(0);
  expect(baseline.geometries).toBeGreaterThan(0);
  await page.locator("#lighting").selectOption("cinematic");
  await page.locator("#camera").selectOption("top");
  await page.locator("#quality").selectOption("low");
  await expect.poll(async () => (await report(page, "#render-metrics")).pixelRatio)
    .toBeLessThan(baseline.pixelRatio);
  await page.locator("#quality").selectOption("auto");
  await page.locator("#rotate").check();
  await expect.poll(async () => (await report(page, "#render-metrics")).mode).toBe("rotating");
  await expect.poll(async () => (await report(page, "#render-metrics")).frames)
    .toBeGreaterThan(baseline.frames + 2);
  await page.locator("#rotate").uncheck();
  await expect.poll(async () => (await report(page, "#render-metrics")).mode).toBe("idle");
  await expect.poll(async () => (await report(page, "#render-metrics")).pixelRatio)
    .toBeCloseTo(baseline.pixelRatio, 2);
  const settled = await report(page, "#render-metrics");
  // No perpetual requestAnimationFrame work in a stationary scene.
  await page.waitForTimeout(600);
  expect((await report(page, "#render-metrics")).frames).toBe(settled.frames);
  for (let i = 0; i < 6; i++) {
    const id = i % 2 === 0 ? "job-b" : "job-a";
    await page.getByRole("button", { name: new RegExp(id) }).click();
    await expect(page.locator("#overlay")).toBeHidden();
    await expect(page.locator("#metadata")).toContainText(id);
    await expect(canvas).toHaveCount(1);
    const current = await report(page, "#render-metrics");
    expect(current.geometries).toBeLessThanOrEqual(baseline.geometries + 1);
    expect(current.textures).toBeLessThanOrEqual(baseline.textures + 1);
  }
  await page.getByRole("button", { name: /job-c/ }).click();
  await expect(page.locator("#overlay")).toBeHidden();
  expect((await report(page, "#load-metrics")).reused).toBe(true);
  expect((await report(page, "#load-metrics")).transferMs).toBe(0);
  await page.locator("#diagnostics summary").click();
  const downloadPromise = page.waitForEvent("download");
  await page.locator("#export-diagnostics").click();
  expect((await downloadPromise).suggestedFilename()).toBe("sprint3d-job-c-diagnostics.json");
});

test("SSE updates do not replace the loaded model or create another renderer", async ({ page }) => {
  const requests = await mockBucket(page);
  await page.addInitScript(() => {
    class StubSource {
      listeners = new Map<string, (event: MessageEvent) => void>();
      constructor() { (window as any).__galleryStream = this; }
      addEventListener(type: string, listener: (event: MessageEvent) => void) {
        this.listeners.set(type, listener);
      }
      close() {}
      emit(type: string, payload: unknown) {
        this.listeners.get(type)?.(new MessageEvent(type, { data: JSON.stringify(payload) }));
      }
    }
    Object.defineProperty(window, "EventSource", { value: StubSource, configurable: true });
  });
  await page.goto("/#job=job-a");
  await expect(page.locator("#overlay")).toBeHidden();
  await expect(page.locator("#live")).toBeChecked();
  await page.evaluate(() => (window as any).__galleryStream.emit("ready", { cursor: "one" }));
  await expect(page.locator("#connection")).toHaveText("Live");
  await expect(page.locator("#list-status")).toContainText("已读取");
  await page.evaluate(() => {
    for (let i = 0; i < 20; i++) {
      (window as any).__galleryStream.emit("changes", {
        cursor: String(i), changes: [{ path: "sprint3d/jobs/job-b.json", op: "update" }],
      });
    }
  });
  await expect(page.locator("#metadata")).toContainText("job-a");
  await expect(page.locator("#viewport canvas")).toHaveCount(1);
  // Wait until the coalesced refresh is dispatched before checking transfer count.
  await page.waitForTimeout(1000);
  await expect(page.locator("#list-status")).toContainText("已读取");
  expect(requests).toHaveLength(1);
  await page.locator("#live").uncheck();
  await expect(page.locator("#connection")).toHaveText("Manual");
});

test("WebGL context restoration rebuilds lighting and renders the current model", async ({ page }) => {
  await mockBucket(page);
  await page.goto("/#job=job-a");
  await expect(page.locator("#overlay")).toBeHidden();
  const before = await report(page, "#render-metrics");
  const supported = await page.evaluate(() => {
    const canvas = document.querySelector<HTMLCanvasElement>("#viewport canvas");
    const extension = canvas?.getContext("webgl2")?.getExtension("WEBGL_lose_context");
    if (!extension) return false;
    (window as any).__galleryLoss = extension;
    return true;
  });
  test.skip(!supported, "WEBGL_lose_context is not exposed by this browser");
  await page.evaluate(() => (window as any).__galleryLoss.loseContext());
  await expect(page.locator("#context-status")).toContainText("WebGL context lost");
  await expect(page.locator("#screenshot")).toBeDisabled();
  await page.evaluate(() => (window as any).__galleryLoss.restoreContext());
  await expect(page.locator("#context-status")).toBeHidden();
  await expect(page.locator("#screenshot")).toBeEnabled();
  await expect.poll(async () => (await report(page, "#render-metrics")).frames).toBeGreaterThan(before.frames);
  await expect(page.locator("#viewport canvas")).toHaveCount(1);
  await expect(page.locator("#metadata")).toContainText("job-a");
});
