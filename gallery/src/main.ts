import "./style.css";
import { bucketName, DEFAULT_BUCKET, PRODUCTION, listJobs, listTrials, listAllJobs, readIndex,
  parseLocation, locationHash, RequestGate, followBucket, cloudOrigin, type Asset, type JobEntry, type TransferMode } from "./assets";
import { Viewer, type ModelStats, type ViewMode, type LoadTimings, type RenderMetrics,
  type Lighting, type Quality, type CameraPreset } from "./viewer";

function el<T extends HTMLElement>(id: string): T {
  const node = document.getElementById(id);
  if (!node) throw new Error("Missing element: " + id);
  return node as T;
}
const ui = {
  scope: el<HTMLSelectElement>("scope"), search: el<HTMLInputElement>("search"),
  refresh: el<HTMLButtonElement>("refresh"), live: el<HTMLInputElement>("live"),
  connection: el("connection"), count: el("count"), listStatus: el("list-status"),
  jobs: el("jobs"), more: el<HTMLButtonElement>("more"), viewport: el("viewport"),
  stage: el("stage"), overlay: el("overlay"), title: el("overlay-title"),
  detail: el("overlay-detail"), progress: el<HTMLProgressElement>("progress"),
  retry: el<HTMLButtonElement>("retry"), contextStatus: el("context-status"),
  viewStatus: el("view-status"), metadata: el<HTMLDListElement>("metadata"),
  share: el<HTMLButtonElement>("share"), screenshot: el<HTMLButtonElement>("screenshot"),
  original: el<HTMLAnchorElement>("original"), notice: el("notice"),
  grid: el<HTMLInputElement>("grid"), rotate: el<HTMLInputElement>("rotate"),
  background: el<HTMLSelectElement>("background"), exposure: el<HTMLInputElement>("exposure"),
  exposureValue: el("exposure-value"), reset: el<HTMLButtonElement>("reset"),
  fullscreen: el<HTMLButtonElement>("fullscreen"),
  lighting: el<HTMLSelectElement>("lighting"), quality: el<HTMLSelectElement>("quality"),
  transport: el<HTMLSelectElement>("transport"),
  camera: el<HTMLSelectElement>("camera"), metricsLoad: el<HTMLDListElement>("load-metrics"),
  metricsRender: el<HTMLDListElement>("render-metrics"), diagnostics: el("diagnostics"),
  exportDiagnostics: el<HTMLButtonElement>("export-diagnostics"), frameStatus: el("frame-status"),
};
const errorText = (error: unknown) => error instanceof Error ? error.message : String(error);
const bytes = (size: number) => (size / 1_000_000).toFixed(2) + " MB";
const number = (value: number) => value.toLocaleString("en-US");
let bucket = DEFAULT_BUCKET;
let configurationError: string | null = null;
try { bucket = bucketName(import.meta.env.VITE_HF_BUCKET || DEFAULT_BUCKET); }
catch (error) { configurationError = errorText(error); }
const hasCloudProxy = Boolean(cloudOrigin());
if (!hasCloudProxy) {
  ui.transport.value = "hf";
  ui.transport.disabled = true;
}
const sourceName = (source: string) => source === "hf" ? "HF 直连" : "Cloudflare";
el("bucket-name").textContent = bucket;
el<HTMLAnchorElement>("bucket-link").href = "https://huggingface.co/buckets/" + bucket;

const listGate = new RequestGate();
const selectionGate = new RequestGate();
const ALL = "all";
let scope = PRODUCTION;
let collection = ALL;
let entries: JobEntry[] = [];
let trialScopes: string[] = [];
let selected: string | null = null;
let activeAsset: Asset | null = null;
let activeStats: ModelStats | null = null;
let limit = 60;
let stopFollowing: (() => void) | undefined;
let viewer: Viewer | null = null;
let viewerError: string | null = null;
let selectionError: string | null = null;
let refreshingScope: string | null = null;
let refreshAgain = false;
// Select one latest asset on initial local entry or namespace change, never on polling.
let autoSelectLatest = false;
let listMs: number | null = null;
let indexMs: number | null = null;
let lastLoad: (LoadTimings & { selectionMs: number }) | null = null;
let renderMetrics: RenderMetrics | null = null;
const milliseconds = (value: number | null | undefined) =>
  value == null ? "—" : value >= 1000 ? (value / 1000).toFixed(2) + " s" : value.toFixed(1) + " ms";

function metricRows(target: HTMLElement, rows: [string, string][]) {
  const fragment = document.createDocumentFragment();
  for (const [label, value] of rows) {
    const dt = document.createElement("dt"), dd = document.createElement("dd");
    dt.textContent = label;
    dd.textContent = value;
    fragment.append(dt, dd);
  }
  target.replaceChildren(fragment);
}

function renderLoadMetrics() {
  const t = lastLoad;
  metricRows(ui.metricsLoad, [
    ["列表读取", milliseconds(listMs)], ["任务索引", milliseconds(indexMs)],
    ["解码排队", milliseconds(t?.queueMs)], ["首个数据块", milliseconds(t?.firstByteMs)],
    ["传输与格式校验", t?.reused ? "复用当前模型" : milliseconds(t?.transferMs)],
    ["传输路径", t?.attempts.map(a => sourceName(a.source)).join(" → ") || "—"],
    ["CDN 缓存", t?.attempts.filter(a => a.source === "cloudflare").map(a => a.cacheStatus ?? "UNKNOWN").join(" / ") || "—"],
    ["实际接收", t?.attempts.length ? bytes(t.attempts.reduce((sum, a) => sum + a.bytes, 0)) : "—"],
    ["GLB 解析", milliseconds(t?.decodeMs)], ["场景准备", milliseconds(t?.prepareMs)],
    ["首次渲染提交", t?.reused ? "无需重建" : milliseconds(t?.firstRenderMs)],
    ["选择至可渲染", milliseconds(t?.selectionMs)],
  ]);
  ui.metricsLoad.dataset.report = JSON.stringify({ listMs, indexMs, ...t });
}

function renderFrameMetrics(metrics: RenderMetrics) {
  renderMetrics = metrics;
  ui.metricsRender.dataset.report = JSON.stringify(metrics);
  if ((ui.diagnostics as HTMLDetailsElement).open) metricRows(ui.metricsRender, [
    ["帧节奏", metrics.fps == null ? "按需 / 等待采样" : metrics.fps.toFixed(1) + " FPS"],
    ["最近 CPU 提交", milliseconds(metrics.frameMs)],
    ["Draw calls", number(metrics.drawCalls)], ["绘制三角面", number(metrics.triangles)],
    ["Geometry / Texture", metrics.geometries + " / " + metrics.textures],
    ["渲染分辨率", metrics.width + " × " + metrics.height],
    ["Pixel ratio", metrics.pixelRatio.toFixed(2)], ["累计提交帧", number(metrics.frames)],
  ]);
  ui.frameStatus.textContent = metrics.mode === "idle" ? "按需渲染" :
    metrics.fps == null ? "交互中" : metrics.fps.toFixed(1) + " FPS";
}

function downloadBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 30_000);
}

try {
  viewer = new Viewer(ui.viewport, message => {
    ui.contextStatus.textContent = message ?? "";
    ui.contextStatus.hidden = !message;
    ui.screenshot.disabled = !!message || !activeStats;
  }, renderFrameMetrics);
} catch (error) {
  viewerError = errorText(error);
  ui.contextStatus.textContent = "无法初始化 WebGL：" + viewerError;
  ui.contextStatus.hidden = false;
}

function overlay(title: string, detail = "", percent: number | null = null, retry = false) {
  ui.overlay.hidden = false;
  ui.title.textContent = title;
  ui.detail.textContent = detail;
  ui.progress.hidden = percent === null;
  ui.progress.value = percent ?? 0;
  ui.retry.hidden = !retry;
}

function syncScopes() {
  const scopes = [...new Set([ALL, PRODUCTION, ...trialScopes, scope])];
  ui.scope.replaceChildren(...scopes.map(value => {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = value === ALL ? "全部作品" : value === PRODUCTION ? "正式作品" : value.slice("sprint3d/trials/".length);
    return option;
  }));
  ui.scope.value = collection;
}

function renderJobs() {
  const query = ui.search.value.trim().toLowerCase();
  const visible = entries.filter(entry => (entry.id + " " + entry.scope).toLowerCase().includes(query));
  ui.count.textContent = visible.length + " / " + entries.length + " 件";
  ui.more.hidden = visible.length <= limit;
  const fragment = document.createDocumentFragment();
  for (const entry of visible.slice(0, limit)) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "job";
    button.setAttribute("aria-pressed", String(selected === entry.id && scope === entry.scope));
    button.title = entry.id;
    button.dataset.job = entry.id;
    button.dataset.scope = entry.scope;
    const icon = document.createElement("span");
    icon.className = "job-icon";
    icon.textContent = "◇";
    icon.setAttribute("aria-hidden", "true");
    const label = document.createElement("span");
    label.className = "job-label";
    const name = document.createElement("strong");
    name.textContent = entry.id;
    const sub = document.createElement("small");
    sub.textContent = (entry.scope === PRODUCTION ? "正式" : entry.scope.split("/").pop()) + " · " + (entry.uploadedAt ? new Date(entry.uploadedAt).toLocaleString() : "已发布索引");
    label.append(name, sub);
    button.append(icon, label);
    button.addEventListener("click", () => navigate(entry.scope, entry.id));
    fragment.append(button);
  }
  const focusedJob = document.activeElement instanceof HTMLElement
    ? document.activeElement.dataset.job + "|" + document.activeElement.dataset.scope : undefined;
  const scrollHost = ui.jobs.closest(".collection");
  const scrollTop = scrollHost?.scrollTop ?? 0;
  ui.jobs.replaceChildren(fragment);
  if (focusedJob) {
    [...ui.jobs.querySelectorAll<HTMLButtonElement>(".job")]
      .find(button => button.dataset.job + "|" + button.dataset.scope === focusedJob)?.focus({ preventScroll: true });
  }
  if (scrollHost) scrollHost.scrollTop = scrollTop;
}

function updateSelection() {
  for (const button of ui.jobs.querySelectorAll<HTMLButtonElement>(".job")) {
    button.setAttribute("aria-pressed", String(button.dataset.job === selected && button.dataset.scope === scope));
  }
}

function renderDetails() {
  const rows: [string, string][] = activeAsset ? [
    ["任务 ID", activeAsset.job_id],
    ["原件大小", bytes(activeAsset.size)],
    ["归档空间", scope],
    ["上传时间", (() => {
      const date = entries.find(entry => entry.id === activeAsset?.job_id && entry.scope === scope)?.uploadedAt;
      return date ? new Date(date).toLocaleString() : "—";
    })()],
    ["模型 Release", activeAsset.release],
    ["SHA-256", activeAsset.sha256],
    ["索引状态", "已发布 · v1"],
  ] : [["状态", selectionError ?? (selected ? "正在读取任务索引" : "尚未选择作品")]];
  if (activeStats) rows.push(
    ["Mesh", number(activeStats.meshes)], ["顶点数（估算）", number(activeStats.vertices)],
    ["三角面数（估算）", number(activeStats.triangles)], ["纹理", number(activeStats.textures)],
    ["最大纹理", activeStats.maxTexture], ["原始包围盒", activeStats.dimensions]);
  if (activeAsset && selectionError) rows.push(["预览状态", selectionError]);
  const fragment = document.createDocumentFragment();
  for (const [key, value] of rows) {
    const dt = document.createElement("dt");
    dt.textContent = key;
    const dd = document.createElement("dd");
    dd.textContent = value;
    dd.title = value;
    fragment.append(dt, dd);
  }
  ui.metadata.replaceChildren(fragment);
  ui.share.disabled = selected === null;
  ui.screenshot.disabled = !activeStats || !ui.contextStatus.hidden;
  if (activeAsset) {
    ui.original.href = activeAsset.url;
    ui.original.removeAttribute("aria-disabled");
  } else {
    ui.original.removeAttribute("href");
    ui.original.setAttribute("aria-disabled", "true");
  }
}

async function refresh() {
  if (configurationError) {
    ui.listStatus.textContent = configurationError;
    return;
  }
  // A stream burst must not continually abort a slow listing. Coalesce one
  // trailing refresh; changing the namespace still cancels the old request.
  if (refreshingScope === collection) { refreshAgain = true; return; }
  const request = listGate.begin();
  const requestedScope = collection;
  refreshingScope = collection;
  refreshAgain = false;
  const started = performance.now();
  ui.refresh.disabled = true;
  ui.listStatus.textContent = "正在读取云端索引…";
  // Trial discovery is auxiliary; it must not delay the production list.
  const trialLookup = requestedScope === ALL ? Promise.resolve() : listTrials(bucket, request.signal).then(scopes => {
    if (request.current()) { trialScopes = scopes; syncScopes(); }
  }).catch(() => {
    // Direct trial share links still work; manual refresh retries discovery.
  });
  try {
    const all = requestedScope === ALL ? await listAllJobs(bucket, request.signal) : null;
    const next = all ? all.entries : await listJobs(bucket, requestedScope, request.signal);
    if (!request.current() || collection !== requestedScope) return;
    if (all) { trialScopes = all.scopes; syncScopes(); }
    const removed = selected !== null && entries.some(e => e.id === selected && e.scope === scope) &&
      !next.some(e => e.id === selected && e.scope === scope);
    entries = next;
    listMs = performance.now() - started;
    renderLoadMetrics();
    ui.listStatus.textContent = next.length ? "已读取云端任务索引" :
      "此归档空间暂无已发布作品";
    renderJobs();
    renderDetails();
    if (removed) {
      navigate(scope, null);
      ui.notice.textContent = "该作品索引已从云端移除。";
    } else if (autoSelectLatest && selected === null && next.length) {
      autoSelectLatest = false;
      scope = next[0].scope;
      history.replaceState(null, "", location.pathname + location.search + galleryHash(scope, next[0].id));
      void choose(next[0].id);
    }
  } catch (error) {
    if (request.current()) ui.listStatus.textContent =
      "读取失败，保留上次列表。请刷新或检查 HF 网络 / CORS：" + errorText(error);
  } finally {
    await trialLookup;
    if (request.current()) {
      refreshingScope = null;
      ui.refresh.disabled = false;
      if (refreshAgain) { refreshAgain = false; void refresh(); }
    }
  }
}

async function choose(id: string | null) {
  const request = selectionGate.begin();
  const requestedScope = scope;
  const started = performance.now();
  selected = id;
  if (id) autoSelectLatest = false;
  activeAsset = null;
  activeStats = null;
  selectionError = null;
  indexMs = null;
  lastLoad = null;
  ui.notice.textContent = "";
  updateSelection();
  renderDetails();
  renderLoadMetrics();
  if (!id) {
    viewer?.clear();
    overlay("选择一个云端作品", autoSelectLatest ? "正在读取索引，随后自动打开最新作品。" : "点击左侧作品即可预览。");
    ui.viewStatus.textContent = "未加载作品";
    return;
  }
  overlay("读取任务索引", id);
  ui.viewStatus.textContent = "读取索引";
  try {
    if (configurationError) throw new Error(configurationError);
    const indexStart = performance.now();
    const asset = await readIndex(bucket, requestedScope, id, request.signal);
    if (!request.current()) return;
    indexMs = performance.now() - indexStart;
    activeAsset = asset;
    renderDetails();
    renderLoadMetrics();
    if (!viewer) throw new Error(viewerError ?? "WebGL unavailable");
    overlay("准备加载模型", bytes(asset.size), 0);
    let lastProgressAt = -Infinity;
    let transferStart = performance.now(), startBytes = 0, lastAttempt = -1, lastReceived = 0;
    const { stats, timings } = await viewer.load(asset, request.signal, progress => {
      if (!request.current()) return;
      if (progress.stage === "download") {
        const now = performance.now();
        const switched = progress.attempt !== lastAttempt || progress.received < lastReceived;
        if (switched) {
          transferStart = now;
          startBytes = progress.received;
          lastAttempt = progress.attempt;
        }
        lastReceived = progress.received;
        // Keep the network reader fast; always show a route switch immediately.
        if (!switched && progress.received > 0 && progress.received < progress.total && now - lastProgressAt < 120) return;
        lastProgressAt = now;
        const elapsed = (now - transferStart) / 1000;
        const speed = elapsed > 0.1 ? (progress.received - startBytes) / elapsed : 0;
        const rate = speed > 0 ? " · " + (speed / 1_000_000).toFixed(1) + " MB/s" : "";
        const eta = speed > 0 && progress.received < progress.total
          ? " · 约 " + Math.ceil((progress.total - progress.received) / speed) + " s" : "";
        const source = sourceName(progress.source);
        const retry = progress.attempt ? " · " + (startBytes > 0 ? "续传" : "重试") : "";
        overlay("读取云端 GLB · " + source + retry,
          bytes(progress.received) + " / " + bytes(progress.total) + rate + eta,
          100 * progress.received / progress.total);
        ui.viewStatus.textContent = "传输 GLB · " + source;
      } else if (progress.stage === "decode") {
        overlay("解析模型与纹理", "正在构建 WebGL 场景…");
        ui.viewStatus.textContent = "解析 GLB";
      } else {
        overlay("准备首帧", "提交材质、几何与纹理…");
        ui.viewStatus.textContent = "首帧渲染";
      }
    }, ui.transport.value as TransferMode);
    if (!request.current()) return;
    activeStats = stats;
    lastLoad = { ...timings, selectionMs: performance.now() - started };
    if (!timings.reused) ui.camera.value = "perspective";
    renderDetails();
    renderLoadMetrics();
    ui.overlay.hidden = true;
    ui.viewStatus.textContent = number(stats.triangles) + " triangles · " + bytes(asset.size);
  } catch (error) {
    if (!request.current()) return;
    viewer?.clear();
    selectionError = errorText(error);
    renderDetails();
    overlay("无法预览作品", selectionError + (activeAsset ? " · 可以重试，或打开索引中的原件。" : " · 请检查索引后重试。"), null, true);
    ui.viewStatus.textContent = "加载失败";
  }
}

function galleryHash(nextScope: string, job: string | null) {
  const params = new URLSearchParams(locationHash(nextScope, job).replace(/^#/, ""));
  params.set("collection", collection === ALL ? ALL : nextScope);
  return params.size ? "#" + params.toString() : "";
}

function applyRoute(initial = false) {
  const route = parseLocation(location.hash);
  const params = new URLSearchParams(location.hash.replace(/^#/, ""));
  const nextCollection = params.get("collection") === ALL || !params.has("scope") && params.get("collection") !== PRODUCTION
    ? ALL : route.scope;
  const changed = nextCollection !== collection;
  const selectionChanged = route.scope !== scope || selected !== route.job;
  if (initial || changed || route.job) autoSelectLatest = Boolean(!hasCloudProxy && !route.job && (initial || changed));
  collection = nextCollection;
  scope = route.scope;
  if (changed) {
    listGate.cancel();
    entries = [];
    listMs = null;
    refreshingScope = null;
    refreshAgain = false;
    renderLoadMetrics();
    limit = 60;
    ui.search.value = "";
    renderJobs();
  }
  syncScopes();
  if (initial || changed || selectionChanged) void choose(route.job);
  if (initial || changed) void refresh();
}

function navigate(nextScope: string, job: string | null) {
  const hash = galleryHash(nextScope, job);
  if (hash === location.hash) {
    if (job && selectionError) void choose(job);
    return;
  }
  history.pushState(null, "", location.pathname + location.search + hash);
  applyRoute();
}

ui.scope.addEventListener("change", () => {
  const value = ui.scope.value;
  const nextScope = value === ALL ? PRODUCTION : value;
  const params = new URLSearchParams(locationHash(nextScope, null).replace(/^#/, ""));
  params.set("collection", value);
  history.pushState(null, "", location.pathname + location.search + "#" + params.toString());
  applyRoute();
});
ui.search.addEventListener("input", () => { limit = 60; renderJobs(); });
ui.more.addEventListener("click", () => { limit += 60; renderJobs(); });
ui.refresh.addEventListener("click", () => { void refresh(); });
ui.retry.addEventListener("click", () => { void choose(selected); });
window.addEventListener("hashchange", () => applyRoute());
window.addEventListener("popstate", () => applyRoute());
function syncLive() {
  stopFollowing?.();
  stopFollowing = undefined;
  if (ui.live.checked && !configurationError) {
    try {
      stopFollowing = followBucket(bucket, () => { void refresh(); },
        status => { ui.connection.textContent = status; });
    } catch (error) {
      ui.live.checked = false;
      ui.connection.textContent = "Manual";
      ui.notice.textContent = errorText(error);
    }
  }
}
ui.live.addEventListener("change", syncLive);
for (const button of document.querySelectorAll<HTMLButtonElement>("[data-mode]")) {
  button.addEventListener("click", () => {
    const mode = button.dataset.mode as ViewMode;
    viewer?.setMode(mode);
    for (const candidate of document.querySelectorAll<HTMLButtonElement>("[data-mode]")) {
      candidate.setAttribute("aria-pressed", String(candidate === button));
    }
  });
}
ui.grid.addEventListener("change", () => viewer?.setGrid(ui.grid.checked));
ui.rotate.addEventListener("change", () => viewer?.setRotation(ui.rotate.checked));
ui.background.addEventListener("change", () => viewer?.setBackground(ui.background.value));
ui.exposure.addEventListener("input", () => {
  const value = Number(ui.exposure.value);
  ui.exposureValue.textContent = value.toFixed(2);
  viewer?.setExposure(value);
});
ui.lighting.addEventListener("change", () => viewer?.setLighting(ui.lighting.value as Lighting));
ui.quality.addEventListener("change", () => viewer?.setQuality(ui.quality.value as Quality));
ui.transport.addEventListener("change", () => {
  // An explicit source change is a fresh load, not the in-memory model reuse path.
  if (selected) { viewer?.clear(); void choose(selected); }
});
ui.camera.addEventListener("change", () => viewer?.resetCamera(ui.camera.value as CameraPreset));
ui.reset.addEventListener("click", () => {
  ui.camera.value = "perspective";
  viewer?.resetCamera();
});
ui.diagnostics.addEventListener("toggle", () => {
  if (renderMetrics) renderFrameMetrics(renderMetrics);
});
ui.exportDiagnostics.addEventListener("click", () => {
  const report = {
    version: 1, capturedAt: new Date().toISOString(), bucket, scope, job: selected,
    sha256: activeAsset?.sha256 ?? null, size: activeAsset?.size ?? null,
    load: { listMs, indexMs, ...lastLoad }, model: activeStats, renderer: renderMetrics,
    settings: { lighting: ui.lighting.value, quality: ui.quality.value, camera: ui.camera.value, transport: ui.transport.value },
    error: selectionError,
  };
  downloadBlob(new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }),
    "sprint3d-" + (selected ?? "gallery") + "-diagnostics.json");
});
ui.fullscreen.addEventListener("click", async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await ui.stage.requestFullscreen();
  } catch (error) { ui.notice.textContent = errorText(error); }
});
document.addEventListener("fullscreenchange", () => {
  ui.fullscreen.textContent = document.fullscreenElement ? "退出全屏" : "全屏";
});
ui.share.addEventListener("click", async () => {
  if (!selected) return;
  const url = new URL(location.href);
  url.hash = galleryHash(scope, selected);
  try {
    await navigator.clipboard.writeText(url.href);
    ui.notice.textContent = "已复制作品链接";
  } catch { window.prompt("复制作品链接", url.href); }
});
ui.screenshot.addEventListener("click", async () => {
  if (!viewer || !selected || !activeStats) return;
  const id = selected;
  try {
    const blob = await viewer.screenshot();
    downloadBlob(blob, id + ".png");
  } catch (error) { ui.notice.textContent = errorText(error); }
});
window.addEventListener("pagehide", event => {
  stopFollowing?.();
  stopFollowing = undefined;
  if (event.persisted) return;
  listGate.cancel();
  selectionGate.cancel();
  viewer?.dispose();
});
window.addEventListener("pageshow", event => {
  if (event.persisted) { syncLive(); void refresh(); }
});
renderLoadMetrics();
if (configurationError) {
  overlay("配置错误", configurationError);
  ui.listStatus.textContent = configurationError;
} else { applyRoute(true); syncLive(); }
