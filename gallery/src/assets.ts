import { listFiles } from "@huggingface/hub";

export const DEFAULT_BUCKET = "seachen/modal-vllm-sglang-assets";
export const PRODUCTION = "sprint3d";
export const MAX_GLB_BYTES = 512 * 1024 * 1024;
const MAX_INDEX_BYTES = 64 * 1024;
const HUB = "https://huggingface.co";

/** Keep canonical receipts unchanged; only map transport in the cloud build. */
export function transportUrl(value: string, origin?: string): string {
  if (!origin) return value;
  const url = new URL(value);
  if (url.origin !== HUB) throw new Error("Unexpected HF transport origin");
  return new URL("/api/hf" + url.pathname + url.search, origin).href;
}

function transport(value: string): string {
  return transportUrl(value, cloudOrigin());
}
const JOB = /^[A-Za-z0-9_-]{1,80}$/;
const SHA = /^[a-f0-9]{64}$/;
const TRIAL = /^sprint3d\/trials\/modal-sprint3d-trial-[A-Za-z0-9-]+$/;
const BUCKET = /^[A-Za-z0-9][A-Za-z0-9_.-]*\/[A-Za-z0-9][A-Za-z0-9_.-]*$/;

export interface JobEntry {
  id: string;
  scope: string;
  uploadedAt: string | null;
}

export interface Asset {
  version: 1;
  job_id: string;
  release: string;
  size: number;
  sha256: string;
  asset_path: string;
  url: string;
}

export function bucketName(value = DEFAULT_BUCKET): string {
  if (!BUCKET.test(value)) throw new Error("Invalid HF bucket: expected owner/name");
  return value;
}

export function validScope(scope: string): boolean {
  return scope === PRODUCTION || (TRIAL.test(scope) &&
    scope.slice("sprint3d/trials/".length).length <= 64);
}

export function validJob(id: string): boolean {
  return JOB.test(id);
}

export function publicUrl(bucket: string, path: string): string {
  bucketName(bucket);
  if (!path || path.split("/").some(part => !/^[A-Za-z0-9_.-]+$/.test(part) ||
      part === "." || part === "..")) throw new Error("Invalid HF object path");
  return HUB + "/buckets/" + bucket + "/resolve/" + path.split("/").map(encodeURIComponent).join("/");
}

function requireJob(scope: string, id: string): void {
  if (!validScope(scope) || !validJob(id)) throw new Error("Invalid job reference");
}

export function indexPath(scope: string, id: string): string {
  requireJob(scope, id);
  return scope + "/jobs/" + id + ".json";
}

/** Only the canonical, content-addressed URL is accepted. Never trust an arbitrary URL in JSON. */
export function validateIndex(value: unknown, bucket: string, scope: string, id: string): Asset {
  requireJob(scope, id);
  if (!value || typeof value !== "object") throw new Error("Invalid job index");
  const r = value as Record<string, unknown>;
  if (r.version !== 1 || r.job_id !== id ||
      typeof r.sha256 !== "string" || !SHA.test(r.sha256) ||
      typeof r.release !== "string" || !SHA.test(r.release) ||
      typeof r.size !== "number" || !Number.isSafeInteger(r.size) || r.size <= 12) {
    throw new Error("Invalid or unsupported job index");
  }
  const assetPath = scope + "/assets/sha256/" + r.sha256 + ".glb";
  const url = publicUrl(bucket, assetPath);
  if (r.asset_path !== assetPath || r.url !== url) throw new Error("Asset address does not match its receipt");
  return { version: 1, job_id: id, release: r.release, size: r.size,
    sha256: r.sha256, asset_path: assetPath, url };
}

export function parseLocation(hash: string): { scope: string; job: string | null } {
  const params = new URLSearchParams(hash.replace(/^#/, ""));
  const scope = params.get("scope") ?? PRODUCTION;
  const job = params.get("job");
  if (!validScope(scope)) return { scope: PRODUCTION, job: null };
  return { scope, job: job && validJob(job) ? job : null };
}

export function locationHash(scope: string, job: string | null): string {
  if (!validScope(scope) || (job !== null && !validJob(job))) throw new Error("Invalid share link");
  const params = new URLSearchParams();
  if (scope !== PRODUCTION) params.set("scope", scope);
  if (job) params.set("job", job);
  return params.size ? "#" + params.toString() : "";
}

/** One active request per UI operation. Old promises may finish but can never publish state. */
export class RequestGate {
  private active?: AbortController;

  begin() {
    this.cancel();
    const controller = new AbortController();
    this.active = controller;
    return { signal: controller.signal, current: () =>
      this.active === controller && !controller.signal.aborted };
  }

  cancel() {
    this.active?.abort();
    this.active = undefined;
  }
}

type Fetcher = typeof fetch;
type TreeEntry = { path: string; type: string; uploadedAt?: unknown };

/** Metadata favors Cloudflare, but a slow edge must not block discovery. */
export async function metadataFetch(url: string, signal: AbortSignal, fetcher: Fetcher,
    init?: RequestInit, origin = cloudOrigin()): Promise<Response> {
  signal.throwIfAborted();
  if (new URL(url).origin !== HUB) throw new Error("Unexpected HF metadata origin");
  const active = AbortSignal.any([signal, ...(init?.signal ? [init.signal] : [])]);
  if (origin) {
    try {
      const edge = AbortSignal.any([active, AbortSignal.timeout(5_000)]);
      const response = await fetcher(transportUrl(url, origin), {
        ...init, credentials: "omit", cache: "default", signal: edge,
      });
      if (response.status !== 408 && response.status !== 429 && response.status < 500) return response;
      await response.body?.cancel().catch(() => {});
    } catch {
      active.throwIfAborted();
    }
  }
  active.throwIfAborted();
  return fetcher(url, { ...init, credentials: "omit", cache: "no-cache", signal: active });
}

function scopedFetch(signal: AbortSignal, fetcher: Fetcher): Fetcher {
  return (input, init) => metadataFetch(String(input),
    AbortSignal.any([signal, AbortSignal.timeout(20_000)]), fetcher, init);
}

async function tree(bucket: string, path: string, signal: AbortSignal, fetcher: Fetcher) {
  bucketName(bucket);
  const request = scopedFetch(signal, fetcher);
  const rows: TreeEntry[] = [];
  let status = 0;
  const read = async (prefix: string, collect: boolean) => {
    for await (const row of listFiles({
      repo: { type: "bucket", name: bucket }, path: prefix, recursive: false, expand: true,
      fetch: async (input, init) => {
        const response = await request(input, init);
        status = response.status;
        return response;
      },
    })) {
      signal.throwIfAborted();
      if (!collect) break;
      rows.push(row as unknown as TreeEntry);
    }
  };
  try {
    await read(path, true);
  } catch (error) {
    signal.throwIfAborted();
    // An empty namespace can be absent from a bucket. A missing/inaccessible bucket is not empty.
    if (status !== 404 || rows.length) throw error;
    await read("", false);
  }
  return rows;
}

function asDate(value: unknown): string | null {
  const date = value instanceof Date ? value :
    typeof value === "string" ? new Date(value) : null;
  return date && Number.isFinite(date.valueOf()) ? date.toISOString() : null;
}

export async function listJobs(bucket: string, scope: string, signal: AbortSignal,
    fetcher: Fetcher = fetch): Promise<JobEntry[]> {
  if (!validScope(scope)) throw new Error("Invalid gallery scope");
  const rows = await tree(bucket, scope + "/jobs", signal, fetcher);
  const prefix = scope + "/jobs/";
  const found = new Map<string, JobEntry>();
  for (const row of rows) {
    if (row.type !== "file" || typeof row.path !== "string" ||
        !row.path.startsWith(prefix) || !row.path.endsWith(".json")) continue;
    const id = row.path.slice(prefix.length, -5);
    if (!validJob(id)) continue;
    found.set(id, { id, scope, uploadedAt: asDate(row.uploadedAt) });
  }
  return [...found.values()].sort((a, b) =>
    (b.uploadedAt ?? "").localeCompare(a.uploadedAt ?? "") || a.id.localeCompare(b.id));
}

export async function listTrials(bucket: string, signal: AbortSignal,
    fetcher: Fetcher = fetch): Promise<string[]> {
  const rows = await tree(bucket, "sprint3d/trials", signal, fetcher);
  return [...new Set(rows.filter(row => row.type === "directory" &&
    row.path !== PRODUCTION && validScope(row.path)).map(row => row.path))].sort();
}

// Bounded metadata fan-out; a failed scope must not silently hide its models.
export async function listAllJobs(bucket: string, signal: AbortSignal,
    fetcher: Fetcher = fetch): Promise<{ scopes: string[]; entries: JobEntry[] }> {
  const scopes = await listTrials(bucket, signal, fetcher);
  const pending = [PRODUCTION, ...scopes];
  const entries: JobEntry[] = [];
  const results = await Promise.allSettled(Array.from({ length: Math.min(4, pending.length) }, async () => {
    while (pending.length) {
      signal.throwIfAborted();
      entries.push(...await listJobs(bucket, pending.shift()!, signal, fetcher));
    }
  }));
  const failed = results.find(result => result.status === "rejected");
  if (failed?.status === "rejected") throw failed.reason;
  entries.sort((a, b) => (b.uploadedAt ?? "").localeCompare(a.uploadedAt ?? "") ||
    a.scope.localeCompare(b.scope) || a.id.localeCompare(b.id));
  return { scopes, entries };
}

async function responseFor(url: string, signal: AbortSignal, fetcher: Fetcher) {
  const response = await metadataFetch(url, signal, fetcher);
  if (!response.ok) {
    await response.body?.cancel().catch(() => {});
    throw new Error("HF HTTP " + response.status);
  }
  if (!response.body) throw new Error("HF response has no body");
  return response;
}

export async function readIndex(bucket: string, scope: string, id: string,
    signal: AbortSignal, fetcher: Fetcher = fetch): Promise<Asset> {
  const deadline = AbortSignal.any([signal, AbortSignal.timeout(20_000)]);
  const response = await responseFor(publicUrl(bucket, indexPath(scope, id)), deadline, fetcher);
  const reader = response.body!.getReader();
  const decoder = new TextDecoder("utf-8", { fatal: true });
  let json = "", size = 0, complete = false;
  try {
    for (;;) {
      deadline.throwIfAborted();
      const part = await reader.read();
      if (part.done) break;
      size += part.value.length;
      if (size > MAX_INDEX_BYTES) throw new Error("Job index exceeds 64 KiB");
      json += decoder.decode(part.value, { stream: true });
    }
    json += decoder.decode();
    complete = true;
    deadline.throwIfAborted();
    return validateIndex(JSON.parse(json), bucket, scope, id);
  } finally {
    if (!complete) await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

/** GLB is required to be self-contained; the viewer cannot follow arbitrary external URLs. */
export function validateGlb(buffer: ArrayBuffer): void {
  if (buffer.byteLength < 20) throw new Error("Truncated GLB");
  const header = new DataView(buffer);
  if (header.getUint32(0, true) !== 0x46546c67 || header.getUint32(4, true) !== 2 ||
      header.getUint32(8, true) !== buffer.byteLength) throw new Error("Invalid GLB v2 header");
  const length = header.getUint32(12, true);
  if (!length || length % 4 || length > buffer.byteLength - 20 ||
      header.getUint32(16, true) !== 0x4e4f534a) throw new Error("Invalid GLB JSON chunk");
  const doc = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(
    new Uint8Array(buffer, 20, length)));
  if (!doc || doc.asset?.version !== "2.0") throw new Error("Unsupported glTF document");
  for (const item of [...(doc.buffers ?? []), ...(doc.images ?? [])]) {
    if (item.uri !== undefined && (typeof item.uri !== "string" || !item.uri.startsWith("data:"))) {
      throw new Error("External glTF resources are not allowed");
    }
  }
}

/** Transport policy is separate from the immutable HF receipt. */
export type TransferMode = "auto" | "hf" | "cloudflare";
export type TransferSource = "hf" | "cloudflare";
export interface TransferAttempt {
  source: TransferSource;
  startOffset: number;
  bytes: number;
  status: number | null;
  cacheStatus: string | null;
  colo: string | null;
  elapsedMs: number;
  outcome: "loading" | "complete" | "failed" | "cancelled";
  error?: string;
}
export interface TransferOptions {
  mode?: TransferMode;
  proxyOrigin?: string; // Explicit origin for isolated tests.
  stallMs?: number;
  onAttempt?: (attempt: TransferAttempt, index: number) => void;
}

export function cloudOrigin(): string | undefined {
  return import.meta.env.VITE_HF_PROXY === "1" ? globalThis.location.origin : undefined;
}

function isResume(response: Response, offset: number, size: number): boolean {
  const encoding = response.headers.get("Content-Encoding");
  return response.status === 206 &&
    response.headers.get("Content-Range") === `bytes ${offset}-${size - 1}/${size}` &&
    (!encoding || encoding.toLowerCase() === "identity");
}

async function verifyDigest(buffer: ArrayBuffer, sha: string) {
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", buffer));
  const hex = Array.from(digest, b => b.toString(16).padStart(2, "0")).join("");
  if (hex !== sha) throw new Error("GLB SHA-256 mismatch");
}

/** One exact-size allocation. No racing full downloads or application-managed disk cache.
 *  Resume only after failure; never append a response with an unverifiable byte range.
 *  Every completed file must match the published SHA-256 before decoding. */
export async function fetchGlb(asset: Asset, signal: AbortSignal,
    progress: (received: number, total: number) => void,
    fetcher: Fetcher = fetch, options: TransferOptions = {}): Promise<ArrayBuffer> {
  if (!Number.isSafeInteger(asset.size) || asset.size <= 12 || asset.size > MAX_GLB_BYTES) {
    throw new Error("Asset exceeds the 512 MiB preview limit; use Download original");
  }
  const deadline = AbortSignal.any([signal, AbortSignal.timeout(300_000)]);
  deadline.throwIfAborted();
  const origin = options.proxyOrigin ?? cloudOrigin();
  const mode = options.mode ?? "auto";
  if (mode === "cloudflare" && !origin) throw new Error("Cloudflare transport unavailable");
  const sources: TransferSource[] = mode !== "auto" ? [mode] :
    origin ? ["hf", "cloudflare"] : ["hf"];
  const buffer = new ArrayBuffer(asset.size);
  const bytes = new Uint8Array(buffer);
  let offset = 0, attemptIndex = 0;
  let lastError: unknown;

  for (const source of sources) {
    // A rejected resume gets at most one full retry on that source. No infinite retry.
    let retryFull = false;
    const stallMs = options.stallMs ?? 8_000;
    do {
      deadline.throwIfAborted();
      const requestedOffset = offset;
      const started = performance.now();
      const record: TransferAttempt = {
        source, startOffset: requestedOffset, bytes: 0, status: null, cacheStatus: null,
        colo: null, elapsedMs: 0, outcome: "loading",
      };
      const index = attemptIndex++;
      options.onAttempt?.({ ...record }, index);
      progress(offset, bytes.length);
      let timer: ReturnType<typeof setTimeout> | undefined;
      const controller = new AbortController();
      const active = AbortSignal.any([deadline, controller.signal]);
      const arm = () => {
        clearTimeout(timer);
        timer = setTimeout(() => controller.abort(new Error("GLB transfer stalled")), stallMs);
      };
      let response: Response | undefined;
      let reader: ReadableStreamDefaultReader<Uint8Array> | undefined;
      let streamComplete = false;
      let completed = false;
      let restart = false;
      try {
        arm();
        const url = source === "cloudflare" ? transportUrl(asset.url, origin) : asset.url;
        response = await fetcher(url, {
          credentials: "omit", signal: active, cache: source === "hf" ? "no-store" : "default",
          ...(requestedOffset ? { headers: { Range: `bytes=${requestedOffset}-` } } : {}),
        });
        active.throwIfAborted();
        record.status = response.status;
        record.cacheStatus = response.headers.get("CF-Cache-Status");
        record.colo = response.headers.get("CF-Ray")?.split("-").pop() ?? null;

        if (response.status === 200) {
          // If an origin ignores Range, reuse its full response without a second GET.
          if (offset !== 0) {
            offset = 0;
            record.startOffset = 0;
            progress(0, bytes.length);
          }
        } else if (requestedOffset && isResume(response, requestedOffset, bytes.length)) {
          // Exact suffix of the known object. Verify the entire combined file below.
        } else {
          if (requestedOffset && (response.status === 206 || response.status === 416)) restart = true;
          throw new Error("Invalid GLB HTTP/range response " + response.status);
        }
        if (!response.body) throw new Error("GLB response has no body");
        reader = response.body.getReader();
        for (;;) {
          active.throwIfAborted();
          const part = await reader.read();
          active.throwIfAborted();
          if (part.done) { streamComplete = true; break; }
          if (!part.value.length) continue;
          arm();
          record.bytes += part.value.length;
          if (part.value.length > bytes.length - offset) {
            offset = 0;
            throw new Error("GLB exceeds receipt size");
          }
          bytes.set(part.value, offset);
          offset += part.value.length;
          progress(offset, bytes.length);
        }
        active.throwIfAborted();
        if (offset !== bytes.length) throw new Error("GLB size does not match receipt");
        clearTimeout(timer);
        try {
          validateGlb(buffer);
          await verifyDigest(buffer, asset.sha256);
        } catch (error) {
          restart = record.startOffset > 0;
          offset = 0;
          throw error;
        }
        deadline.throwIfAborted();
        completed = true;
        record.outcome = "complete";
        return buffer;
      } catch (error) {
        lastError = controller.signal.aborted ? controller.signal.reason : error;
        record.outcome = deadline.aborted ? "cancelled" : "failed";
        record.error = lastError instanceof Error ? lastError.message : String(lastError);
        deadline.throwIfAborted();
        // A complete-sized but failed body cannot be resumed with bytes=size-.
        if (offset === bytes.length) offset = 0;
        if (restart) offset = 0;
      } finally {
        clearTimeout(timer);
        if (!completed && !streamComplete) {
          controller.abort();
          if (reader) await reader.cancel().catch(() => {});
          else await response?.body?.cancel().catch(() => {});
        }
        reader?.releaseLock();
        record.elapsedMs = performance.now() - started;
        options.onAttempt?.({ ...record }, index);
      }
      if (!restart || retryFull) break;
      retryFull = true;
    } while (true);
  }
  throw lastError instanceof Error ? lastError : new Error("GLB transfer failed");
}


/** Use HF's documented cursor replay, and re-list on every ready to reconcile gaps.
 *  EventSource hides HTTP status/Retry-After and comment pings; retry with bounded backoff. */
export function followBucket(bucket: string, onRefresh: () => void,
    onStatus: (status: string) => void): () => void {
  bucketName(bucket);
  let source: EventSource | undefined;
  let reconnect: ReturnType<typeof setTimeout> | undefined;
  let readyTimer: ReturnType<typeof setTimeout> | undefined;
  let refreshTimer: ReturnType<typeof setTimeout> | undefined;
  let closed = false;
  let cursor: string | undefined;
  let backoff = 3000;
  const refresh = () => {
    // Coalesce a burst without indefinitely postponing refresh under a busy stream.
    if (closed || refreshTimer !== undefined) return;
    refreshTimer = setTimeout(() => {
      refreshTimer = undefined;
      if (!closed) onRefresh();
    }, 400);
  };
  const connect = () => {
    if (closed) return;
    onStatus("Connecting");
    const url = new URL(HUB + "/api/buckets/" + bucket + "/events");
    if (cursor) url.searchParams.set("cursor", cursor);
    const current = new EventSource(transport(url.href), { withCredentials: false });
    source = current;
    const active = () => !closed && source === current;
    const payload = (event: Event): Record<string, unknown> | null => {
      try {
        const data = JSON.parse((event as MessageEvent<string>).data);
        if (!data || typeof data !== "object") return null;
        if (typeof data.cursor === "string" && data.cursor) cursor = data.cursor;
        return data;
      } catch { return null; }
    };
    const restart = (status = "Reconnecting") => {
      if (!active()) return;
      clearTimeout(readyTimer);
      source = undefined;
      current.close();
      onStatus(status);
      clearTimeout(reconnect);
      reconnect = setTimeout(connect, backoff);
      backoff = Math.min(60_000, backoff * 2);
    };
    readyTimer = setTimeout(() => restart("Offline · retrying"), 25_000);
    current.addEventListener("ready", event => {
      if (!active()) return;
      payload(event);
      clearTimeout(readyTimer);
      backoff = 3000;
      onStatus("Live");
      refresh();
    });
    current.addEventListener("changes", event => {
      if (!active()) return;
      const data = payload(event);
      if (!data || !Array.isArray(data.changes)) { refresh(); return; }
      if (data.changes.some(change => {
        const path = change?.path;
        if (typeof path !== "string" || !path.endsWith(".json")) return false;
        const split = path.lastIndexOf("/jobs/");
        return split >= 0 && validScope(path.slice(0, split)) &&
          validJob(path.slice(split + 6, -5));
      })) refresh();
    });
    current.addEventListener("reset", () => {
      if (!active()) return;
      cursor = undefined;
      refresh();
      restart();
    });
    current.addEventListener("reconnect", event => {
      if (!active()) return;
      payload(event);
      restart();
    });
    // Own reconnection so native retries cannot reuse an expired URL/cursor.
    current.onerror = () => restart("Offline · retrying");
  };
  connect();
  return () => {
    closed = true;
    clearTimeout(reconnect);
    clearTimeout(readyTimer);
    clearTimeout(refreshTimer);
    source?.close();
    source = undefined;
    onStatus("Manual");
  };
}
