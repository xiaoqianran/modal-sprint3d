import { beforeEach, describe, expect, it, vi } from "vitest";
import { asset, BUCKET, SHA, TRIAL, triangleGlb } from "../fixture";
const mocks = vi.hoisted(() => ({ listFiles: vi.fn() }));
vi.mock("@huggingface/hub", () => mocks);
import { bucketName, publicUrl, indexPath, validateIndex, listJobs, listTrials, listAllJobs,
  parseLocation, locationHash, RequestGate, readIndex, validateGlb, fetchGlb, MAX_GLB_BYTES } from "../../src/assets";

const signal = () => new AbortController().signal;
const jsonResponse = (value: unknown) => new Response(JSON.stringify(value), {
  headers: { "content-type": "application/json" },
});

beforeEach(() => mocks.listFiles.mockReset());

describe("HF receipt contract", () => {
  it("accepts only the current backend index and preserves its job identity", () => {
    expect(validateIndex(asset(), BUCKET, "sprint3d", "job-a")).toEqual(asset());
    expect(validateIndex(asset("job-a", TRIAL), BUCKET, TRIAL, "job-a")).toEqual(asset("job-a", TRIAL));
  });
  it.each([
    { version: 2 }, { job_id: "different" }, { sha256: "not-a-hash" },
    { release: "" }, { size: 12 }, { size: 12.5 },
    { asset_path: "../other.glb" }, { url: "https://example.com/untrusted.glb" },
  ])("rejects malformed index: %o", patch => {
    expect(() => validateIndex({ ...asset(), ...patch }, BUCKET, "sprint3d", "job-a")).toThrow();
  });
  it("isolates trials and rejects arbitrary scopes, buckets and traversal", () => {
    expect(() => validateIndex(asset("job-a", TRIAL), BUCKET, "sprint3d", "job-a")).toThrow();
    expect(() => indexPath("sprint3d/../other", "job-a")).toThrow();
    expect(() => indexPath("sprint3d", "../job-a")).toThrow();
    expect(() => publicUrl(BUCKET, "sprint3d/../secret")).toThrow();
    expect(() => bucketName("https://evil.example")).toThrow();
  });
  it("handles share links and rejects malformed paths", () => {
    expect(parseLocation(locationHash(TRIAL, "job-a"))).toEqual({ scope: TRIAL, job: "job-a" });
    expect(parseLocation("#job=job-a")).toEqual({ scope: "sprint3d", job: "job-a" });
    expect(parseLocation("#scope=other&job=job-a")).toEqual({ scope: "sprint3d", job: null });
    expect(parseLocation("#job=..%2Fbad")).toEqual({ scope: "sprint3d", job: null });
  });
});

describe("listing is metadata-only", () => {
  it("filters unrelated files, nested paths and duplicates; sorts by real upload time", async () => {
    mocks.listFiles.mockImplementation(async function* () {
      yield { type: "file", path: "sprint3d/jobs/job-a.json", uploadedAt: "2026-01-01T00:00:00Z" };
      yield { type: "file", path: "sprint3d/jobs/job-b.json", uploadedAt: "2026-02-01T00:00:00Z" };
      yield { type: "file", path: "sprint3d/jobs/job-a.json", uploadedAt: "2026-01-01T00:00:00Z" };
      yield { type: "file", path: "sprint3d/jobs/nested/bad.json" };
      yield { type: "file", path: "sprint3d/assets/sha256/a.glb" };
      yield { type: "directory", path: "sprint3d/jobs/folder.json" };
      yield { type: "file", path: TRIAL + "/jobs/trial.json" };
    });
    const fetcher = vi.fn<typeof fetch>();
    expect((await listJobs(BUCKET, "sprint3d", signal(), fetcher)).map(j => j.id)).toEqual(["job-b", "job-a"]);
    expect(mocks.listFiles).toHaveBeenCalledWith(expect.objectContaining({ path: "sprint3d/jobs", recursive: false }));
    expect(fetcher).not.toHaveBeenCalled(); // the mock yields listing entries, not asset requests
  });
  it("merges production and trial indexes without collapsing same job IDs", async () => {
    mocks.listFiles.mockImplementation(async function* (params: { path: string }) {
      const path = params.path;
      if (path === "sprint3d/trials") yield { type: "directory", path: TRIAL };
      else yield { type: "file", path: path + "/same.json", uploadedAt: path.startsWith(TRIAL) ? "2026-02-01" : "2026-01-01" };
    });
    const result = await listAllJobs(BUCKET, signal());
    expect(result.scopes).toEqual([TRIAL]);
    expect(result.entries.map(e => [e.scope, e.id])).toEqual([[TRIAL, "same"], ["sprint3d", "same"]]);
  });
  it("discovers only valid trial directories", async () => {
    mocks.listFiles.mockImplementation(async function* () {
      yield { type: "directory", path: TRIAL };
      yield { type: "directory", path: "sprint3d/trials/bad" };
      yield { type: "file", path: TRIAL + "-file" };
    });
    expect(await listTrials(BUCKET, signal())).toEqual([TRIAL]);
  });
  it("treats absent prefix as empty only when the bucket root is accessible", async () => {
    const fetcher = vi.fn<typeof fetch>()
      .mockResolvedValueOnce(new Response("", { status: 404 }))
      .mockResolvedValueOnce(jsonResponse([]));
    mocks.listFiles.mockImplementation(async function* (params: { path: string; fetch: typeof fetch }) {
      const r = await params.fetch("https://huggingface.co/api/buckets/mock");
      if (!r.ok) throw new Error("listing failed");
    });
    expect(await listJobs(BUCKET, "sprint3d", signal(), fetcher)).toEqual([]);
    expect(mocks.listFiles.mock.calls.map(([p]) => p.path)).toEqual(["sprint3d/jobs", ""]);
    const missing = vi.fn<typeof fetch>().mockImplementation(async () => new Response("", { status: 404 }));
    await expect(listJobs(BUCKET, "sprint3d", signal(), missing)).rejects.toThrow("listing failed");
  });
  it("passes abortable anonymous fetch to the SDK", async () => {
    mocks.listFiles.mockImplementation(async function* (params: { fetch: typeof fetch }) {
      await params.fetch("https://huggingface.co/api/buckets/mock");
      yield { type: "file", path: "sprint3d/jobs/job-a.json" };
    });
    const fetcher = vi.fn<typeof fetch>().mockResolvedValue(jsonResponse([]));
    const controller = new AbortController();
    await listJobs(BUCKET, "sprint3d", controller.signal, fetcher);
    const init = fetcher.mock.calls[0][1]!;
    expect(init.credentials).toBe("omit");
    expect(init.cache).toBe("no-cache");
    controller.abort();
    expect(init.signal?.aborted).toBe(true);
  });
});

describe("bounded reads and cancellation", () => {
  it("reads and validates a small index without downloading GLB", async () => {
    const fetcher = vi.fn<typeof fetch>().mockResolvedValue(jsonResponse(asset()));
    expect(await readIndex(BUCKET, "sprint3d", "job-a", signal(), fetcher)).toEqual(asset());
    expect(fetcher).toHaveBeenCalledTimes(1);
    expect(String(fetcher.mock.calls[0][0])).toContain("/jobs/job-a.json");
    expect(fetcher.mock.calls[0][1]?.credentials).toBe("omit");
  });
  it("rejects oversized index and HTTP error", async () => {
    await expect(readIndex(BUCKET, "sprint3d", "job-a", signal(),
      vi.fn<typeof fetch>().mockResolvedValue(new Response("x".repeat(65537))))).rejects.toThrow("64 KiB");
    await expect(readIndex(BUCKET, "sprint3d", "job-a", signal(),
      vi.fn<typeof fetch>().mockResolvedValue(new Response("", {status: 403})))).rejects.toThrow("403");
  });
  it("streams exact-size GLB into one result and reports progress", async () => {
    const buffer = triangleGlb();
    const progress = vi.fn();
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(new Uint8Array(buffer, 0, 16));
        controller.enqueue(new Uint8Array(buffer, 16));
        controller.close();
      },
    });
    const received = await fetchGlb(asset(), signal(), progress,
      vi.fn<typeof fetch>().mockResolvedValue(new Response(stream)));
    expect(new Uint8Array(received)).toEqual(new Uint8Array(buffer));
    expect(progress).toHaveBeenLastCalledWith(buffer.byteLength, buffer.byteLength);
  });
  it("rejects both truncated and overlong GLB", async () => {
    const buffer = triangleGlb();
    await expect(fetchGlb(asset(), signal(), vi.fn(),
      vi.fn<typeof fetch>().mockResolvedValue(new Response(buffer.slice(0, -4))))).rejects.toThrow("size");
    await expect(fetchGlb(asset("job-a", "sprint3d", SHA, buffer.byteLength - 4), signal(), vi.fn(),
      vi.fn<typeof fetch>().mockResolvedValue(new Response(buffer)))).rejects.toThrow("exceeds receipt");
  });
  it("rejects huge preview before any network request", async () => {
    const fetcher = vi.fn<typeof fetch>();
    await expect(fetchGlb(asset("job-a", "sprint3d", SHA, MAX_GLB_BYTES + 1), signal(), vi.fn(), fetcher))
      .rejects.toThrow("512 MiB");
    expect(fetcher).not.toHaveBeenCalled();
  });
  it("rejects corrupt headers and external GLB references", () => {
    expect(() => validateGlb(triangleGlb())).not.toThrow();
    const buffer = triangleGlb();
    new DataView(buffer).setUint32(0, 0, true);
    expect(() => validateGlb(buffer)).toThrow("header");
    expect(() => validateGlb(triangleGlb({ images: [{ uri: "https://example.com/texture.png" }] })))
      .toThrow("External");
  });
  it("cancels old selection and ignores its later completion", () => {
    const gate = new RequestGate();
    const a = gate.begin(), b = gate.begin();
    expect(a.signal.aborted).toBe(true);
    expect(a.current()).toBe(false);
    expect(b.current()).toBe(true);
    gate.cancel();
    expect(b.signal.aborted).toBe(true);
    expect(b.current()).toBe(false);
  });
  it("aborts a GLB stream rather than publishing a partial model", async () => {
    const controller = new AbortController();
    const cancel = vi.fn();
    const stream = new ReadableStream<Uint8Array>({
      start(c) { c.enqueue(new Uint8Array(16)); },
      cancel,
    });
    await expect(fetchGlb(asset(), controller.signal, received => {
      if (received > 0) controller.abort();
    }, vi.fn<typeof fetch>().mockResolvedValue(new Response(stream)))).rejects.toThrow();
    expect(cancel).toHaveBeenCalled();
  });
});
