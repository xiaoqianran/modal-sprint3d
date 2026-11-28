import { createHash } from "node:crypto";
import { describe, expect, it, vi } from "vitest";
import { fetchGlb, metadataFetch, type TransferAttempt } from "../../src/assets";
import { asset, triangleGlb } from "../fixture";

const origin = "https://gallery.example";
const signal = () => new AbortController().signal;
const data = triangleGlb();
const receipt = asset("job-a", "sprint3d",
  createHash("sha256").update(new Uint8Array(data)).digest("hex"), data.byteLength);
const range = (offset: number) => ({
  status: 206, headers: { "Content-Range": `bytes ${offset}-${data.byteLength - 1}/${data.byteLength}` },
});
const short = 32;
const routeOptions = { proxyOrigin: origin };

describe("HF-first GLB transfer", () => {
  it("does not send any Cloudflare request when direct HF succeeds", async () => {
    const f = vi.fn<typeof fetch>().mockResolvedValue(new Response(data));
    const attempts: TransferAttempt[] = [];
    expect(await fetchGlb(receipt, signal(), vi.fn(), f, {
      ...routeOptions, onAttempt: (record, index) => { attempts[index] = record; },
    })).toEqual(data);
    expect(f).toHaveBeenCalledTimes(1);
    expect(f.mock.calls[0][0]).toBe(receipt.url);
    expect(attempts[0]).toMatchObject({ source: "hf", outcome: "complete", startOffset: 0, bytes: data.byteLength });
  });

  it("falls back to Cloudflare and records its actual cache header", async () => {
    const f = vi.fn<typeof fetch>()
      .mockRejectedValueOnce(new TypeError("Network failed"))
      .mockResolvedValueOnce(new Response(data, { headers: { "CF-Cache-Status": "HIT", "CF-Ray": "abc-LAX" } }));
    const attempts: TransferAttempt[] = [];
    expect(await fetchGlb(receipt, signal(), vi.fn(), f, {
      ...routeOptions, onAttempt: (record, index) => { attempts[index] = record; },
    })).toEqual(data);
    expect(f.mock.calls[1][0]).toBe(origin + "/api/hf" + new URL(receipt.url).pathname);
    expect(attempts[1]).toMatchObject({ source: "cloudflare", outcome: "complete", cacheStatus: "HIT", colo: "LAX" });
  });

  it("resumes the exact missing suffix and verifies the combined SHA-256", async () => {
    const f = vi.fn<typeof fetch>()
      .mockResolvedValueOnce(new Response(data.slice(0, short)))
      .mockResolvedValueOnce(new Response(data.slice(short), range(short)));
    const attempts: TransferAttempt[] = [];
    const progress = vi.fn();
    expect(await fetchGlb(receipt, signal(), progress, f, {
      ...routeOptions, onAttempt: (record, index) => { attempts[index] = record; },
    })).toEqual(data);
    expect(new Headers(f.mock.calls[1][1]?.headers).get("Range")).toBe("bytes=32-");
    expect(attempts[1]).toMatchObject({ startOffset: short, bytes: data.byteLength - short });
    expect(progress).toHaveBeenLastCalledWith(data.byteLength, data.byteLength);
  });

  it("uses a full 200 response as a restart without another request", async () => {
    const f = vi.fn<typeof fetch>()
      .mockResolvedValueOnce(new Response(data.slice(0, short)))
      .mockResolvedValueOnce(new Response(data));
    expect(await fetchGlb(receipt, signal(), vi.fn(), f, routeOptions)).toEqual(data);
    expect(f).toHaveBeenCalledTimes(2);
  });

  it("rejects an unverifiable Content-Range and retries full once", async () => {
    const f = vi.fn<typeof fetch>()
      .mockResolvedValueOnce(new Response(data.slice(0, short)))
      .mockResolvedValueOnce(new Response(data.slice(short), { status: 206 }))
      .mockResolvedValueOnce(new Response(data));
    expect(await fetchGlb(receipt, signal(), vi.fn(), f, routeOptions)).toEqual(data);
    expect(f).toHaveBeenCalledTimes(3);
    expect(new Headers(f.mock.calls[2][1]?.headers).has("Range")).toBe(false);
  });

  it("rejects same-size mixed content with a wrong digest before retrying full", async () => {
    const bad = data.slice(short);
    const tail = new Uint8Array(bad);
    tail[tail.length - 1] ^= 1;
    const f = vi.fn<typeof fetch>()
      .mockResolvedValueOnce(new Response(data.slice(0, short)))
      .mockResolvedValueOnce(new Response(bad, range(short)))
      .mockResolvedValueOnce(new Response(data));
    const attempts: TransferAttempt[] = [];
    expect(await fetchGlb(receipt, signal(), vi.fn(), f, {
      ...routeOptions, onAttempt: (record, index) => { attempts[index] = record; },
    })).toEqual(data);
    expect(attempts[1].error).toContain("SHA-256 mismatch");
    expect(f).toHaveBeenCalledTimes(3);
  });

  it("does not fall back on user cancellation", async () => {
    const controller = new AbortController();
    const f = vi.fn<typeof fetch>().mockImplementationOnce(async () => {
      controller.abort();
      throw new Error("cancelled");
    });
    await expect(fetchGlb(receipt, controller.signal, vi.fn(), f, routeOptions)).rejects.toThrow();
    expect(f).toHaveBeenCalledTimes(1);
  });

  it("aborts a stalled first route and uses the alternate", async () => {
    const f = vi.fn<typeof fetch>()
      .mockImplementationOnce((_url, init) => new Promise<Response>((_resolve, reject) => {
        init?.signal?.addEventListener("abort", () => reject(init.signal!.reason), { once: true });
      }))
      .mockResolvedValueOnce(new Response(data));
    expect(await fetchGlb(receipt, signal(), vi.fn(), f, {
      ...routeOptions, stallMs: 10,
    })).toEqual(data);
    expect(f).toHaveBeenCalledTimes(2);
  });

  it("manual Cloudflare mode does not silently switch to HF", async () => {
    const f = vi.fn<typeof fetch>().mockRejectedValue(new Error("Unavailable"));
    await expect(fetchGlb(receipt, signal(), vi.fn(), f, {
      ...routeOptions, mode: "cloudflare",
    })).rejects.toThrow("Unavailable");
    expect(f).toHaveBeenCalledTimes(1);
    expect(String(f.mock.calls[0][0])).toContain(origin);
  });
});

describe("metadata fallback", () => {
  const url = "https://huggingface.co/api/buckets/seachen/modal-vllm-sglang-assets/tree/sprint3d/jobs";
  it("uses HF when the edge returns a transient error", async () => {
    const f = vi.fn<typeof fetch>()
      .mockResolvedValueOnce(new Response(null, { status: 503 }))
      .mockResolvedValueOnce(new Response("[]"));
    const r = await metadataFetch(url, signal(), f, undefined, origin);
    expect(r.status).toBe(200);
    expect(f.mock.calls[1][0]).toBe(url);
  });
  it("preserves a genuine missing namespace and does not retry a 404", async () => {
    const f = vi.fn<typeof fetch>().mockResolvedValue(new Response(null, { status: 404 }));
    expect((await metadataFetch(url, signal(), f, undefined, origin)).status).toBe(404);
    expect(f).toHaveBeenCalledTimes(1);
  });
  it("never falls back to an arbitrary external URL", async () => {
    const f = vi.fn<typeof fetch>();
    await expect(metadataFetch("https://evil.example", signal(), f, undefined, origin)).rejects.toThrow();
    expect(f).not.toHaveBeenCalled();
  });
});

describe("direct HF memory-only delivery", () => {
  it("uses only HF locally and requests no browser HTTP cache", async () => {
    const f = vi.fn<typeof fetch>().mockResolvedValue(new Response(data));
    expect(await fetchGlb(receipt, signal(), vi.fn(), f)).toEqual(data);
    expect(f).toHaveBeenCalledTimes(1);
    expect(f.mock.calls[0][0]).toBe(receipt.url);
    expect(f.mock.calls[0][1]?.cache).toBe("no-store");
  });

  it("rejects a same-size corrupt complete body before rendering", async () => {
    const bad = data.slice(0);
    const bytes = new Uint8Array(bad);
    bytes[bytes.length - 1] ^= 1;
    const f = vi.fn<typeof fetch>().mockResolvedValue(new Response(bad));
    await expect(fetchGlb(receipt, signal(), vi.fn(), f)).rejects.toThrow("SHA-256 mismatch");
    expect(f).toHaveBeenCalledTimes(1);
  });

  it("manual HF mode never switches to Cloudflare", async () => {
    const f = vi.fn<typeof fetch>().mockResolvedValue(new Response(null, { status: 502 }));
    await expect(fetchGlb(receipt, signal(), vi.fn(), f, {
      ...routeOptions, mode: "hf",
    })).rejects.toThrow("502");
    expect(f).toHaveBeenCalledTimes(1);
  });

  it("rejects an explicit Cloudflare request without a proxy", async () => {
    const f = vi.fn<typeof fetch>();
    await expect(fetchGlb(receipt, signal(), vi.fn(), f, { mode: "cloudflare" })).rejects.toThrow("unavailable");
    expect(f).not.toHaveBeenCalled();
  });
});
