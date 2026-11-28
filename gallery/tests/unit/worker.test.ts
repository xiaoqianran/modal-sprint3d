import { describe, expect, it, vi } from "vitest";
import { proxy, route } from "../../worker";
import { transportUrl } from "../../src/assets";

const site = "https://gallery.example";
const bucket = "seachen/modal-vllm-sglang-assets";
const tree = "/api/hf/api/buckets/" + bucket + "/tree/sprint3d/jobs?recursive=false&expand=true";
const index = "/api/hf/buckets/" + bucket + "/resolve/sprint3d/jobs/job-1.json";
const glb = "/api/hf/buckets/" + bucket + "/resolve/sprint3d/assets/sha256/" + "a".repeat(64) + ".glb";
const events = "/api/hf/api/buckets/" + bucket + "/events?cursor=abc";
const request = (path: string, init?: RequestInit) => new Request(site + path, init);

describe("Cloudflare HF proxy", () => {
  it("preserves canonical receipt URLs, including pagination query", () => {
    expect(transportUrl("https://huggingface.co" + tree.slice(7), site)).toBe(site + tree);
    expect(transportUrl("https://huggingface.co" + index.slice(7))).toBe("https://huggingface.co" + index.slice(7));
    expect(() => transportUrl("https://evil.example/a", site)).toThrow();
  });
  it.each(["/api/hf/https://evil.example", tree.replace(bucket, "other/bucket"), tree.replace("sprint3d/jobs","private/jobs"),
    tree.replace("recursive=false","recursive=true"), index + "?download=true", glb.replace(/a{64}/,"../secret"), events+"&x=1"
  ])("rejects unapproved resource %s", async path => {
    const fetcher = vi.fn();
    expect((await proxy(request(path), fetcher)).status).toBe(404);
    expect(fetcher).not.toHaveBeenCalled();
  });
  it("allows trial assets and cursor pagination", () => {
    expect(route(new URL(site + index.replace("/sprint3d/jobs", "/sprint3d/trials/modal-sprint3d-trial-delivery-c4da3b02fbff/jobs")))?.kind).toBe("index");
    expect(route(new URL(site + tree + "&cursor=next"))?.kind).toBe("tree");
  });
  it("strips user credentials, caches only public metadata", async () => {
    const f = vi.fn(async (_url: string, _init: RequestInit) => new Response("[]", { headers: {
      "Content-Type": "application/json", "Set-Cookie": "x=y", Link: '<https://huggingface.co/next>; rel="next"'
    }}));
    const r = await proxy(request(tree, { headers: { Authorization: "Bearer private", Cookie: "x=y" }}), f as unknown as typeof fetch);
    expect(r.status).toBe(200);
    expect(r.headers.get("Cache-Control")).toContain("s-maxage=15");
    expect(r.headers.get("Set-Cookie")).toBeNull();
    const h = new Headers(f.mock.calls[0][1].headers);
    expect(h.has("Authorization")).toBe(false);
    expect(h.has("Cookie")).toBe(false);
    expect(r.headers.get("Link")).toContain("rel=");
  });
  it("streams redirect target with immutable cache policy", async () => {
    const f = vi.fn<typeof fetch>()
      .mockResolvedValueOnce(new Response(null,{status:302,headers:{Location:"https://us.aws.cdn.hf.co/file?signature=x"}}))
      .mockResolvedValueOnce(new Response(new Uint8Array([1,2,3]),{headers:{"Content-Type":"application/octet-stream"}}));
    const r = await proxy(request(glb), f);
    expect(r.headers.get("Cache-Control")).toContain("immutable");
    expect(r.headers.get("Content-Type")).toBe("model/gltf-binary");
    expect([...new Uint8Array(await r.arrayBuffer())]).toEqual([1,2,3]);
    expect(f).toHaveBeenCalledTimes(2);
  });
  it("blocks foreign redirect without fetching it", async () => {
    const f = vi.fn<typeof fetch>().mockResolvedValue(new Response(null,{status:302,headers:{Location:"https://evil.example"}}));
    expect((await proxy(request(glb), f)).status).toBe(502);
    expect(f).toHaveBeenCalledTimes(1);
  });
  it("does not cache partial, SSE or error responses", async () => {
    const partial = vi.fn<typeof fetch>().mockResolvedValue(new Response("x",{status:206,headers:{"Content-Range":"bytes 0-0/3"}}));
    const r = await proxy(request(glb,{headers:{Range:"bytes=0-0"}}),partial);
    expect(r.status).toBe(206);
    expect(r.headers.get("Content-Range")).toBe("bytes 0-0/3");
    expect(r.headers.get("Cache-Control")).toBe("no-store");
    const s = await proxy(request(events), vi.fn<typeof fetch>().mockResolvedValue(new Response("event: ready\n\n",{headers:{"Content-Type":"text/event-stream"}})));
    expect(s.headers.get("Cache-Control")).toBe("no-store");
    const e = await proxy(request(index),vi.fn<typeof fetch>().mockResolvedValue(new Response("oops",{status:404})));
    expect(e.status).toBe(404);
    expect(e.headers.get("Cache-Control")).toBe("no-store");
  });
  it("rejects HTML metadata and non-read methods", async () => {
    const f = vi.fn<typeof fetch>().mockResolvedValue(new Response("<html>",{headers:{"Content-Type":"text/html"}}));
    expect((await proxy(request(index), f)).status).toBe(502);
    expect((await proxy(request(tree,{method:"POST"}), f)).status).toBe(405);
  });
});
