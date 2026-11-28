const HUB = "https://huggingface.co";
const BUCKET = "seachen/modal-vllm-sglang-assets";
const PREFIX = "/api/hf";
const SCOPE = "sprint3d(?:/trials/modal-sprint3d-trial-[A-Za-z0-9-]{1,44})?";
const OBJECT = new RegExp("^" + SCOPE + "/(?:jobs/[A-Za-z0-9_-]{1,80}\\.json|assets/sha256/[a-f0-9]{64}\\.glb)$");
const TREE = new RegExp("^(?:sprint3d/trials|" + SCOPE + "/jobs)?$");
type Route = { url: URL; kind: "tree" | "index" | "glb" | "events" };

export function route(url: URL): Route | null {
  const path = url.pathname;
  const api = PREFIX + "/api/buckets/" + BUCKET + "/";
  const objects = PREFIX + "/buckets/" + BUCKET + "/resolve/";
  let kind: Route["kind"];
  const allowed = new Set<string>();
  if (path === api + "events") {
    kind = "events";
    allowed.add("cursor");
  } else if (path === api + "tree" || path.startsWith(api + "tree/")) {
    const tail = path.slice((api + "tree").length).replace(/^\//, "");
    if (!TREE.test(tail)) return null;
    kind = "tree";
    for (const key of ["recursive", "expand", "cursor", "limit"]) allowed.add(key);
  } else if (path.startsWith(objects) && OBJECT.test(path.slice(objects.length))) {
    kind = path.endsWith(".glb") ? "glb" : "index";
  } else return null;
  for (const [key, value] of url.searchParams) {
    if (!allowed.has(key) || url.searchParams.getAll(key).length !== 1 || value.length > 4096) return null;
    if (key === "recursive" && value !== "false") return null;
    if (key === "expand" && !["true", "false"].includes(value)) return null;
    if (key === "limit" && (!/^\d{1,4}$/.test(value) || Number(value) < 1 || Number(value) > 1000)) return null;
  }
  return { url: new URL(HUB + path.slice(PREFIX.length) + url.search), kind };
}

function error(status: number, message: string) {
  return new Response(message, { status, headers: { "Cache-Control": "no-store", "Content-Type": "text/plain; charset=utf-8" } });
}

function trustedRedirect(url: URL) {
  return url.protocol === "https:" && !url.username && !url.password && !url.port &&
    (url.hostname === "huggingface.co" || url.hostname.endsWith(".huggingface.co") ||
     url.hostname.endsWith(".hf.co"));
}

export async function proxy(request: Request, fetcher: typeof fetch = fetch): Promise<Response> {
  if (request.method !== "GET" && request.method !== "HEAD") return error(405, "Method not allowed");
  const target = route(new URL(request.url));
  if (!target) return error(404, "Unknown gallery resource");
  const { kind } = target;
  const headers = new Headers({ Accept: kind === "events" ? "text/event-stream" :
    kind === "glb" ? "application/octet-stream" : "application/json" });
  if (kind === "glb") headers.set("Accept-Encoding", "identity");
  const range = request.headers.get("Range");
  if (range) {
    if (kind !== "glb" || !/^bytes=(?:\d+-\d*|-\d+)$/.test(range)) return error(400, "Invalid range");
    headers.set("Range", range);
  }
  let upstream: Response;
  let url = target.url;
  try {
    // No browser cookies, authorization, CF deployment token or arbitrary destination.
    for (let redirects = 0; ; redirects++) {
      upstream = await fetcher(url.href, { method: request.method, headers, redirect: "manual", signal: request.signal });
      if (![301, 302, 303, 307, 308].includes(upstream.status)) break;
      const location = upstream.headers.get("Location");
      await upstream.body?.cancel();
      if (!location || redirects >= 4) return error(502, "Invalid upstream redirect");
      url = new URL(location, url);
      if (!trustedRedirect(url)) return error(502, "Untrusted upstream redirect");
    }
  } catch {
    return error(502, "HF upstream unavailable");
  }
  const out = new Headers();
  for (const name of ["Content-Type", "Content-Length", "Content-Encoding", "Content-Range",
      "Accept-Ranges", "ETag", "Last-Modified", "Link", "Retry-After"]) {
    const value = upstream.headers.get(name);
    if (value !== null) out.set(name, value);
  }
  out.set("X-Content-Type-Options", "nosniff");
  // Stream only. The platform caches the returned body, no clone/arrayBuffer/tee.
  const cacheable = upstream.status === 200 && request.method === "GET" && !range && kind !== "events";
  if (cacheable && kind === "glb") {
    out.set("Cache-Control", "public, max-age=31536000, immutable");

  } else if (cacheable && kind === "index") {
    out.set("Cache-Control", "public, max-age=0, s-maxage=86400");
  } else if (cacheable && kind === "tree") {
    out.set("Cache-Control", "public, max-age=0, s-maxage=15");
  } else out.set("Cache-Control", "no-store");
  // Do not serve arbitrary upstream HTML under the gallery origin.
  const type = (out.get("Content-Type") ?? "").toLowerCase();
  if (upstream.ok && ((kind === "events" && !type.includes("text/event-stream")) ||
      ((kind === "tree" || kind === "index") && !type.includes("json")))) {
    await upstream.body?.cancel();
    return error(502, "Unexpected upstream content type");
  }
  if (!upstream.ok) {
    await upstream.body?.cancel();
    return error(upstream.status, "HF HTTP " + upstream.status);
  }
  if (kind === "glb") out.set("Content-Type", "model/gltf-binary");
  return new Response(upstream.body, { status: upstream.status, headers: out });
}

export default {
  fetch(request: Request, env: { ASSETS: { fetch(request: Request): Promise<Response> } }) {
    return new URL(request.url).pathname.startsWith("/api/") ? proxy(request) : env.ASSETS.fetch(request);
  },
};
