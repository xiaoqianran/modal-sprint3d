import { existsSync, readFileSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL(".", import.meta.url));
const env = { ...process.env };
const envFile = new URL("../.env", import.meta.url);
for (const line of (existsSync(envFile) ? readFileSync(envFile, "utf8") : "").split(/\r?\n/)) {
  const m = line.match(/^\s*(CLOUDFLARE_ACCOUNT_ID|CLOUDFLARE_API_TOKEN)\s*=\s*(\S+)\s*$/);
  if (m && !env[m[1]]) env[m[1]] = m[2];
}
for (const key of ["CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN"]) {
  if (!env[key]) throw new Error("Missing " + key);
}
env.VITE_HF_PROXY = "1";
env.VITE_HF_BUCKET = "seachen/modal-vllm-sglang-assets";
const buildEnv = { ...env };
delete buildEnv.CLOUDFLARE_ACCOUNT_ID;
delete buildEnv.CLOUDFLARE_API_TOKEN;
function run(path, args, childEnv = buildEnv) {
  const result = spawnSync(process.execPath, [fileURLToPath(new URL(path, import.meta.url)), ...args],
    { cwd: root, env: childEnv, stdio: "inherit" });
  if (result.error) throw result.error;
  if (result.status !== 0) process.exit(result.status ?? 1);
}
run("./node_modules/typescript/bin/tsc", ["--noEmit"]);
run("./node_modules/vite/bin/vite.js", ["build"]);
run("./node_modules/wrangler/bin/wrangler.js", ["deploy", ...process.argv.slice(2)], env);
