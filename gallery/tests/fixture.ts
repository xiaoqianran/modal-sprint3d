import { createHash } from "node:crypto";
import type { Asset } from "../src/assets";

export const BUCKET = "seachen/modal-vllm-sglang-assets";
export const BASE = "https://huggingface.co/buckets/" + BUCKET + "/resolve/";
export const SHA = createHash("sha256").update(new Uint8Array(triangleGlb())).digest("hex");
export const RELEASE = "b".repeat(64);
export const TRIAL = "sprint3d/trials/modal-sprint3d-trial-gallery-test";

/** Minimal self-contained triangle GLB, generated without GPU or real HF assets. */
export function triangleGlb(extra: Record<string, unknown> = {}): ArrayBuffer {
  const binary = new Float32Array([-1, -1, 0, 1, -1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1]);
  const doc = {
    asset: { version: "2.0" },
    scene: 0, scenes: [{ nodes: [0] }], nodes: [{ mesh: 0 }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1 }, material: 0 }] }],
    materials: [{ pbrMetallicRoughness: { baseColorFactor: [0.65, 0.45, 0.22, 1], roughnessFactor: 0.7 } }],
    buffers: [{ byteLength: binary.byteLength }],
    bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: 36 }, { buffer: 0, byteOffset: 36, byteLength: 36 }],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 3, type: "VEC3", min: [-1, -1, 0], max: [1, 1, 0] },
      { bufferView: 1, componentType: 5126, count: 3, type: "VEC3" },
    ],
    ...extra,
  };
  const json = new TextEncoder().encode(JSON.stringify(doc));
  const padded = Math.ceil(json.length / 4) * 4;
  const buffer = new ArrayBuffer(20 + padded + 8 + binary.byteLength);
  const view = new DataView(buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, buffer.byteLength, true);
  view.setUint32(12, padded, true);
  view.setUint32(16, 0x4e4f534a, true);
  new Uint8Array(buffer, 20, padded).fill(0x20);
  new Uint8Array(buffer, 20, json.length).set(json);
  view.setUint32(20 + padded, binary.byteLength, true);
  view.setUint32(24 + padded, 0x004e4942, true);
  new Uint8Array(buffer, 28 + padded).set(new Uint8Array(binary.buffer));
  return buffer;
}

export function asset(id = "job-a", scope = "sprint3d", sha = SHA, size = triangleGlb().byteLength): Asset {
  const asset_path = scope + "/assets/sha256/" + sha + ".glb";
  return { version: 1, job_id: id, release: RELEASE, size, sha256: sha, asset_path, url: BASE + asset_path };
}
