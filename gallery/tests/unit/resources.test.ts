import { describe, expect, it, vi } from "vitest";
import * as THREE from "three";
import { disposeModel, renderPixelRatio } from "../../src/viewer";

describe("model ownership", () => {
  it("disposes shared geometries, materials and textures only once", () => {
    const geometry = new THREE.BoxGeometry();
    const texture = new THREE.Texture();
    const material = new THREE.MeshStandardMaterial({ map: texture, roughnessMap: texture });
    const first = new THREE.Group(), second = new THREE.Group();
    first.add(new THREE.Mesh(geometry, material));
    second.add(new THREE.Mesh(geometry, material));
    const g = vi.spyOn(geometry, "dispose");
    const t = vi.spyOn(texture, "dispose");
    const m = vi.spyOn(material, "dispose");
    disposeModel([first, second]);
    expect(g).toHaveBeenCalledTimes(1);
    expect(t).toHaveBeenCalledTimes(1);
    expect(m).toHaveBeenCalledTimes(1);
  });
});

describe("render quality", () => {
  it("preserves high quality at rest and lowers resolution during interaction", () => {
    const full = renderPixelRatio(1000, 600, 2, "full", false);
    expect(renderPixelRatio(1000, 600, 2, "auto", false)).toBe(full);
    expect(renderPixelRatio(1000, 600, 2, "auto", true)).toBeCloseTo(full * 0.7);
    expect(renderPixelRatio(1000, 600, 2, "low", false)).toBeCloseTo(full * 0.65);
    expect(renderPixelRatio(1000, 600, 2, "full", true)).toBe(full);
  });
  it("caps the actual drawing-buffer area on an ultrawide display", () => {
    const width = 7680, height = 2160;
    const ratio = renderPixelRatio(width, height, 3, "full", false);
    expect(width * height * ratio * ratio).toBeLessThanOrEqual(2_500_001);
  });
});
describe("instanced resource ownership", () => {
  it("disposes the instance-specific buffers once", () => {
    const geometry = new THREE.BoxGeometry();
    const material = new THREE.MeshStandardMaterial();
    const mesh = new THREE.InstancedMesh(geometry, material, 2);
    const dispose = vi.spyOn(mesh, "dispose");
    const root = new THREE.Group();
    root.add(mesh);
    disposeModel([root, mesh]);
    expect(dispose).toHaveBeenCalledTimes(1);
  });
});
