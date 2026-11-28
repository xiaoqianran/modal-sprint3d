import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";
import { fetchGlb, type Asset, type TransferAttempt, type TransferMode, type TransferSource } from "./assets";

export type ViewMode = "pbr" | "clay" | "wire" | "normal";
export type Quality = "auto" | "full" | "low";
export type Lighting = "studio" | "neutral" | "cinematic";
export type CameraPreset = "perspective" | "front" | "side" | "top";

export interface LoadTimings {
  queueMs: number;
  transferMs: number;
  firstByteMs: number | null;
  decodeMs: number;
  prepareMs: number;
  firstRenderMs: number;
  totalMs: number;
  reused: boolean;
  attempts: TransferAttempt[];
}
export interface RenderMetrics {
  mode: "idle" | "interactive" | "rotating";
  fps: number | null;
  frameMs: number;
  drawCalls: number;
  triangles: number;
  geometries: number;
  textures: number;
  frames: number;
  width: number;
  height: number;
  pixelRatio: number;
}
export interface LoadResult { stats: ModelStats; timings: LoadTimings; }

/** Keep the number of render pixels bounded even at very large viewport sizes. */
export function renderPixelRatio(width: number, height: number, dpr: number,
    quality: Quality, moving: boolean): number {
  const area = Math.max(1, width) * Math.max(1, height);
  const full = Math.min(Math.max(0.1, dpr || 1), 2, Math.sqrt(2_500_000 / area));
  return quality === "low" ? full * 0.65 : quality === "auto" && moving ? full * 0.7 : full;
}
export type LoadProgress =
  | { stage: "download"; received: number; total: number; source: TransferSource; attempt: number }
  | { stage: "decode" | "render" };
export interface ModelStats {
  meshes: number;
  vertices: number;
  triangles: number;
  textures: number;
  maxTexture: string;
  dimensions: string;
}

function collectResources(roots: THREE.Object3D[]) {
  const geometries = new Set<THREE.BufferGeometry>();
  const materials = new Set<THREE.Material>();
  const textures = new Set<THREE.Texture>();
  const skeletons = new Set<THREE.Skeleton>();
  const instances = new Set<THREE.InstancedMesh>();
  for (const root of roots) root.traverse(object => {
    if (object instanceof THREE.Mesh || object instanceof THREE.Line || object instanceof THREE.Points) {
      geometries.add(object.geometry);
      for (const material of Array.isArray(object.material) ? object.material : [object.material]) {
        materials.add(material);
        for (const value of Object.values(material)) {
          if (value instanceof THREE.Texture) textures.add(value);
        }
      }
    }
    if (object instanceof THREE.SkinnedMesh) skeletons.add(object.skeleton);
    if (object instanceof THREE.InstancedMesh) instances.add(object);
  });
  return { geometries, materials, textures, skeletons, instances };
}

/** The GLTFLoader owns these resources, not the shared viewer environment. */
export function disposeModel(roots: THREE.Object3D[]): void {
  const { geometries, materials, textures, skeletons, instances } = collectResources(roots);
  const images = new Set<ImageBitmap>();
  for (const texture of textures) {
    const image: unknown = texture.source.data;
    if (typeof ImageBitmap !== "undefined" && image instanceof ImageBitmap) images.add(image);
    texture.dispose();
  }
  for (const material of materials) material.dispose();
  for (const geometry of geometries) geometry.dispose();
  for (const skeleton of skeletons) skeleton.dispose();
  for (const instance of instances) instance.dispose();
  for (const image of images) image.close();
}

function inspectModel(root: THREE.Object3D, box: THREE.Box3): ModelStats {
  let meshes = 0, vertices = 0, triangles = 0;
  root.traverse(object => {
    if (!(object instanceof THREE.Mesh)) return;
    meshes++;
    const geometry = object.geometry;
    const positions = geometry.getAttribute("position")?.count ?? 0;
    const instances = object instanceof THREE.InstancedMesh ? object.count : 1;
    vertices += positions * instances;
    triangles += Math.floor((geometry.index?.count ?? positions) / 3) * instances;
  });
  const { textures } = collectResources([root]);
  let width = 0, height = 0;
  for (const texture of textures) {
    const image = texture.source.data as { width?: number; height?: number } | null;
    const w = image?.width ?? 0, h = image?.height ?? 0;
    if (w * h > width * height) { width = w; height = h; }
  }
  const size = box.getSize(new THREE.Vector3());
  return { meshes, vertices, triangles, textures: textures.size,
    maxTexture: width && height ? width + " × " + height : "—",
    dimensions: [size.x, size.y, size.z].map(v => Number(v.toPrecision(4))).join(" × ") };
}

/** One renderer, one visible model, one decode operation at a time. */
export class Viewer {
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private readonly camera = new THREE.PerspectiveCamera(42, 1, 0.01, 100);
  private readonly controls: OrbitControls;
  private readonly grid = new THREE.GridHelper(8, 16, 0x747b80, 0x454b50);
  private environment: THREE.WebGLRenderTarget;

  private readonly observer: ResizeObserver;
  private readonly clay = new THREE.MeshStandardMaterial({ color: 0xc8c5bf, roughness: 0.82, metalness: 0, side: THREE.DoubleSide });
  private readonly wire = new THREE.MeshBasicMaterial({ color: 0xc9d9d6, wireframe: true, side: THREE.DoubleSide });
  private readonly normal = new THREE.MeshNormalMaterial({ side: THREE.DoubleSide });
  private readonly originalMaterials = new Map<THREE.Mesh, THREE.Material | THREE.Material[]>();
  private readonly onContextStatus: (message: string | null) => void;
  private model?: { group: THREE.Group; roots: THREE.Object3D[]; sha: string; stats: ModelStats };
  private queue: Promise<unknown> = Promise.resolve();
  private frame = 0;
  private mode: ViewMode = "pbr";
  private disposed = false;
  private contextLost = false;
  private quality: Quality = "auto";
  private moving = false;
  private rendering = false;
  private settleTimer: ReturnType<typeof setTimeout> | undefined;
  private idleTimer: ReturnType<typeof setTimeout> | undefined;
  private previousFrame = 0;
  private intervals: number[] = [];
  private lastMetricsAt = 0;
  private frameCount = 0;
  private lastRenderMs = 0;
  private bufferWidth = 0;
  private bufferHeight = 0;
  private pixelRatio = 1;

  constructor(private readonly host: HTMLElement, onContextStatus: (message: string | null) => void,
      private readonly onMetrics: (metrics: RenderMetrics) => void = () => {}) {
    this.onContextStatus = onContextStatus;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: "high-performance" });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.NeutralToneMapping;
    this.renderer.toneMappingExposure = 1;
    this.renderer.domElement.setAttribute("aria-label", "3D model viewport");
    this.renderer.domElement.addEventListener("webglcontextlost", this.onLost);
    this.renderer.domElement.addEventListener("webglcontextrestored", this.onRestored);
    host.append(this.renderer.domElement);

    this.scene.background = new THREE.Color(0x24272b);
    this.environment = this.buildEnvironment();
    this.scene.environment = this.environment.texture;
    this.scene.environmentIntensity = 1.15;
    this.grid.position.y = -1;
    this.scene.add(this.grid);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = false;
    this.controls.autoRotate = false;
    this.controls.autoRotateSpeed = 1.1;
    this.controls.minDistance = 0.08;
    this.controls.maxDistance = 30;
    this.controls.addEventListener("change", this.onControlChange);
    this.controls.addEventListener("start", this.onControlStart);
    this.controls.addEventListener("end", this.onControlEnd);
    document.addEventListener("visibilitychange", this.onVisibility);
    this.observer = new ResizeObserver(this.resize);
    this.observer.observe(host);
    this.resize();
    this.resetCamera();
  }

  private buildEnvironment() {
    const generator = new THREE.PMREMGenerator(this.renderer);
    const room = new RoomEnvironment();
    try { return generator.fromScene(room, 0.04); }
    finally { room.dispose(); generator.dispose(); }
  }

  private readonly resize = () => {
    if (this.disposed || this.contextLost) return;
    const w = Math.max(1, this.host.clientWidth), h = Math.max(1, this.host.clientHeight);
    const ratio = renderPixelRatio(w, h, devicePixelRatio, this.quality,
      this.moving || (this.controls.autoRotate && !!this.model));
    if (w !== this.bufferWidth || h !== this.bufferHeight || ratio !== this.pixelRatio) {
      this.bufferWidth = w;
      this.bufferHeight = h;
      this.pixelRatio = ratio;
      this.renderer.setDrawingBufferSize(w, h, ratio);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
    }
    this.requestRender();
  };

  private readonly onLost = (event: Event) => {
    event.preventDefault();
    this.contextLost = true;
    this.stopFrames();
    this.onContextStatus("WebGL context lost. Wait for recovery or reload the page.");
  };

  private readonly onRestored = () => {
    if (this.disposed) return;
    try {
      // A PMREM render target has no backing CPU pixels after context loss.
      this.scene.environment = null;
      this.environment.dispose();
      this.environment = this.buildEnvironment();
      this.scene.environment = this.environment.texture;
      this.contextLost = false;
      this.bufferWidth = 0;
      this.resize();
      this.onContextStatus(null);
      this.requestRender();
    } catch (error) {
      this.contextLost = true;
      this.onContextStatus("WebGL recovery failed: " + String(error));
    }
  };

  private stopFrames() {
    cancelAnimationFrame(this.frame);
    this.frame = 0;
    clearTimeout(this.idleTimer);
    clearTimeout(this.settleTimer);
    this.previousFrame = 0;
    this.intervals = [];
    this.moving = false;
  }

  private readonly onVisibility = () => {
    if (document.hidden) this.stopFrames();
    else { this.resize(); this.requestRender(); }
  };

  private readonly onControlStart = () => {
    clearTimeout(this.settleTimer);
    this.moving = true;
    this.resize();
  };

  private readonly onControlChange = () => {
    if (!this.rendering) this.requestRender();
  };

  private readonly onControlEnd = () => {
    clearTimeout(this.settleTimer);
    this.settleTimer = setTimeout(() => {
      this.moving = false;
      this.resize();
    }, 160);
  };

  private renderNow(): number {
    if (this.disposed || this.contextLost || this.renderer.getContext().isContextLost()) {
      throw new Error("WebGL context unavailable");
    }
    const start = performance.now();
    this.renderer.render(this.scene, this.camera);
    if (this.renderer.getContext().isContextLost()) throw new Error("WebGL context lost while rendering");
    this.lastRenderMs = performance.now() - start;
    this.frameCount++;
    return this.lastRenderMs;
  }

  private emitMetrics(force = false, idle = false) {
    const now = performance.now();
    if (!force && now - this.lastMetricsAt < 250) return;
    this.lastMetricsAt = now;
    const rotating = !!this.model && this.controls.autoRotate;
    const mode = idle ? "idle" : rotating ? "rotating" : this.moving ? "interactive" : "idle";
    const mean = this.intervals.length >= 2
      ? this.intervals.reduce((sum, value) => sum + value, 0) / this.intervals.length : null;
    const info = this.renderer.info;
    this.onMetrics({
      mode, fps: mode === "idle" || mean === null ? null : 1000 / mean,
      frameMs: this.lastRenderMs, drawCalls: info.render.calls, triangles: info.render.triangles,
      geometries: info.memory.geometries, textures: info.memory.textures, frames: this.frameCount,
      width: this.renderer.domElement.width, height: this.renderer.domElement.height,
      pixelRatio: this.pixelRatio,
    });
  }

  private readonly requestRender = () => {
    if (this.disposed || this.contextLost || document.hidden || this.frame || this.rendering) return;
    this.frame = requestAnimationFrame(now => {
      this.frame = 0;
      if (this.disposed || this.contextLost || document.hidden) return;
      const rotating = this.controls.autoRotate && !!this.model;
      const delta = this.previousFrame ? now - this.previousFrame : 0;
      if ((rotating || this.moving) && delta > 0 && delta < 250) {
        this.intervals.push(delta);
        if (this.intervals.length > 24) this.intervals.shift();
      } else if (delta >= 250 || (!rotating && !this.moving)) {
        this.intervals = [];
      }
      this.previousFrame = now;
      this.rendering = true;
      try {
        // The angle must depend on elapsed time, not the number of frames.
        if (rotating) this.controls.update(Math.min(delta || 16.7, 100) / 1000);
        this.renderNow();
        this.emitMetrics();
      } catch (error) {
        this.onContextStatus("Rendering failed: " + String(error));
        this.controls.autoRotate = false;
      } finally { this.rendering = false; }
      clearTimeout(this.idleTimer);
      if (rotating && this.controls.autoRotate) this.requestRender();
      else this.idleTimer = setTimeout(() => {
        this.previousFrame = 0;
        this.intervals = [];
        if (!this.disposed && !this.contextLost) this.emitMetrics(true, true);
      }, 350);
    });
  };

  setQuality(quality: Quality) {
    this.quality = quality;
    this.resize();
  }

  setLighting(lighting: Lighting) {
    this.renderer.toneMapping = lighting === "cinematic" ? THREE.ACESFilmicToneMapping : THREE.NeutralToneMapping;
    this.scene.environmentIntensity = lighting === "studio" ? 1.15 : lighting === "cinematic" ? 0.95 : 1;
    this.scene.environmentRotation.y = lighting === "cinematic" ? Math.PI / 3 : 0;
    this.requestRender();
  }

  private restoreMaterials() {
    for (const [mesh, original] of this.originalMaterials) mesh.material = original;
  }

  setMode(mode: ViewMode) {
    this.mode = mode;
    this.restoreMaterials();
    if (mode !== "pbr") {
      const override = mode === "clay" ? this.clay : mode === "wire" ? this.wire : this.normal;
      for (const [mesh, original] of this.originalMaterials) {
        mesh.material = Array.isArray(original) ? original.map(() => override) : override;
      }
    }
    this.requestRender();
  }

  setGrid(visible: boolean) {
    this.grid.visible = visible;
    this.requestRender();
  }

  setRotation(enabled: boolean) {
    this.controls.autoRotate = enabled;
    this.previousFrame = 0;
    this.intervals = [];
    this.resize();
  }

  setExposure(value: number) {
    this.renderer.toneMappingExposure = Math.max(0.3, Math.min(2.5, value));
    this.requestRender();
  }

  setBackground(color: string) {
    this.scene.background = new THREE.Color(color);
    this.requestRender();
  }

  resetCamera(preset: CameraPreset = "perspective") {
    const vertical = THREE.MathUtils.degToRad(this.camera.fov);
    const horizontal = 2 * Math.atan(Math.tan(vertical / 2) * this.camera.aspect);
    const distance = 1.16 / Math.sin(Math.min(vertical, horizontal) / 2);
    this.controls.target.set(0, 0, 0);
    const directions: Record<CameraPreset, [number, number, number]> = {
      perspective: [1.3, 0.85, 1.6], front: [0, 0, 1], side: [1, 0, 0], top: [0, 1, 0.0001],
    };
    this.camera.position.set(...directions[preset]).normalize().multiplyScalar(distance);
    this.controls.update();
    this.requestRender();
  }

  clear() {
    if (!this.model) return;
    this.restoreMaterials();
    this.originalMaterials.clear();
    this.scene.remove(this.model.group);
    disposeModel(this.model.roots);
    this.model = undefined;
    this.renderer.renderLists.dispose();
    this.resize();
  }

  /**
   * Abort fetch immediately on selection change. GLTF parsing is not abortable,
   * so serialize it and dispose any result that is no longer selected.
   */
  load(asset: Asset, signal: AbortSignal, progress: (value: LoadProgress) => void, mode: TransferMode = "auto"): Promise<LoadResult> {
    const requested = performance.now();
    const operation = this.queue.then(async () => {
      signal.throwIfAborted();
      if (this.disposed || this.contextLost) throw new Error("Viewer unavailable");
      const queueMs = performance.now() - requested;
      if (this.model?.sha === asset.sha256) {
        return { stats: this.model.stats, timings: { queueMs, transferMs: 0, firstByteMs: null,
          decodeMs: 0, prepareMs: 0, firstRenderMs: 0, totalMs: performance.now() - requested, reused: true, attempts: [] } };
      }
      this.clear();
      const transferStart = performance.now();
      let firstByteMs: number | null = null;
      let source: TransferSource = "hf", attempt = 0;
      const attempts: TransferAttempt[] = [];
      const buffer = await fetchGlb(asset, signal, (received, total) => {
        if (received > 0 && firstByteMs === null) firstByteMs = performance.now() - transferStart;
        progress({ stage: "download", received, total, source, attempt });
      }, fetch, { mode, onAttempt: (record, index) => {
        attempts[index] = record;
        source = record.source;
        attempt = index;
      }});
      const transferMs = performance.now() - transferStart;
      signal.throwIfAborted();
      progress({ stage: "decode" });
      const decodeStart = performance.now();
      // Per-load manager: track embedded image URLs even if parsing rejects.
      const blobUrls = new Set<string>();
      let parseSettled = false;
      let resourceFailed = false;
      const manager = new THREE.LoadingManager();
      manager.onError = () => { resourceFailed = true; };
      manager.setURLModifier(url => {
        if (!url.startsWith("blob:") && !url.startsWith("data:")) throw new Error("External model resource blocked");
        if (parseSettled) {
          if (url.startsWith("blob:")) URL.revokeObjectURL(url);
          throw new Error("Model parse already finished");
        }
        if (url.startsWith("blob:")) blobUrls.add(url);
        return url;
      });
      const loader = new GLTFLoader(manager).setMeshoptDecoder(MeshoptDecoder);
      const gltf = await loader.parseAsync(buffer, "").finally(() => {
        parseSettled = true;
        for (const url of blobUrls) URL.revokeObjectURL(url);
        blobUrls.clear();
      });
      const decodeMs = performance.now() - decodeStart;
      const prepareStart = performance.now();
      const roots = [...new Set([gltf.scene, ...gltf.scenes])];
      let installed = false;
      try {
        signal.throwIfAborted();
        if (this.disposed || this.contextLost) throw new Error("Viewer unavailable");
        if (resourceFailed) throw new Error("GLB embedded resource could not be decoded");
        gltf.scene.updateMatrixWorld(true);
        const box = new THREE.Box3().setFromObject(gltf.scene);
        const sphere = box.getBoundingSphere(new THREE.Sphere());
        if (box.isEmpty() || !Number.isFinite(sphere.radius) || sphere.radius <= 0 ||
            ![sphere.center.x, sphere.center.y, sphere.center.z].every(Number.isFinite)) {
          throw new Error("Model has no finite geometry");
        }
        const stats = inspectModel(gltf.scene, box);
        if (!stats.meshes || !stats.triangles) throw new Error("Model has no renderable triangles");
        // Preserve full texture resolution; anisotropic filtering improves oblique surfaces.
        const anisotropy = Math.min(8, this.renderer.capabilities.getMaxAnisotropy());
        for (const texture of collectResources(roots).textures) texture.anisotropy = anisotropy;
        const group = new THREE.Group();
        group.add(gltf.scene);
        group.scale.setScalar(1 / sphere.radius);
        group.position.copy(sphere.center).multiplyScalar(-1 / sphere.radius);
        this.grid.position.y = (box.min.y - sphere.center.y) / sphere.radius - 0.012;
        this.scene.add(group);
        this.model = { group, roots, sha: asset.sha256, stats };
        installed = true;
        gltf.scene.traverse(object => {
          if (object instanceof THREE.Mesh) this.originalMaterials.set(object, object.material);
        });
        this.setMode(this.mode);
        this.resetCamera();
        this.resize();
        const prepareMs = performance.now() - prepareStart;
        signal.throwIfAborted();
        progress({ stage: "render" });
        // Success is reported only after a real render submission, not after parsing.
        cancelAnimationFrame(this.frame);
        this.frame = 0;
        const firstRenderMs = this.renderNow();
        this.emitMetrics(true);
        if (this.controls.autoRotate) this.requestRender();
        return { stats, timings: { queueMs, transferMs, firstByteMs, decodeMs, prepareMs,
          firstRenderMs, totalMs: performance.now() - requested, reused: false, attempts } };
      } catch (error) {
        if (installed) this.clear();
        else disposeModel(roots);
        throw error;
      }
    });
    this.queue = operation.catch(() => {});
    return operation;
  }

  screenshot(): Promise<Blob> {
    if (!this.model || this.disposed || this.contextLost) return Promise.reject(new Error("No active model"));
    try { this.renderNow(); }
    catch (error) { return Promise.reject(error); }
    return new Promise((resolve, reject) => {
      this.renderer.domElement.toBlob(blob => blob ? resolve(blob) : reject(new Error("Screenshot failed")), "image/png");
    });
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    this.stopFrames();
    this.observer.disconnect();
    document.removeEventListener("visibilitychange", this.onVisibility);
    this.controls.removeEventListener("change", this.onControlChange);
    this.controls.removeEventListener("start", this.onControlStart);
    this.controls.removeEventListener("end", this.onControlEnd);
    this.controls.dispose();
    this.clear();
    this.grid.dispose();
    this.clay.dispose();
    this.wire.dispose();
    this.normal.dispose();
    this.environment.dispose();
    this.renderer.domElement.removeEventListener("webglcontextlost", this.onLost);
    this.renderer.domElement.removeEventListener("webglcontextrestored", this.onRestored);
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}
