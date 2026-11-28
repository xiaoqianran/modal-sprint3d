import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { followBucket } from "../../src/assets";
import { BUCKET, TRIAL } from "../fixture";

class FakeSource {
  static opened: FakeSource[] = [];
  readonly listeners = new Map<string, (event: Event) => void>();
  closed = false;
  onerror: (() => void) | null = null;
  constructor(readonly url: string, readonly options?: EventSourceInit) {
    FakeSource.opened.push(this);
  }
  addEventListener(type: string, listener: (event: Event) => void) {
    this.listeners.set(type, listener);
  }
  emit(type: string, data: unknown) {
    this.listeners.get(type)?.({ data: JSON.stringify(data) } as MessageEvent);
  }
  close() { this.closed = true; }
}
beforeEach(() => {
  vi.useFakeTimers();
  FakeSource.opened = [];
  vi.stubGlobal("EventSource", FakeSource);
});
afterEach(() => {
  vi.clearAllTimers();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("HF live follow", () => {
  it("reconciles on ready, coalesces job events and resumes the last cursor", () => {
    const refresh = vi.fn(), status = vi.fn();
    const stop = followBucket(BUCKET, refresh, status);
    const a = FakeSource.opened[0];
    expect(a.options?.withCredentials).toBe(false);
    expect(new URL(a.url).searchParams.has("cursor")).toBe(false);
    a.emit("ready", { cursor: "first" });
    expect(status).toHaveBeenLastCalledWith("Live");
    vi.advanceTimersByTime(400);
    expect(refresh).toHaveBeenCalledTimes(1);
    a.emit("changes", { cursor: "second", changes: [{ path: "sprint3d/assets/sha256/model.glb", op: "add" }] });
    vi.advanceTimersByTime(500);
    expect(refresh).toHaveBeenCalledTimes(1);
    a.emit("changes", { cursor: "third", changes: [{ path: "sprint3d/jobs/job-a.json", op: "add" }] });
    vi.advanceTimersByTime(250);
    a.emit("changes", { cursor: "fourth", changes: [{ path: TRIAL + "/jobs/job-b.json", op: "delete" }] });
    vi.advanceTimersByTime(150);
    expect(refresh).toHaveBeenCalledTimes(2);
    a.emit("reconnect", { cursor: "final" });
    expect(a.closed).toBe(true);
    vi.advanceTimersByTime(3000);
    const b = FakeSource.opened[1];
    expect(new URL(b.url).searchParams.get("cursor")).toBe("final");
    a.emit("ready", { cursor: "stale" });
    b.emit("ready", { cursor: "fresh" });
    vi.advanceTimersByTime(400);
    expect(refresh).toHaveBeenCalledTimes(3);
    b.emit("reset", { reason: "cursor_too_old" });
    expect(b.closed).toBe(true);
    vi.advanceTimersByTime(3000);
    expect(new URL(FakeSource.opened[2].url).searchParams.has("cursor")).toBe(false);
    expect(refresh).toHaveBeenCalledTimes(4);
    stop();
    expect(FakeSource.opened[2].closed).toBe(true);
    expect(status).toHaveBeenLastCalledWith("Manual");
    expect(vi.getTimerCount()).toBe(0);
  });
  it("times out stalled handshakes and stops all retries when disabled", () => {
    const refresh = vi.fn(), status = vi.fn();
    const stop = followBucket(BUCKET, refresh, status);
    vi.advanceTimersByTime(25_000);
    expect(FakeSource.opened[0].closed).toBe(true);
    expect(status).toHaveBeenLastCalledWith("Offline · retrying");
    vi.advanceTimersByTime(3000);
    const retry = FakeSource.opened[1];
    retry.onerror?.();
    vi.advanceTimersByTime(5999);
    expect(FakeSource.opened).toHaveLength(2);
    stop();
    vi.advanceTimersByTime(100_000);
    expect(FakeSource.opened).toHaveLength(2);
    expect(refresh).not.toHaveBeenCalled();
  });
});
