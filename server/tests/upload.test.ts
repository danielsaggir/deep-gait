import { describe, expect, it } from "vitest";
import { storedFilename } from "../src/middleware/upload.js";

describe("storedFilename", () => {
  it("never repeats for identical original names", () => {
    const names = new Set(
      Array.from({ length: 100 }, () => storedFilename("video.mp4"))
    );
    expect(names.size).toBe(100);
  });

  it("keeps the original name recognizable and sanitizes unsafe characters", () => {
    expect(storedFilename("my walk (1).mp4")).toMatch(
      /^\d+-[0-9a-f]{8}-my_walk__1_\.mp4$/
    );
  });
});
