import { describe, expect, it } from "vitest";
import { DEFAULT_THRESHOLDS, verdictInfo } from "../utils/verdict";

describe("verdict summaries", () => {
  it("quotes the default bands", () => {
    expect(verdictInfo("STRONG_MATCH").summary(0.9, DEFAULT_THRESHOLDS)).toContain("85% band");
    expect(verdictInfo("UNCERTAIN").summary(0.55, DEFAULT_THRESHOLDS)).toContain(
      "between the 40% and 70% bands"
    );
    expect(verdictInfo("STRONG_DIFFERENT").summary(0.1, DEFAULT_THRESHOLDS)).toContain("25% band");
  });

  it("follows server-provided thresholds instead of the defaults", () => {
    const thresholds = { strongMatch: 0.9, likelyMatch: 0.75, uncertain: 0.45, likelyDifferent: 0.3 };
    expect(verdictInfo("STRONG_MATCH").summary(0.92, thresholds)).toContain("90% band");
    expect(verdictInfo("LIKELY_MATCH").summary(0.8, thresholds)).toContain("75% likely-match band");
    expect(verdictInfo("UNCERTAIN").summary(0.6, thresholds)).toContain(
      "between the 45% and 75% bands"
    );
    expect(verdictInfo("LIKELY_DIFFERENT").summary(0.35, thresholds)).toContain("45% uncertain band");
    expect(verdictInfo("STRONG_DIFFERENT").summary(0.2, thresholds)).toContain("30% band");
  });
});
