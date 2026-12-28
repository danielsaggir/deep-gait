import type { AnalysisResult } from "../types/analysis";

export type Verdict = AnalysisResult["result"]["verdict"];

export const DEFAULT_THRESHOLDS = {
  strongMatch: 0.85,
  likelyMatch: 0.7,
  uncertain: 0.4,
  likelyDifferent: 0.25,
} as const;

export type Thresholds = {
  strongMatch: number;
  likelyMatch: number;
  uncertain: number;
  likelyDifferent: number;
};

type VerdictInfo = {
  headline: string;
  summary: (probability: number, thresholds: Thresholds) => string;
  tone: "is-match" | "is-uncertain" | "is-diff";
  reactor: "match" | "uncertain" | "different";
  isMatch: boolean;
};

export const VERDICT: Record<Verdict, VerdictInfo> = {
  STRONG_MATCH: {
    headline: "Strong match",
    summary: (p, t) =>
      `The verifier is quite sure both clips show the same walker (${(p * 100).toFixed(1)}%, at or above the ${(t.strongMatch * 100).toFixed(0)}% band).`,
    tone: "is-match",
    reactor: "match",
    isMatch: true,
  },
  LIKELY_MATCH: {
    headline: "Likely the same person",
    summary: (p, t) =>
      `The verifier puts the probability that both clips show the same walker at ${(p * 100).toFixed(1)}%, above the ${(t.likelyMatch * 100).toFixed(0)}% likely-match band.`,
    tone: "is-match",
    reactor: "match",
    isMatch: true,
  },
  UNCERTAIN: {
    headline: "Too close to call",
    summary: (p, t) =>
      `The score is ${(p * 100).toFixed(1)}% — between the ${(t.uncertain * 100).toFixed(0)}% and ${(t.likelyMatch * 100).toFixed(0)}% bands. That is not enough to call a match or a difference.`,
    tone: "is-uncertain",
    reactor: "uncertain",
    isMatch: false,
  },
  LIKELY_DIFFERENT: {
    headline: "Likely different people",
    summary: (p, t) =>
      `The verifier puts the probability that both clips show the same walker at ${(p * 100).toFixed(1)}%, below the ${(t.uncertain * 100).toFixed(0)}% uncertain band.`,
    tone: "is-diff",
    reactor: "different",
    isMatch: false,
  },
  STRONG_DIFFERENT: {
    headline: "Strongly different",
    summary: (p, t) =>
      `The verifier is quite sure these are different walkers (${(p * 100).toFixed(1)}%, below the ${(t.likelyDifferent * 100).toFixed(0)}% band).`,
    tone: "is-diff",
    reactor: "different",
    isMatch: false,
  },
};

export function verdictInfo(verdict: Verdict): VerdictInfo {
  return VERDICT[verdict];
}
