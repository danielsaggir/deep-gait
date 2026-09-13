export type Verdict =
  | "STRONG_MATCH"
  | "LIKELY_MATCH"
  | "UNCERTAIN"
  | "LIKELY_DIFFERENT"
  | "STRONG_DIFFERENT";

export type DecisionThresholds = {
  strongMatch: number;
  likelyMatch: number;
  uncertain: number;
  likelyDifferent: number;
};

export type PoseJoint = {
  x: number;
  y: number;
  confidence?: number;
};

export type PoseFrame = {
  timestamp: number;
  detected?: boolean;
  joints: PoseJoint[];
};

export type AnalysisSuccess = {
  result: {
    samePersonProbability: number;
    cosineSimilarity: number;
    threshold: number;
    thresholds: DecisionThresholds;
    verdict: Verdict;
  };
  subjectA: Record<string, unknown>;
  subjectB: Record<string, unknown>;
  model: Record<string, unknown>;
  timing: Record<string, unknown>;
};

export type AnalysisErrorBody = {
  error: {
    code: string;
    message: string;
    subject?: string;
  };
};
