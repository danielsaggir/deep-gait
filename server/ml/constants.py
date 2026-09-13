"""Trained DeepGait contract. Values match reference/best_gait_verifier.pth."""

from pathlib import Path

NUM_JOINTS = 17
IN_CHANNELS = 8
SEQUENCE_LENGTH = 64
EMBEDDING_DIM = 128
HIDDEN_DIM = 256
# Same-person probability bands. A single 0.5 cut treated every borderline
# phone-video pair as a match; these cuts keep "likely" for clearer scores.
THRESHOLDS = {
    "strongMatch": 0.85,
    "likelyMatch": 0.70,
    "uncertain": 0.40,
    "likelyDifferent": 0.25,
}
DECISION_THRESHOLD = THRESHOLDS["likelyMatch"]


def verdict_from_probability(prob: float) -> str:
    if prob >= THRESHOLDS["strongMatch"]:
        return "STRONG_MATCH"
    if prob >= THRESHOLDS["likelyMatch"]:
        return "LIKELY_MATCH"
    if prob >= THRESHOLDS["uncertain"]:
        return "UNCERTAIN"
    if prob >= THRESHOLDS["likelyDifferent"]:
        return "LIKELY_DIFFERENT"
    return "STRONG_DIFFERENT"

# CASIA-B native capture. Pose xy is isotropically scaled so image width → 320,
# then the detected person height is mapped to ~200 px (a full-frame CASIA walker).
CASIA_IMAGE_WIDTH = 320.0
CASIA_PERSON_HEIGHT = 200.0
TARGET_FPS = 25.0

# When the encoder collapses two unlike clips onto nearly the same embedding
# (typical of phone / front-view footage), trust kinematics over the classifier.
EMBEDDING_COLLAPSE_COSINE = 0.88

MIN_DETECTED_FRAMES = 16
MIN_DETECTION_COVERAGE = 0.25

# Physical body edges for visualization (no self-loops). Same links as the ST-GCN graph.
SKELETON_EDGES = [
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (11, 12),
    (5, 11),
    (6, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
]

ML_DIR = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = ML_DIR / "weights" / "best_gait_verifier.pth"
YOLO_POSE_WEIGHTS = str(ML_DIR / "weights" / "yolo11n-pose.pt")
