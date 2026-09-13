from __future__ import annotations

import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / "server"


def test_pickle_cli_inference():
    tree = ROOT / "data" / "processed" / "casia_b_hrnet"
    pkls = sorted(tree.rglob("*.pkl")) if tree.exists() else []
    usable = [p for p in pkls if p.stat().st_size > 1000][:2]
    if len(usable) < 2:
        pytest.skip("CASIA-B pickles not present")

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "ml.inference",
            "--skeleton-a",
            str(usable[0]),
            "--skeleton-b",
            str(usable[1]),
            "--checkpoint",
            str(SERVER / "ml" / "weights" / "best_gait_verifier.pth"),
        ],
        cwd=str(ROOT),
        env={**dict(**{k: v for k, v in __import__("os").environ.items()}), "PYTHONPATH": str(SERVER)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert "result" in payload
    prob = payload["result"]["samePersonProbability"]
    assert 0.0 <= prob <= 1.0
    assert payload["result"]["threshold"] == 0.7
    assert payload["result"]["thresholds"]["likelyMatch"] == 0.7
    assert payload["result"]["verdict"] in (
        "STRONG_MATCH",
        "LIKELY_MATCH",
        "UNCERTAIN",
        "LIKELY_DIFFERENT",
        "STRONG_DIFFERENT",
    )
    assert payload["model"]["inputChannels"] == 8
    assert len(payload["subjectA"]["embedding"]) == 128
    assert len(payload["subjectA"]["gaitSignature"]["velocityMagnitude"]) == 64


def _write_walker(path: Path, shoulder: float, leg: float, cadence: float, seed: int) -> None:
    rng = np.random.default_rng(seed)
    seq = np.zeros((80, 17, 2), dtype=np.float32)
    for t in range(80):
        phase = 2 * np.pi * cadence * t / 25.0
        swing = 16 * np.sin(phase)
        seq[t] = [
            [160, 45],
            [155, 40],
            [165, 40],
            [148, 42],
            [172, 42],
            [160 - shoulder, 80],
            [160 + shoulder, 80],
            [160 - shoulder - 8, 112],
            [160 + shoulder + 8, 112],
            [160 - shoulder - 4, 148],
            [160 + shoulder + 4, 148],
            [152, 140],
            [168, 140],
            [150, 140 + 0.5 * leg],
            [170, 140 + 0.5 * leg],
            [148 + swing, 140 + leg],
            [172 - swing, 140 + leg],
        ]
        seq[t] += rng.normal(0, 0.35, seq[t].shape).astype(np.float32)
    with path.open("wb") as f:
        pickle.dump({"joint_2d": seq}, f)


def test_unlike_walkers_are_not_forced_to_match(tmp_path):
    a = tmp_path / "a.pkl"
    b = tmp_path / "b.pkl"
    _write_walker(a, 22, 90, 1.05, 1)
    _write_walker(b, 34, 58, 0.62, 11)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "ml.inference",
            "--skeleton-a",
            str(a),
            "--skeleton-b",
            str(b),
            "--checkpoint",
            str(SERVER / "ml" / "weights" / "best_gait_verifier.pth"),
        ],
        cwd=str(ROOT),
        env={**dict(**{k: v for k, v in __import__("os").environ.items()}), "PYTHONPATH": str(SERVER)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["result"]["verdict"] in ("LIKELY_DIFFERENT", "STRONG_DIFFERENT")
    assert payload["result"]["samePersonProbability"] < 0.4


def test_like_walkers_still_match(tmp_path):
    a = tmp_path / "a.pkl"
    b = tmp_path / "b.pkl"
    _write_walker(a, 22, 90, 1.05, 1)
    _write_walker(b, 22, 90, 1.05, 2)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "ml.inference",
            "--skeleton-a",
            str(a),
            "--skeleton-b",
            str(b),
            "--checkpoint",
            str(SERVER / "ml" / "weights" / "best_gait_verifier.pth"),
        ],
        cwd=str(ROOT),
        env={**dict(**{k: v for k, v in __import__("os").environ.items()}), "PYTHONPATH": str(SERVER)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["result"]["verdict"] in ("LIKELY_MATCH", "STRONG_MATCH", "UNCERTAIN")
    assert payload["result"]["verdict"] not in ("LIKELY_DIFFERENT", "STRONG_DIFFERENT")
