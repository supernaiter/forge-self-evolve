"""bench_jsspパック固有の回帰テスト。

再現性そのものはbaselines.jsonとの再計算照合(tests/test_bench_packs.py)で守られている。
ここでは静的ゲート越しの死に方(None返却・feasibleに無いタプル返却)と、
MOCKスケールでの決定論性を扱う。既定でMOCKスケール(FORGE_MOCK=1)で高速に回す。
FULL数値照合は1テストだけ持つ。
"""
from __future__ import annotations

import importlib
import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACK_DIR = ROOT / "projects" / "bench_jssp"


@pytest.fixture()
def problem(monkeypatch):
    monkeypatch.setenv("FORGE_MOCK", "1")
    saved_path = list(sys.path)
    saved_mod = sys.modules.pop("problem", None)
    try:
        sys.path.insert(0, str(PACK_DIR))
        mod = importlib.import_module("problem")
        yield mod
    finally:
        sys.path[:] = saved_path
        sys.modules.pop("problem", None)
        if saved_mod is not None:
            sys.modules["problem"] = saved_mod


def test_spt_seed_passes_and_is_deterministic_at_mock_scale(problem):
    p = problem.Problem()
    assert p.scale == problem.MOCK_SCALE

    first_score, first_alive = p.score(problem.SEED_SPT)
    second_score, second_alive = p.score(problem.SEED_SPT)

    assert first_alive and second_alive
    assert first_score == second_score
    assert first_score == pytest.approx(-1081.125)


def test_none_return_kills_candidate(problem):
    p = problem.Problem()
    source = (
        "def determine_next_operation(current_status, feasible_operations):\n"
        "    return None\n"
    )
    score, alive = p.score(source)
    assert not alive
    assert score == float("-inf")


def test_infeasible_tuple_kills_candidate(problem):
    p = problem.Problem()
    source = (
        "def determine_next_operation(current_status, feasible_operations):\n"
        "    return (-1, -1, -1)\n"
    )
    score, alive = p.score(source)
    assert not alive
    assert score == float("-inf")


def test_full_scale_matches_known_spt_score():
    """FULLスケール(16x50x10, seed 2024)でのSPTスコア照合。1秒以下で終わるはず。"""
    saved_path = list(sys.path)
    saved_mod = sys.modules.pop("problem", None)
    saved_mock = os.environ.pop("FORGE_MOCK", None)
    try:
        sys.path.insert(0, str(PACK_DIR))
        mod = importlib.import_module("problem")
        p = mod.Problem()
        assert p.scale == mod.FULL_SCALE

        t0 = time.time()
        score, alive = p.score(mod.SEED_SPT)
        elapsed = time.time() - t0
    finally:
        sys.path[:] = saved_path
        sys.modules.pop("problem", None)
        if saved_mod is not None:
            sys.modules["problem"] = saved_mod
        if saved_mock is not None:
            os.environ["FORGE_MOCK"] = saved_mock

    assert alive
    assert score == pytest.approx(-5872.6875, abs=0.01)
    assert elapsed < 10.0
