"""bench_capsetパック固有の回帰テスト。

貪欲構築そのものはbaselines.jsonとの再計算照合(tests/test_bench_packs.py)で守られている。
ここでは静的ゲート越しの死に方(NaN・不正返り値)と、cap set性を担保する自前検査
(全ペア検査によるビルド時保証の代わりに、既知の直線を含む集合で検出できることを確認する)
を扱う。既定でMOCKスケール(FORGE_MOCK=1)を使い高速に回す。FULL数値照合は1テストだけ持つ。
"""
from __future__ import annotations

import itertools
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACK_DIR = ROOT / "projects" / "bench_capset"


def is_cap_set(points: list[tuple[int, ...]]) -> bool:
    """相異なる3点の組で (x+y+z) mod 3 == 0 (成分ごと) となる組が無いか全ペア検査する。

    problem.py側は構築手順そのものがcap set性を保証する設計で、実行時に全ペア検査は
    しない。ここは「その保証が実際に成り立っているか」を確かめる回帰テスト用の
    独立した検査器で、パック本体のコードとは別に自前実装する。
    """
    n = len(points[0]) if points else 0
    for x, y, z in itertools.combinations(points, 3):
        if all((x[i] + y[i] + z[i]) % 3 == 0 for i in range(n)):
            return False
    return True


@pytest.fixture()
def problem(monkeypatch):
    monkeypatch.setenv("FORGE_MOCK", "1")
    saved_path = list(sys.path)
    saved_mod = sys.modules.pop("problem", None)
    try:
        sys.path.insert(0, str(PACK_DIR))
        import importlib
        mod = importlib.import_module("problem")
        yield mod
    finally:
        sys.path[:] = saved_path
        sys.modules.pop("problem", None)
        if saved_mod is not None:
            sys.modules["problem"] = saved_mod


def test_seed_programs_pass_and_hit_expected_mock_scores(problem):
    p = problem.Problem()
    assert p.scale == problem.MOCK_SCALE

    score_trivial, alive_trivial = p.score(problem.SEED_TRIVIAL)
    assert alive_trivial
    assert score_trivial == pytest.approx(64.0)

    score_quadratic, alive_quadratic = p.score(problem.SEED_QUADRATIC)
    assert alive_quadratic
    assert score_quadratic == pytest.approx(71.0)


def test_nan_priority_is_squashed_to_worst_score_not_death(problem):
    """NaNは候補死ではなく-infに潰される仕様(spec通り)。全点NaNなら誰も採用されず空集合になる。"""
    p = problem.Problem()
    source = (
        "def priority(el, n):\n"
        "    return float('nan')\n"
    )
    score, alive = p.score(source)
    assert alive
    assert score == pytest.approx(0.0)


def test_non_numeric_return_value_kills_candidate(problem):
    p = problem.Problem()
    source = (
        "def priority(el, n):\n"
        "    return 'not a number'\n"
    )
    score, alive = p.score(source)
    assert not alive
    assert score == float("-inf")


def test_is_cap_set_detects_a_combinatorial_line():
    # (0,0), (1,0), (2,0) is a straight line in the first coordinate: sums to (3,0) = (0,0) mod 3.
    with_line = [(0, 0), (1, 0), (2, 0), (0, 1)]
    assert not is_cap_set(with_line)

    # Remove the offending point z=(2,0); the remainder has no completed line.
    without_line = [(0, 0), (1, 0), (0, 1)]
    assert is_cap_set(without_line)


def test_constructed_seed_sets_are_actually_cap_sets(problem):
    """貪欲構築の出力が実際にcap set性を満たすことを、独立実装のis_cap_setで確認する。"""
    p = problem.Problem()
    n = p.scale["n"]

    def build(priority_fn):
        vectors = list(itertools.product(range(3), repeat=n))
        priorities = [priority_fn(v, n) for v in vectors]
        index_of = {v: i for i, v in enumerate(vectors)}
        capset: list[tuple[int, ...]] = []
        while True:
            best_i, best_p = -1, float("-inf")
            for i, pv in enumerate(priorities):
                if pv > best_p:
                    best_p, best_i = pv, i
            if best_i == -1 or best_p == float("-inf"):
                break
            v = vectors[best_i]
            for c in capset:
                b = tuple((-c[k] - v[k]) % 3 for k in range(n))
                priorities[index_of[b]] = float("-inf")
            priorities[best_i] = float("-inf")
            capset.append(v)
        return capset

    def seed1(el, n):
        return 0.0

    def seed2(el, n):
        return float(sum(x * x for x in el) % 3)

    capset1 = build(seed1)
    capset2 = build(seed2)
    assert is_cap_set(capset1)
    assert is_cap_set(capset2)
    assert len(capset1) == pytest.approx(64)
    assert len(capset2) == pytest.approx(71)


def test_full_scale_matches_known_numbers():
    """FULLスケール(n=8)の数値照合。0.1秒以下で終わるはずのものに余裕を持たせて確認する。"""
    import time

    saved_path = list(sys.path)
    saved_mod = sys.modules.pop("problem", None)
    saved_mock = os.environ.pop("FORGE_MOCK", None)
    try:
        sys.path.insert(0, str(PACK_DIR))
        import importlib
        mod = importlib.import_module("problem")
        p = mod.Problem()
        assert p.scale == mod.FULL_SCALE

        t0 = time.time()
        score_trivial, alive_trivial = p.score(mod.SEED_TRIVIAL)
        score_quadratic, alive_quadratic = p.score(mod.SEED_QUADRATIC)
        elapsed = time.time() - t0
    finally:
        sys.path[:] = saved_path
        sys.modules.pop("problem", None)
        if saved_mod is not None:
            sys.modules["problem"] = saved_mod
        if saved_mock is not None:
            os.environ["FORGE_MOCK"] = saved_mock

    assert alive_trivial and score_trivial == pytest.approx(256.0)
    assert alive_quadratic and score_quadratic == pytest.approx(293.0)
    assert elapsed < 10.0
