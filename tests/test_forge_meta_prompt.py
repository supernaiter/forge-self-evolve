"""forge_meta_prompt(projects/forge_meta_prompt)のユニットテスト。

playground不要(Mac CI前提)。V0検証の網羅、計測器故障(calibration.json不在・
playground不在)がfatal属性付き例外になること、env柵、seed()と本体PERTURBATIONSの
一致、内側config組み立て関数の出力を確認する。実際のplayground走行は行わない。
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACK_DIR = ROOT / "projects" / "forge_meta_prompt"
CALIBRATION_PATH = PACK_DIR / "calibration.json"


def load_pack():
    """forge_meta_prompt/problem.pyを`problem`名でフレッシュにimportする
    (tests/test_bench_packs.pyのload_pack()と同じ手当て。他パックのproblem.pyが
    sys.modulesに残っていても壊さず、モジュール内キャッシュ(_calibration_cache等)
    も呼び出しごとにリセットされる)。"""
    saved_path = list(sys.path)
    saved_mod = sys.modules.pop("problem", None)
    try:
        sys.path.insert(0, str(PACK_DIR))
        return importlib.import_module("problem")
    finally:
        sys.path[:] = saved_path
        sys.modules.pop("problem", None)
        if saved_mod is not None:
            sys.modules["problem"] = saved_mod


# ---- V0検証 ----

def test_seed_candidate_passes_v0():
    mod = load_pack()
    cand = mod.Problem().seed()[0]
    assert mod._validate(cand) is not None


def test_v0_rejects_broken_json():
    mod = load_pack()
    assert mod._validate("{not json") is None


def test_v0_rejects_extra_key():
    mod = load_pack()
    cand = json.dumps({
        "perturbations": ["valid element one", "valid element two", "valid element three"],
        "extra": 1,
    })
    assert mod._validate(cand) is None


def test_v0_rejects_missing_key():
    mod = load_pack()
    cand = json.dumps({"other": ["valid element one", "valid element two", "valid element three"]})
    assert mod._validate(cand) is None


def test_v0_rejects_too_few_elements():
    mod = load_pack()
    cand = json.dumps({"perturbations": ["valid element one", "valid element two"]})  # 2本
    assert mod._validate(cand) is None


def test_v0_rejects_too_many_elements():
    mod = load_pack()
    cand = json.dumps({"perturbations": [f"unique element number {i}" for i in range(9)]})  # 9本
    assert mod._validate(cand) is None


def test_v0_rejects_element_too_short():
    mod = load_pack()
    short = "a" * 9  # 9文字(下限10未満)
    cand = json.dumps({
        "perturbations": [short, "valid element two", "valid element three"],
    })
    assert mod._validate(cand) is None


def test_v0_rejects_element_too_long():
    long_text = "x" * 201  # 201文字(上限200超)
    mod = load_pack()
    cand = json.dumps({
        "perturbations": [long_text, "valid element two", "valid element three"],
    })
    assert mod._validate(cand) is None


def test_v0_rejects_non_ascii():
    mod = load_pack()
    cand = json.dumps(
        {"perturbations": ["日本語混じりのテキストです12345",
                            "valid element two", "valid element three"]},
        ensure_ascii=False,
    )
    assert mod._validate(cand) is None


def test_v0_rejects_duplicate_elements():
    mod = load_pack()
    cand = json.dumps({
        "perturbations": ["same text element here", "same text element here",
                           "valid element three"],
    })
    assert mod._validate(cand) is None


def test_score_v0_failure_returns_neg_inf_without_touching_playground(monkeypatch):
    # V0不合格はplayground/calibration.jsonに一切触れずに(-inf, False)を返す。
    monkeypatch.delenv("FORGE_META_PLAYGROUND", raising=False)
    mod = load_pack()
    score, alive = mod.Problem().score("{not json")
    assert score == float("-inf")
    assert alive is False


# ---- 計測器故障(fatal) ----

@pytest.fixture()
def calibration_sandbox():
    """実パスの calibration.json を退避してテスト後に復元する。racing側では較正済みの
    実ファイルが存在するため、不在をassertしたり実ファイルを偽物で上書き・削除したり
    してはならない(較正結果の破壊 = 計測器の破壊)。"""
    backup = CALIBRATION_PATH.with_suffix(".json.test_backup")
    had_real = CALIBRATION_PATH.is_file()
    if had_real:
        CALIBRATION_PATH.rename(backup)
    try:
        yield
    finally:
        CALIBRATION_PATH.unlink(missing_ok=True)
        if had_real:
            backup.rename(CALIBRATION_PATH)


def test_calibration_missing_is_fatal(monkeypatch, tmp_path, calibration_sandbox):
    monkeypatch.setenv("FORGE_META_PLAYGROUND", str(tmp_path))  # playgroundは実在させる
    mod = load_pack()
    cand = mod.Problem().seed()[0]
    with pytest.raises(RuntimeError) as exc_info:
        mod.Problem().score(cand)
    assert getattr(exc_info.value, "fatal", False) is True


def _write_fake_calibration() -> None:
    fake = {
        "bench_obp": {"mu": -2000.0, "sigma": 50.0, "n": 5},
        "bench_tsp": {"mu": -5000.0, "sigma": 100.0, "n": 5},
        "bench_jssp": {"mu": 10.0, "sigma": 2.0, "n": 5},
    }
    CALIBRATION_PATH.write_text(
        json.dumps(fake, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def test_playground_missing_is_fatal(monkeypatch, tmp_path, calibration_sandbox):
    # calibrationはtmpの偽物ではなく実パス(パック同梱前提のためconfigurable化されていない)
    # に一時的に置いて有効にし、playground不在だけを切り分ける。実ファイルの退避・復元は
    # calibration_sandbox fixtureが行う。
    _write_fake_calibration()
    missing = tmp_path / "does_not_exist"
    monkeypatch.setenv("FORGE_META_PLAYGROUND", str(missing))
    mod = load_pack()
    cand = mod.Problem().seed()[0]
    with pytest.raises(RuntimeError) as exc_info:
        mod.Problem().score(cand)
    assert getattr(exc_info.value, "fatal", False) is True


# ---- env柵 ----

def test_env_fence_strips_forge_cheap_smart_and_applies_override(monkeypatch):
    mod = load_pack()
    monkeypatch.setenv("FORGE_CHEAP_POOL", '[{"base_url": "http://racing:8003/v1"}]')
    monkeypatch.setenv("FORGE_CHEAP_BASE_URL", "http://racing:8003/v1")
    monkeypatch.setenv("FORGE_SMART_MODEL", "gpt-5.5")
    monkeypatch.setenv("KEEP_ME", "yes")
    monkeypatch.setenv(
        "FORGE_META_INNER_ENV_JSON",
        json.dumps({"FORGE_CHEAP_BASE_URL": "http://127.0.0.1:8021/v1"}),
    )
    env = mod._build_inner_env()
    assert "FORGE_CHEAP_POOL" not in env
    assert "FORGE_SMART_MODEL" not in env
    assert env["FORGE_CHEAP_BASE_URL"] == "http://127.0.0.1:8021/v1"
    assert env["KEEP_ME"] == "yes"
    assert env["FORGE_REAL_RUN_ALLOWED"] == "1"


# ---- seed()と本体PERTURBATIONSの一致 ----

def test_seed_matches_operators_perturbations():
    mod = load_pack()
    from forge.operators import PERTURBATIONS
    cand = mod.Problem().seed()[0]
    data = json.loads(cand)
    assert data == {"perturbations": PERTURBATIONS}


# ---- 早期打ち切りゲートと並列集計(内側走行はmonkeypatchで差し替え) ----

def _score_with_stub(monkeypatch, tmp_path, aucs: dict):
    """run_inner_onceをスタブ化してscore()を呼ぶ。呼ばれたパックを記録して返す。"""
    _write_fake_calibration()
    try:
        monkeypatch.setenv("FORGE_META_PLAYGROUND", str(tmp_path))
        mod = load_pack()
        called = []

        def stub(pack, playground_real, seed, inner_cfg):
            called.append(pack)
            return aucs[pack]

        monkeypatch.setattr(mod, "run_inner_once", stub)
        result = mod.Problem().score(mod.Problem().seed()[0])
        return result, called
    finally:
        CALIBRATION_PATH.unlink(missing_ok=True)


def test_early_kill_skips_remaining_packs(monkeypatch, tmp_path, calibration_sandbox):
    # 偽較正: obp mu=-2000 sigma=50。auc=-2200はz=-4.0 < -2.0 → 残り2問を走らせない。
    (score, alive), called = _score_with_stub(
        monkeypatch, tmp_path,
        {"bench_obp": -2200.0, "bench_tsp": -5000.0, "bench_jssp": 10.0},
    )
    assert score == float("-inf")
    assert alive is False
    assert called == ["bench_obp"]


def test_parallel_stage_aggregates_mean_z(monkeypatch, tmp_path, calibration_sandbox):
    # 偽較正(mu/sigma): obp -2000/50, tsp -5000/100, jssp 10/2。
    # auc: obp -1950(z=+1), tsp -4800(z=+2), jssp 16(z=+3) → mean z = 2.0
    (score, alive), called = _score_with_stub(
        monkeypatch, tmp_path,
        {"bench_obp": -1950.0, "bench_tsp": -4800.0, "bench_jssp": 16.0},
    )
    assert alive is True
    assert abs(score - 2.0) < 1e-9
    assert sorted(called) == ["bench_jssp", "bench_obp", "bench_tsp"]


def test_flat_run_is_not_early_killed(monkeypatch, tmp_path, calibration_sandbox):
    # フラット走行相当(z≈-1)はゲートを通過して3問とも走る(較正実測: フラットはz≈-1.06)。
    (score, alive), called = _score_with_stub(
        monkeypatch, tmp_path,
        {"bench_obp": -2050.0, "bench_tsp": -5000.0, "bench_jssp": 10.0},  # z: -1, 0, 0
    )
    assert alive is True
    assert len(called) == 3


# ---- 内側config組み立て ----

def test_build_inner_config_contains_perturbations_and_fixed_keys():
    mod = load_pack()
    custom = ["one custom perturbation text", "another one here for testing", "third one too"]
    cfg = mod._build_inner_config(custom)
    assert cfg["perturbations"] == custom
    for key in (
        "generations", "max_cheap_calls", "max_smart_calls", "reflect_every",
        "archive_capacity", "ssot", "workers", "cheap_workers", "eval_timeout",
        "batch_size", "parents", "temperature", "dedup_hamming",
    ):
        assert key in cfg
