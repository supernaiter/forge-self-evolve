"""bench_capset: cap set構成ヒューリスティック（FunSearch/LLM4AD準拠の確立ベンチマーク）。

forge本体の性能・頑健さを、自前問題ではなく公開された基準値と同じ土俵で測るための物差し。
問題設定・評価手順はFunSearch論文が扱ったcap set構成問題と同一の数学的定義から自前実装した
（コードはFunSearch/LLM4ADのいずれからも移植していない。仕様のみに基づく独立実装）。

空間は Z_3^n（各座標が0,1,2を取る長さnのタプル）。cap setとは、相異なる3点 x, y, z の組で
(x+y+z) mod 3 が全成分ゼロになる組（コンビナトリアル直線）を1つも含まない部分集合のこと。
目的はcap setのサイズ最大化。既存2パック(bench_obp/bench_tsp)と異なり、こちらはコストの
負値化をしない「大きいほど良い」正の指標をそのままスコアにする。

出典・ライセンス:
  Romera-Paredes et al., "Mathematical discoveries from program search with large language
  models", Nature 625 (2024)（FunSearch）。cap set構成問題はこの論文が扱った代表例。
  Fei Liu, Rui Zhang, Zhuoliang Xie, Rui Sun, Kai Li, Xi Lin, Zhenkun Wang,
  Zhichao Lu, and Qingfu Zhang, "LLM4AD: A Platform for Algorithm Design with
  Large Language Model," arXiv preprint arXiv:2412.17287 (2024).
  https://github.com/Optima-CityU/llm4ad （研究目的での利用が許諾されている。要citation）

基準値は BASELINES.md / baselines.json を参照。tests/test_bench_packs.py が再計算して照合する。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from forge.codecheck import CodeRejected, check_candidate
from forge.sandbox import SandboxError, run_python_candidate

_PACK_DIR = Path(__file__).resolve().parent

# mock走行はハーネスの配管確認が目的なので縮小サイズで回す。実走行は次元8で行う。
# n=6は既知の厳密最大値(112)が判っているスケールで、n=8は既知の記録がある未解決スケール。
FULL_SCALE = {"n": 8}
MOCK_SCALE = {"n": 6}


def active_scale() -> dict[str, int]:
    return dict(MOCK_SCALE if os.environ.get("FORGE_MOCK") == "1" else FULL_SCALE)


# 候補コードの後ろに連結して子プロセスで実行する評価ハーネス（信頼済み・こちらが書いたコード）。
# priorityは状態非依存なので全点のスコアを最初に一度だけ計算し、以降は貪欲構築の中で
# 採用/ブロックに応じてスコアを-infへ潰していくだけにする(再計算しない)。
# 名前は全て _forge_ 前置きにして候補側の識別子と衝突しないようにする。
_HARNESS = '''

import itertools as _forge_itertools


def _forge_evaluate():
    _forge_n = {n}
    _forge_vectors = list(_forge_itertools.product(range(3), repeat=_forge_n))
    _forge_priorities = []
    for _forge_v in _forge_vectors:
        _forge_p = priority(_forge_v, _forge_n)
        if isinstance(_forge_p, bool) or not isinstance(_forge_p, (int, float)):
            raise ValueError("priority must return a float")
        _forge_p = float(_forge_p)
        if _forge_p != _forge_p:
            _forge_p = float("-inf")
        _forge_priorities.append(_forge_p)

    _forge_index_of = {{v: i for i, v in enumerate(_forge_vectors)}}
    _forge_capset = []
    while True:
        _forge_best_i = -1
        _forge_best_p = float("-inf")
        for _forge_i, _forge_pv in enumerate(_forge_priorities):
            if _forge_pv > _forge_best_p:
                _forge_best_p = _forge_pv
                _forge_best_i = _forge_i
        if _forge_best_i == -1 or _forge_best_p == float("-inf"):
            break
        _forge_v = _forge_vectors[_forge_best_i]
        for _forge_c in _forge_capset:
            _forge_b = tuple(
                (-_forge_c[_forge_k] - _forge_v[_forge_k]) % 3
                for _forge_k in range(_forge_n)
            )
            _forge_priorities[_forge_index_of[_forge_b]] = float("-inf")
        _forge_priorities[_forge_best_i] = float("-inf")
        _forge_capset.append(_forge_v)
    return float(len(_forge_capset))
'''


SEED_TRIVIAL = '''import numpy as np


def priority(el, n):
    """Constant priority: the greedy builder just walks vectors in lexicographic order."""
    return 0.0
'''

SEED_QUADRATIC = '''import numpy as np


def priority(el, n):
    """Score a point by the sum of squares of its coordinates, mod 3."""
    return float(sum(x * x for x in el) % 3)
'''

# baselines.json の検証用。BASELINE_PROGRAMS[key] を score() に通すと
# baselines.json の対応する値が再現する（tests/test_bench_packs.py が照合する）。
# 注意: FunSearchが発見したn=8の記録関数(512)は意図的にここへ入れない。
# BASELINES.mdに参照値として記載するのみ。
BASELINE_PROGRAMS = {
    "trivial": SEED_TRIVIAL,
    "quadratic": SEED_QUADRATIC,
}


class Problem:
    DESCRIPTION = (
        "Invent a priority heuristic for constructing large cap sets over Z_3^n.\n"
        "A cap set is a subset of {0,1,2}^n containing no three distinct points x, y, z "
        "such that (x + y + z) mod 3 is the all-zero vector (a combinatorial line). The "
        "goal is to build as large a cap set as possible for a fixed dimension n.\n\n"
        "Write a single function:\n"
        "    def priority(el: tuple[int, ...], n: int) -> float:\n"
        "`el` is one point of {0,1,2}^n and `n` is the dimension. Your function must not "
        "depend on any external or mutable state — it scores each point independently. "
        "Given these scores, a greedy builder repeatedly takes the remaining point with "
        "the highest score (ties broken by the lexicographically smallest point), adds it "
        "to the set, and then removes every point that would complete a line together "
        "with the points already chosen. It stops when nothing is left to add. The final "
        "set size is the score (higher is better).\n\n"
        "Rules: only `import numpy as np` and `import math` are allowed. The function is "
        "called once per point of {0,1,2}^n, so keep it cheap. Every returned value must "
        "be numeric; NaN is treated as the worst possible score, and any non-numeric "
        "return value kills the candidate."
    )

    def __init__(self):
        cfg_path = _PACK_DIR / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
        self.eval_timeout = float(cfg.get("eval_timeout", 30))
        self.scale = active_scale()
        self.harness = _HARNESS.format(**self.scale)

    def seed(self):
        return [SEED_TRIVIAL, SEED_QUADRATIC]

    def score(self, cand: str):
        try:
            check_candidate(cand, required_defs=("priority",))
        except CodeRejected:
            return float("-inf"), False
        try:
            value = run_python_candidate(
                cand + self.harness, "_forge_evaluate", timeout=self.eval_timeout
            )
        except SandboxError:
            return float("-inf"), False
        if not isinstance(value, float) or value != value:
            return float("-inf"), False
        return value, True
