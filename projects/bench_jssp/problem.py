"""bench_jssp: LLM4AD jssp_construct と同一手続きのディスパッチ問題（確立ベンチマーク）。

forge本体の性能・頑健さを、自前問題ではなく公開された基準値と同じ土俵で測るための物差し。
評価手順はLLM4ADの`jssp_construct`タスクと同一の数学的手続きから自前実装した（コードは
LLM4ADから移植していない。仕様のみに基づく独立実装）。

重要な注意: この手続きには**ジョブ内の工程順序制約が無い**。全ジョブが全機械への操作を
1つずつ持ち、どの操作も他の操作より先に選べる（機械/ジョブの空き時刻だけが制約）。
これは古典的なジョブショップスケジューリング問題(JSSP)ではない。Taillard等の標準JSSP
ベンチマーク値とは比較できない。

出典・ライセンス:
  Fei Liu, Rui Zhang, Zhuoliang Xie, Rui Sun, Kai Li, Xi Lin, Zhenkun Wang,
  Zhichao Lu, and Qingfu Zhang, "LLM4AD: A Platform for Algorithm Design with
  Large Language Model," arXiv preprint arXiv:2412.17287 (2024).
  https://github.com/Optima-CityU/llm4ad （研究目的での利用が許諾されている。要citation）
  問題設定の系譜はFunSearch(Nature 625, 2024)が示したプログラム探索によるヒューリスティック
  発見の枠組みに連なる。

基準値は BASELINES.md / baselines.json を参照。tests/test_bench_packs.py が再計算して照合する。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from forge.codecheck import CodeRejected, check_candidate
from forge.sandbox import SandboxError, run_python_candidate

_PACK_DIR = Path(__file__).resolve().parent

DATA_SEED = 2024

# mock走行はハーネスの配管確認が目的なので縮小サイズで回す。実走行はLLM4ADと同一サイズ。
# n_instanceはmockでも16のまま(平均を取る本数を減らさない設計)。n_jobs/n_machinesだけを縮める。
FULL_SCALE = {"n_instance": 16, "n_jobs": 50, "n_machines": 10}
MOCK_SCALE = {"n_instance": 16, "n_jobs": 10, "n_machines": 5}


def active_scale() -> dict[str, int]:
    return dict(MOCK_SCALE if os.environ.get("FORGE_MOCK") == "1" else FULL_SCALE)


# 候補コードの後ろに連結して子プロセスで実行する評価ハーネス（信頼済み・こちらが書いたコード）。
# インスタンスはnp.random.seed(2024)を最初に一度だけ設定し、以後はグローバル状態を
# 連続して消費しながらn_instance個ぶん順に生成する（生成順が結果に効くので変えない）。
# 名前は全て _forge_ 前置きにして候補側の識別子と衝突しないようにする。
_HARNESS = '''

import numpy as _forge_np


def _forge_evaluate():
    _forge_np.random.seed({data_seed})
    _forge_n_jobs = {n_jobs}
    _forge_n_machines = {n_machines}
    _forge_makespans = []
    for _forge_inst in range({n_instance}):
        _forge_pt = _forge_np.random.randint(10, 100, size=(_forge_n_jobs, _forge_n_machines))
        _forge_ops = []
        for _forge_j in range(_forge_n_jobs):
            for _forge_m in range(_forge_n_machines):
                _forge_ops.append((_forge_j, _forge_m, int(_forge_pt[_forge_j][_forge_m])))

        _forge_machine_status = [0] * _forge_n_machines
        _forge_job_status = [0] * _forge_n_jobs

        while _forge_ops:
            _forge_feasible = [
                _forge_op for _forge_op in _forge_ops
                if _forge_job_status[_forge_op[0]] <= _forge_machine_status[_forge_op[1]]
            ]
            if not _forge_feasible:
                _forge_choice = _forge_ops[0]
            else:
                _forge_status = {{
                    "machine_status": list(_forge_machine_status),
                    "job_status": list(_forge_job_status),
                }}
                _forge_choice = determine_next_operation(_forge_status, list(_forge_feasible))
                if not (isinstance(_forge_choice, tuple) and _forge_choice in _forge_feasible):
                    raise ValueError(
                        "determine_next_operation must return one of feasible_operations"
                    )
            _forge_j, _forge_m, _forge_p = _forge_choice
            _forge_start = max(_forge_job_status[_forge_j], _forge_machine_status[_forge_m])
            _forge_end = _forge_start + _forge_p
            _forge_job_status[_forge_j] = _forge_end
            _forge_machine_status[_forge_m] = _forge_end
            _forge_ops.remove(_forge_choice)

        _forge_makespans.append(max(_forge_job_status))
    return -float(sum(_forge_makespans) / len(_forge_makespans))
'''


SEED_SPT = '''import numpy as np


def determine_next_operation(current_status, feasible_operations):
    """Shortest processing time: pick the feasible operation with the smallest duration."""
    return min(feasible_operations, key=lambda op: op[2])
'''

# baselines.json の検証用。BASELINE_PROGRAMS[key] を score() に通すと
# baselines.json の対応する値が再現する（tests/test_bench_packs.py が照合する）。
# ECT(最早完了時刻)はseedに入れない。BASELINES.mdに参照値としてのみ記載する。
BASELINE_PROGRAMS = {
    "spt": SEED_SPT,
}


class Problem:
    DESCRIPTION = (
        "Invent a dispatching rule for the scheduling procedure used by LLM4AD's "
        "jssp_construct task. NOTE: this procedure has no per-job operation ordering "
        "constraint — every job has exactly one operation on every machine and any of "
        "them may run first. It is NOT the classical job-shop scheduling problem, and "
        "its makespans are not comparable to Taillard-style JSSP benchmark values.\n\n"
        "Each instance has n_jobs jobs and n_machines machines. At every step, the set of "
        "operations whose job and machine are both currently free is the feasible set. If "
        "it is empty, the first remaining operation (in job-major, machine-minor order) "
        "runs automatically. Otherwise you choose which feasible operation runs next.\n\n"
        "Write a single function:\n"
        "    def determine_next_operation(current_status: dict, feasible_operations: "
        "list) -> tuple:\n"
        "`current_status` is {\"machine_status\": [...], \"job_status\": [...]}, the time "
        "each machine/job becomes free next. `feasible_operations` is a list of "
        "(job_id, machine_id, processing_time) tuples. Return exactly one of those "
        "tuples.\n\n"
        "After your choice runs from max(job free time, machine free time) for its "
        "processing time, both the job and the machine become free at the end. The goal "
        "is to minimise the makespan (finish time of the last operation), averaged over "
        "all instances.\n\n"
        "Rules: only `import numpy as np` and `import math` are allowed. Returning "
        "anything other than one of `feasible_operations` kills the candidate."
    )

    def __init__(self):
        cfg_path = _PACK_DIR / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
        self.eval_timeout = float(cfg.get("eval_timeout", 120))
        self.scale = active_scale()
        self.harness = _HARNESS.format(data_seed=DATA_SEED, **self.scale)

    def seed(self):
        return [SEED_SPT]

    def score(self, cand: str):
        try:
            check_candidate(cand, required_defs=("determine_next_operation",))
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
