#!/usr/bin/env python3
"""forge_meta_prompt較正スクリプト。

seed摂動(forge.operators.PERTURBATIONS、現行本体既定値)でTRAIN_PACKS
(bench_obp/bench_tsp/bench_jssp)×seed 0..4をplayground上で走らせ、各問題の
auc_by_candidateの平均mu・標本標準偏差sigma(ddof=1)をprojects/forge_meta_prompt/
calibration.jsonへ書く。ここで書いた値がforge_meta_prompt.problem.score()の
z化(mean((auc-mu)/sigma))の分母分子になる。

内側config組み立て(_build_inner_config)・1走行実行(run_inner_once)・env柵
(_build_inner_env)・rmtreeのロジックはprojects/forge_meta_prompt/problem.pyの
ものをそのままimportして使う(二重実装を避ける)。
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import statistics
import sys
from pathlib import Path

_FORGE_ROOT = Path(__file__).resolve().parents[1]
if str(_FORGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_FORGE_ROOT))

_PACK_DIR = _FORGE_ROOT / "projects" / "forge_meta_prompt"


def _load_problem_module():
    """projects/forge_meta_prompt/problem.py を`problem`名でimportする(cli.pyと同じ経路)。
    他パックのproblem.pyがすでに`problem`名でsys.modulesに載っている場合に備えて
    退避・復元する(tests/test_bench_packs.pyのload_pack()と同じ手当て)。"""
    saved_path = list(sys.path)
    saved_mod = sys.modules.pop("problem", None)
    try:
        sys.path.insert(0, str(_PACK_DIR))
        return importlib.import_module("problem")
    finally:
        sys.path[:] = saved_path
        # 較正スクリプトは単発実行前提なので、ここでは`problem`を差し戻さずそのまま
        # importしたforge_meta_prompt版を使い続ける(このプロセス内で他パックは読まない)。
        del saved_mod


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--playground", default="/tmp/forge_playground",
                         help="forge本体のローカルclone(壊してよい隔離環境)")
    parser.add_argument("--seeds", default="0,1,2,3,4",
                         help="カンマ区切りの内側seed一覧(既定0..4の5シード)")
    parser.add_argument("--out", default=str(_PACK_DIR / "calibration.json"))
    args = parser.parse_args()

    playground_real = os.path.realpath(args.playground)
    if not os.path.isdir(playground_real):
        print(f"calibrate_forge_meta_prompt: playground not found: {playground_real}",
              file=sys.stderr)
        return 2

    seeds = [int(s) for s in args.seeds.split(",") if s.strip() != ""]

    problem = _load_problem_module()
    from forge.operators import PERTURBATIONS  # noqa: E402 (sys.path調整後にimport)

    inner_cfg = problem._build_inner_config(PERTURBATIONS)

    raw: dict[str, list[float]] = {pack: [] for pack in problem.TRAIN_PACKS}
    for pack in problem.TRAIN_PACKS:
        for s in seeds:
            auc = problem.run_inner_once(pack, playground_real, s, inner_cfg)
            print(f"[calibrate] pack={pack} seed={s} auc={auc}", file=sys.stderr)
            if auc is None:
                print(f"calibrate_forge_meta_prompt: run failed pack={pack} seed={s} "
                      "(rc!=0/timeout/archive無し/auc None)。出力ファイルは書かない。",
                      file=sys.stderr)
                return 3
            raw[pack].append(auc)

    result: dict[str, object] = {}
    for pack in problem.TRAIN_PACKS:
        values = raw[pack]
        result[pack] = {
            "mu": statistics.mean(values),
            "sigma": statistics.stdev(values),  # 標本標準偏差(ddof=1)。n=1だとZeroDivision。
            "n": len(values),
        }
    result["raw"] = raw  # 監査用の生値。problem.py側の_load_calibration()はこのキーを見ない。

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"[calibrate] wrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
