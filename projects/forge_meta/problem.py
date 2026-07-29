"""forge_meta: forge自身を進化対象にするメタ問題パック。

forgeの探索設定(config.json)を候補として進化させる。候補は「bench_obp用config.jsonの
JSONテキスト」そのもの。スコアは、その設定でplayground(<gpu-host>:/path/to/forge_playground、
forge本体のローカルclone。壊してよい隔離環境)上でbench_obpを短縮スケールで1回走らせ、
出てきたarchive.jsonlから forge.metrics.run_metrics の auc_by_candidate を読む。

param_mode(param_space+render両方定義)なので外側の変異はLLMを呼ばない数値ジッタのみ
(forge/loop.py: param_mode = hasattr(problem, "param_space") and hasattr(problem, "render"))。
内側のbench_obp走行だけが実LLM(cheap層、the GPU host's local cheap-layer endpoint (127.0.0.1:8021 in this example))を使う。

score()はサブプロセスで内側のforge (cli.py) を1回丸ごと起動する。1呼び出しが
数十秒〜1分オーダーで、8021のスロットとplayground内config.jsonを内側走行が共有するため、
score()全体をロックで直列化する(2つ目の効果として、cheap_workersを食い合う競合も消える)。
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import uuid
from pathlib import Path

DESCRIPTION = (
    "forgeの探索設定(bench_obp用config.jsonのJSONテキスト)を進化させるメタ問題。"
    "候補は下記の可変4キーを持つJSON設定で、固定キーと合わせて内側のbench_obpパックへ書き込む。"
    "playground上でその設定のまま内側forgeを1回走らせ(短縮スケール: generations=10, "
    "max_cheap_calls=100)、得られたarchive.jsonlのbest-so-far曲線のAUC(forge.metrics."
    "run_metricsのauc_by_candidate)を採点とする。"
)

_DEFAULT_PLAYGROUND = "/tmp/forge_playground"

# 固定部: 短縮ベンチ走行の骨格。可変部(batch_size/parents/temperature/dedup_hamming)だけを
# 進化対象にする。max_smart_calls/reflect_everyは0固定(内側もLLM審査層を使わない=cheap層のみ)。
_FIXED_INNER_CONFIG = {
    "generations": 10,
    "max_cheap_calls": 100,
    "max_smart_calls": 0,
    "reflect_every": 0,
    "archive_capacity": 40,
    "ssot": True,
    "workers": 8,
    "cheap_workers": 4,
    "eval_timeout": 120,
}

_SCORE_LOCK = threading.Lock()


class Problem:
    DESCRIPTION = DESCRIPTION

    def param_space(self) -> dict[str, tuple[float, float]]:
        return {
            "batch_size": (4, 16),
            "parents": (2, 6),
            "temperature": (0.4, 1.2),
            "dedup_hamming": (0, 8),
        }

    def seed_params(self) -> list[dict]:
        # 現行forgeの既定値(README.md記載の既定 batch_size=8/parents=3/temperature=0.8、
        # dedup_hamming既定=3(forge/dedup.py DedupIndex既定))。
        return [{"batch_size": 8, "parents": 3, "temperature": 0.8, "dedup_hamming": 3}]

    def render(self, params: dict) -> str:
        cfg = dict(_FIXED_INNER_CONFIG)
        cfg["batch_size"] = int(round(params["batch_size"]))
        cfg["parents"] = int(round(params["parents"]))
        cfg["dedup_hamming"] = int(round(params["dedup_hamming"]))
        cfg["temperature"] = round(float(params["temperature"]), 2)
        return json.dumps(cfg, ensure_ascii=False, sort_keys=True)

    def seed(self) -> list[str]:
        return [self.render(self.seed_params()[0])]

    def score(self, cand: str):
        # score()はThreadPoolExecutorから並列で呼ばれ得るが、内側走行がplayground内の
        # config.jsonと8021のスロットを共有するため全体を直列化する(外側はparam_modeで
        # LLM呼び出しゼロなのでV0直列化のコストは無視できる)。
        with _SCORE_LOCK:
            return self._score_locked(cand)

    def _score_locked(self, cand: str):
        try:
            cfg = json.loads(cand)
        except (json.JSONDecodeError, TypeError, ValueError):
            return float("-inf"), False
        if not isinstance(cfg, dict) or _out_of_range(cfg):
            return float("-inf"), False

        playground = os.environ.get("FORGE_META_PLAYGROUND", _DEFAULT_PLAYGROUND)
        playground_real = os.path.realpath(playground)
        if not os.path.isdir(playground_real):
            # 計測器そのものの故障(playgroundが無い) — 候補の生死ではなく走行を止める。
            err = RuntimeError(f"forge_meta: playground not found: {playground_real}")
            err.fatal = True
            raise err

        inner_cfg_path = os.path.realpath(
            os.path.join(playground_real, "projects", "bench_obp", "config.json")
        )
        if not _is_within(inner_cfg_path, playground_real):
            err = RuntimeError(
                f"forge_meta: refusing to write outside playground: {inner_cfg_path}"
            )
            err.fatal = True
            raise err
        with open(inner_cfg_path, "w", encoding="utf-8") as f:
            f.write(cand.strip())
            f.write("\n")

        run_dir = os.path.join(playground_real, "runs", "meta_eval", uuid.uuid4().hex)
        env = dict(os.environ)
        env["FORGE_REAL_RUN_ALLOWED"] = "1"
        try:
            proc = subprocess.run(
                ["python3", "cli.py", "projects/bench_obp",
                 "--run-dir", run_dir, "--seed", "0"],
                cwd=playground_real,
                env=env,
                timeout=600,
                capture_output=True,
                text=True,
            )
        except subprocess.TimeoutExpired:
            _cleanup(run_dir, playground_real)
            return float("-inf"), False

        archive_path = os.path.join(run_dir, "archive.jsonl")
        if proc.returncode != 0 or not os.path.isfile(archive_path):
            _cleanup(run_dir, playground_real)
            return float("-inf"), False

        # 本体forgeパッケージをimport(tools/validate_problem_pack.py:126,133-134と同じ手当て)。
        forge_root = str(Path(__file__).resolve().parents[2])
        if forge_root not in sys.path:
            sys.path.insert(0, forge_root)
        from forge.metrics import run_metrics

        try:
            metrics = run_metrics(archive_path)
        finally:
            _cleanup(run_dir, playground_real)

        auc = metrics.get("auc_by_candidate")
        if auc is None:
            return float("-inf"), False
        return float(auc), True


def _out_of_range(cfg: dict) -> bool:
    try:
        batch_size = cfg["batch_size"]
        parents = cfg["parents"]
        temperature = cfg["temperature"]
        generations = cfg["generations"]
        max_cheap_calls = cfg["max_cheap_calls"]
    except KeyError:
        return True
    values = (batch_size, parents, temperature, generations, max_cheap_calls)
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in values):
        return True
    if not (1 <= batch_size <= 32):
        return True
    if not (1 <= parents <= 8):
        return True
    if not (0 <= temperature <= 2):
        return True
    if generations > 20:
        return True
    if max_cheap_calls > 200:
        return True
    return False


def _is_within(path: str, root: str) -> bool:
    try:
        return os.path.commonpath([path, root]) == root
    except ValueError:
        return False


def _cleanup(run_dir: str, playground_real: str) -> None:
    run_dir_real = os.path.realpath(run_dir)
    if _is_within(run_dir_real, playground_real) and os.path.isdir(run_dir_real):
        shutil.rmtree(run_dir_real, ignore_errors=True)
