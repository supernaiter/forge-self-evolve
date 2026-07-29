"""forge_meta_prompt: forge自身の変異オペレータのプロンプト摂動文字列
(forge/operators.py PERTURBATIONS、現行6本)を進化させるメタ問題パック。

forge_meta(projects/forge_meta、config.jsonの数値4キーを進化させるparam_mode)の次段。
forge_meta_promptはparam_space/renderを定義しない = text mode。外側の変異はLLMが行う
(候補=プロンプト摂動文字列のJSON配列そのものを外側LLMに書き換えさせる)。

候補の形式は `{"perturbations": ["...", ...]}` のJSONテキスト1個。各要素は
build_prompt()のInstruction:行に差し込まれる英語1文で、3〜8本・各10〜200文字・
ASCII printableのみ・要素重複禁止(V0、_validate()参照)。

スコアは、その候補のperturbationsをTRAIN_PACKS(bench_obp/bench_tsp/bench_jssp)3問の
内側config.jsonへ書き込み、playground(the GPU host's local clone of forge itself、壊してよい
隔離環境)上で短縮スケール走行し、各問題のauc_by_candidateを較正済みのmu/sigmaで
z化して平均したもの(mean z)。held-out(bench_capset)は進化中は一切使わない
(検収A/Bで人間が別途回す)。

較正定数(calibration.json)はこのパックに同梱するファイルで、tools/calibrate_forge_meta_prompt.py
が現行PERTURBATIONS(seed候補)でTRAIN_PACKS×seed0..4を走らせて生成する。形式:
  {"bench_obp": {"mu": <float>, "sigma": <float>, "n": 5}, "bench_tsp": {...}, "bench_jssp": {...}}
ファイル不在・キー欠落・sigma<1e-9 は計測器故障として fatal(候補の生死ではなく走行を止める)。

内側seedは近似CRN(共通乱数)で回す: 評価カウンタ // 6 (外側batch_sizeと同じ窓幅) を5で
割った余りを使い、世代内の候補はほぼ同じ内側seedで走る。世代内比較の分散を減らすためで、
seed固定への過適合は最終検収の多シードA/Bで守る(design: reports/design_prompt_evolution_20260728.md)。
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

DESCRIPTION = (
    "You are evolving the mutation-prompt perturbation set used inside an evolutionary "
    "code-search harness (forge). A candidate is a single JSON object of the exact shape "
    '{"perturbations": ["...", ...]}. Each list element is ONE English instruction sentence '
    "that gets inserted into a mutation prompt as \"Instruction: <sentence>\" to steer how "
    "an LLM rewrites a candidate solution.\n\n"
    "Hard constraints (violating any of these makes the candidate invalid, scored as failure):\n"
    "- valid JSON, a dict with exactly one key: \"perturbations\"\n"
    "- the value is a list of 3 to 8 strings\n"
    "- each string is 10 to 200 characters after trimming whitespace\n"
    "- ASCII printable characters only (no non-English text, no control characters)\n"
    "- no duplicate strings (after trimming)\n\n"
    "Your job is to INVENT a new set of mutation strategies that is as diverse as possible: "
    "each sentence should push the rewriting LLM toward a genuinely different kind of change "
    "(different scale of edit, different source of novelty, different attitude toward the "
    "constraints). Do not just rephrase the sentences you see in the parent candidates — "
    "propose mutation strategies of your own, and feel free to replace, merge, split, or drop "
    "existing ones as long as the final set stays diverse and within the hard constraints "
    "above."
    # round 1 of self-evolution listed concrete strategy examples at this spot in the
    # prompt, and the winning candidate came back as a near-verbatim copy of them
    # (an anchoring effect — see README.md). Do not add examples here.
)

_DEFAULT_PLAYGROUND = "/tmp/forge_playground"

# 進化対象はperturbationsのみ。forge_metaと違いbatch_size/parents/temperature/dedup_hammingは
# 固定(現行既定値)にして、候補間の差が「摂動文字列の質」だけから来るようにする。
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
    "batch_size": 8,
    "parents": 3,
    "temperature": 0.8,
    "dedup_hamming": 3,
}

# train = 目的関数(進化中に使う)。held-out(bench_capset)は検収A/B専用でここには含めない。
TRAIN_PACKS = ["bench_obp", "bench_tsp", "bench_jssp"]

# 外側batch_sizeと揃えた窓幅。同一世代の候補をほぼ同じ内側seedで走らせる近似CRN。
_INNER_SEED_WINDOW = 6
_INNER_SEED_MODULO = 5

# 早期打ち切りゲート(段1=obp)の閾値。フラット走行(改善ゼロ)がz≈-1.06なので、
# -2.0未満は「seedより明確に悪化させる摂動」だけを弾く(2026-07-29較正実測に基づく)。
_EARLY_KILL_Z = -2.0

_SCORE_LOCK = threading.Lock()
_eval_counter = 0  # _SCORE_LOCK配下でのみ増分する(直列化されているので追加ロック不要)。

_calibration_cache: dict | None = None


class Problem:
    DESCRIPTION = DESCRIPTION

    def seed(self) -> list[str]:
        # 本体forge.operators.PERTURBATIONSをimportしてそのまま使う。ハードコピーすると
        # 本体側を変更した際にここだけ古いままドリフトする事故が起きるため禁止。
        _ensure_forge_root_on_path()
        from forge.operators import PERTURBATIONS
        return [json.dumps({"perturbations": PERTURBATIONS}, ensure_ascii=False)]

    def score(self, cand: str):
        # 内側走行がplayground内のTRAIN_PACKS各config.jsonと内側cheap(8021)のスロットを
        # 共有するため候補間は直列化する(forge_meta準拠)。1候補の中では
        # 「obpゲート→(tsp,jssp)並列」の2段構成(下記_score_locked)。
        # 最悪ケースは 600s(obp) + 600s(並列tsp/jssp) = 1200s なので eval_timeout=2000で足りる。
        with _SCORE_LOCK:
            return self._score_locked(cand)

    def _score_locked(self, cand: str):
        stripped = _validate(cand)
        if stripped is None:
            return float("-inf"), False

        # 計測器の故障(較正未実施・playground不在)はここから先で fatal として送出される。
        # V0不合格候補はここへ到達しない(=playground/calibrationに触れない)。
        calibration = _load_calibration()
        playground_real = _resolve_playground()

        inner_seed = _next_inner_seed()
        inner_cfg = _build_inner_config(stripped)

        def z_of(pack: str, auc: float) -> float:
            return (auc - calibration[pack]["mu"]) / calibration[pack]["sigma"]

        # 段1: obpゲート(早期打ち切り)。obpはsigmaが安定しており、改善ゼロのフラット走行
        # でも z≈-1.06 にしかならない。z < _EARLY_KILL_Z は「探索を積極的に壊す摂動」
        # なので残り2問を走らせずに捨て、駄目候補のコストを約1/3にする。
        gate_pack = TRAIN_PACKS[0]
        auc0 = run_inner_once(gate_pack, playground_real, inner_seed, inner_cfg)
        if auc0 is None:
            return float("-inf"), False
        z0 = z_of(gate_pack, auc0)
        if z0 < _EARLY_KILL_Z:
            return float("-inf"), False

        # 段2: 残り2問を並列走行。書き込み先config.jsonはパック毎に別ファイル、
        # run_dirはuuidで独立。8021のスロット(parallel8)を2走行×cheap_workers4=8で
        # ちょうど使い切る(較正時と同じcheap_workers=4を保ち、較正条件との乖離を避ける。
        # スロット超過分はllama-server側でキューされるだけで結果分布は変わらない)。
        rest = TRAIN_PACKS[1:]
        z_scores = [z0]
        with ThreadPoolExecutor(max_workers=len(rest)) as pool:
            futures = {pool.submit(run_inner_once, p, playground_real, inner_seed, inner_cfg): p
                       for p in rest}
            aucs = {futures[f]: f.result() for f in as_completed(futures)}
        for pack in rest:
            auc = aucs[pack]
            if auc is None:
                return float("-inf"), False
            z_scores.append(z_of(pack, auc))

        return float(sum(z_scores) / len(z_scores)), True


def _validate(cand: str) -> list[str] | None:
    """候補V0検証。合格ならstrip済みリストを返す。不合格はNone。"""
    try:
        data = json.loads(cand)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    if set(data.keys()) != {"perturbations"}:
        return None
    items = data["perturbations"]
    if not isinstance(items, list):
        return None
    if not (3 <= len(items) <= 8):
        return None
    if not all(isinstance(x, str) and not isinstance(x, bool) for x in items):
        return None
    stripped = [x.strip() for x in items]
    for s in stripped:
        if not (10 <= len(s) <= 200):
            return None
        if not all(32 <= ord(c) <= 126 for c in s):
            return None
    if len(set(stripped)) != len(stripped):
        return None
    return stripped


def _build_inner_config(perturbations: list[str]) -> dict:
    """内側TRAIN_PACKS用config.jsonの中身を組み立てる。problem.pyとtools/
    calibrate_forge_meta_prompt.pyで共有し、二重実装を避ける。"""
    cfg = dict(_FIXED_INNER_CONFIG)
    cfg["perturbations"] = list(perturbations)
    return cfg


def _build_inner_env() -> dict[str, str]:
    """内側subprocessへ渡すenvの柵。外側はFORGE_CHEAP_POOLで8003(Qwen3-Coder-30B)と
    8021(qwen25c-1.5b)を混合する想定だが、forge_meta方式のenv=dict(os.environ)丸ごと
    継承だと外側poolがそのまま内側(8021固定想定)へ漏れる。そこでFORGE_CHEAP__/FORGE_SMART_
    始まりのキーを全除去してベースを作り、FORGE_META_INNER_ENV_JSON(JSON dict文字列)が
    あれば内側向けの明示指定として上書き適用する。FORGE_REAL_RUN_ALLOWEDは
    上書き内容に関わらず最後に1で明示セットする(内側走行がゲートで弾かれないため)。"""
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("FORGE_CHEAP_") and not k.startswith("FORGE_SMART_")
    }
    override_json = os.environ.get("FORGE_META_INNER_ENV_JSON")
    if override_json:
        try:
            override = json.loads(override_json)
        except (json.JSONDecodeError, TypeError, ValueError):
            override = None
        if isinstance(override, dict):
            for k, v in override.items():
                env[str(k)] = str(v)
    env["FORGE_REAL_RUN_ALLOWED"] = "1"
    return env


def _next_inner_seed() -> int:
    """近似CRN: 評価カウンタ // 外側batch_size幅(6) を5で割った余り。世代内の候補は
    ほぼ同じ内側seedで走り世代内比較の分散を下げる。世代を跨いだseed固定は特定seedへの
    過適合を生むため窓を進める。呼び出しは_SCORE_LOCK配下前提(直列化済み)。"""
    global _eval_counter
    seed = (_eval_counter // _INNER_SEED_WINDOW) % _INNER_SEED_MODULO
    _eval_counter += 1
    return seed


def _resolve_playground() -> str:
    playground = os.environ.get("FORGE_META_PLAYGROUND", _DEFAULT_PLAYGROUND)
    playground_real = os.path.realpath(playground)
    if not os.path.isdir(playground_real):
        # 計測器そのものの故障(playgroundが無い) — 候補の生死ではなく走行を止める。
        err = RuntimeError(f"forge_meta_prompt: playground not found: {playground_real}")
        err.fatal = True
        raise err
    return playground_real


def _load_calibration() -> dict:
    """calibration.jsonをlazyロードしキャッシュする。不在・キー欠落・sigma過小は
    計測器故障としてfatal(候補の生死ではなく走行そのものを止める)。"""
    global _calibration_cache
    if _calibration_cache is not None:
        return _calibration_cache

    cal_path = Path(__file__).resolve().parent / "calibration.json"
    if not cal_path.is_file():
        err = RuntimeError(f"forge_meta_prompt: calibration.json not found: {cal_path}")
        err.fatal = True
        raise err
    try:
        data = json.loads(cal_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
        err = RuntimeError(f"forge_meta_prompt: calibration.json invalid: {exc}")
        err.fatal = True
        raise err
    if not isinstance(data, dict):
        err = RuntimeError("forge_meta_prompt: calibration.json must be a JSON object")
        err.fatal = True
        raise err

    for pack in TRAIN_PACKS:
        entry = data.get(pack)
        if not isinstance(entry, dict) or "mu" not in entry or "sigma" not in entry:
            err = RuntimeError(f"forge_meta_prompt: calibration.json missing entry for {pack}")
            err.fatal = True
            raise err
        mu, sigma = entry["mu"], entry["sigma"]
        if isinstance(mu, bool) or not isinstance(mu, (int, float)):
            err = RuntimeError(f"forge_meta_prompt: calibration.json mu invalid for {pack}")
            err.fatal = True
            raise err
        if isinstance(sigma, bool) or not isinstance(sigma, (int, float)) or sigma < 1e-9:
            err = RuntimeError(
                f"forge_meta_prompt: calibration.json sigma too small for {pack}: {sigma!r}"
            )
            err.fatal = True
            raise err

    _calibration_cache = data
    return data


def _ensure_forge_root_on_path() -> None:
    forge_root = str(Path(__file__).resolve().parents[2])
    if forge_root not in sys.path:
        sys.path.insert(0, forge_root)


def run_inner_once(pack: str, playground_real: str, seed: int, inner_cfg: dict) -> float | None:
    """内側1走行を実行しauc_by_candidateを返す(失敗はNone)。run_dirは成功・失敗いずれも
    rmtreeする。problem.pyのscore()とtools/calibrate_forge_meta_prompt.pyの較正走行が
    このロジックを共有する(二重実装を避ける)。"""
    inner_cfg_path = os.path.realpath(
        os.path.join(playground_real, "projects", pack, "config.json")
    )
    if not _is_within(inner_cfg_path, playground_real):
        err = RuntimeError(
            f"forge_meta_prompt: refusing to write outside playground: {inner_cfg_path}"
        )
        err.fatal = True
        raise err
    with open(inner_cfg_path, "w", encoding="utf-8") as f:
        json.dump(inner_cfg, f, ensure_ascii=False, sort_keys=True)
        f.write("\n")

    run_dir = os.path.join(playground_real, "runs", "meta_eval", uuid.uuid4().hex)
    env = _build_inner_env()
    try:
        proc = subprocess.run(
            ["python3", "cli.py", f"projects/{pack}", "--run-dir", run_dir, "--seed", str(seed)],
            cwd=playground_real,
            env=env,
            timeout=600,
            capture_output=True,
            text=True,
        )
    except subprocess.TimeoutExpired:
        _cleanup(run_dir, playground_real)
        return None

    archive_path = os.path.join(run_dir, "archive.jsonl")
    if proc.returncode != 0 or not os.path.isfile(archive_path):
        _cleanup(run_dir, playground_real)
        return None

    # 本体forgeパッケージをimport(tools/validate_problem_pack.py:126,133-134と同じ手当て)。
    _ensure_forge_root_on_path()
    from forge.metrics import run_metrics

    try:
        metrics = run_metrics(archive_path)
    finally:
        _cleanup(run_dir, playground_real)

    auc = metrics.get("auc_by_candidate")
    if auc is None:
        return None
    return float(auc)


def _is_within(path: str, root: str) -> bool:
    try:
        return os.path.commonpath([path, root]) == root
    except ValueError:
        return False


def _cleanup(run_dir: str, playground_real: str) -> None:
    run_dir_real = os.path.realpath(run_dir)
    if _is_within(run_dir_real, playground_real) and os.path.isdir(run_dir_real):
        shutil.rmtree(run_dir_real, ignore_errors=True)
