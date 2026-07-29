#!/bin/zsh
# 24時間365日ノンストップ運用の入口。tools/run_real.sh(1日1走行のSSoT原則)とは
# 別モード: 同一run_dirを使い続けてcli.pyを繰り返し呼び、archiveを引き継いで
# 世代を積み重ね続ける。停止するまで走り続ける(Ctrl-C / kill で止める)。
# 使い方: zsh tools/run_continuous.sh <projects/配下の問題名 | 問題パックのパス>
set -uo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE"

PROJ="${1:?usage: run_continuous.sh <projects/<name> | /path/to/problem_pack>}"
[[ -d "projects/$PROJ" ]] && PROJ="projects/$PROJ"
[[ -f "$PROJ/problem.py" ]] || { echo "no such problem pack: $PROJ"; exit 2; }
PACK_NAME="$(basename "$PROJ")"

if ! python3 tools/validate_problem_pack.py "$PROJ" --json /dev/null; then
  echo "DENIED: ${PACK_NAME}はproblem pack契約違反(tools/validate_problem_pack.py参照)"
  exit 4
fi

RUNS_DIR="${FORGE_REAL_RUNS_DIR:-runs}"
mkdir -p "$RUNS_DIR"
RUN_DIR="$RUNS_DIR/${PACK_NAME}-continuous"
mkdir -p "$RUN_DIR"

if [[ "${FORGE_MOCK:-}" != "1" ]]; then
  [[ -f .env.local ]] || { echo "missing .env.local"; exit 5; }
  set -a; source .env.local; set +a
  [[ -f .env.override ]] && { set -a; source .env.override; set +a; }
fi
export FORGE_REAL_RUN_ALLOWED=1

# 無料枠LLMのまれなハング(実測: r.read()中の読み込みがtimeout秒を超えて
# 戻らないケースあり)に対する安全網。1cycleがこれを超えたら強制終了し
# 次cycleへ進む。archiveは引き継がれるので打ち切っても致命的損失にはならない。
CYCLE_TIMEOUT="${CYCLE_TIMEOUT:-1200}"

echo "start continuous run: pack=${PACK_NAME} run_dir=${RUN_DIR} $(date -u +%FT%TZ)"
cycle=0
while true; do
  cycle=$((cycle + 1))
  echo "--- cycle ${cycle} $(date -u +%FT%TZ) ---" >> "$RUN_DIR.log"
  python3 cli.py "$PROJ" --run-dir "$RUN_DIR" >> "$RUN_DIR.log" 2>&1 &
  cpid=$!
  waited=0
  while kill -0 "$cpid" 2>/dev/null; do
    sleep 5
    waited=$((waited + 5))
    if [[ $waited -ge $CYCLE_TIMEOUT ]]; then
      echo "警告: cycle ${cycle} が${CYCLE_TIMEOUT}秒超過。強制終了して次cycleへ。" >> "$RUN_DIR.log"
      kill "$cpid" 2>/dev/null
      sleep 2
      kill -9 "$cpid" 2>/dev/null
      break
    fi
  done
  wait "$cpid" 2>/dev/null
  rc=$?
  if [[ $rc -ne 0 ]]; then
    echo "警告: cycle ${cycle} exit=${rc} $(date -u +%FT%TZ)" >> "$RUN_DIR.log"
  fi
done
