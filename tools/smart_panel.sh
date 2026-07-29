#!/bin/bash
# smart_panel.sh - 3CLI (claude/codex/agy) parallel fan-out panel.
# Usage: smart_panel.sh "<prompt>"
# Env:   SMART_PANEL_DISABLE=claude,codex,agy  (comma-separated skip list, for A/B or debug)

set -u

PROMPT="${1:-}"

# Make sure nvm-managed node/npm global CLIs resolve regardless of caller's shell/env.
export NVM_DIR="${NVM_DIR:-$HOME/.nvm}"
if [ -s "$NVM_DIR/nvm.sh" ]; then
  # shellcheck disable=SC1091
  . "$NVM_DIR/nvm.sh" >/dev/null 2>&1
  nvm use default >/dev/null 2>&1
fi

# agy (Antigravity CLI) lives under ~/.local/bin; make sure it resolves
# regardless of caller's shell/env (non-login shells may not have it).
export PATH="$HOME/.local/bin:$PATH"

DISABLE=",${SMART_PANEL_DISABLE:-},"
TMPDIR="$(mktemp -d)"
trap 'rm -rf "$TMPDIR"' EXIT

is_disabled() {
  case "$DISABLE" in
    *",$1,"*) return 0 ;;
    *) return 1 ;;
  esac
}

run_claude() {
  timeout 120 claude -p --model sonnet "$PROMPT" >"$TMPDIR/claude.out" 2>"$TMPDIR/claude.err"
  echo $? >"$TMPDIR/claude.rc"
}

run_codex() {
  timeout 120 codex exec -m gpt-5.5 "$PROMPT" >"$TMPDIR/codex.out" 2>"$TMPDIR/codex.err"
  echo $? >"$TMPDIR/codex.rc"
}

run_agy() {
  timeout 120 agy -p "$PROMPT" >"$TMPDIR/agy.out" 2>"$TMPDIR/agy.err"
  echo $? >"$TMPDIR/agy.rc"
}

PIDS=()

if ! is_disabled claude; then
  run_claude & PIDS+=($!)
fi
if ! is_disabled codex; then
  run_codex & PIDS+=($!)
fi
if ! is_disabled agy; then
  run_agy & PIDS+=($!)
fi

for pid in "${PIDS[@]:-}"; do
  [ -n "$pid" ] && wait "$pid"
done

SUCCESS_COUNT=0
OUTPUT=""
OK_LIST=""
ABSENT_LIST=""

for name in claude codex agy; do
  if is_disabled "$name"; then
    echo "skip: $name (disabled via SMART_PANEL_DISABLE)" >&2
    continue
  fi
  rc="$(cat "$TMPDIR/$name.rc" 2>/dev/null || echo 1)"
  out="$(cat "$TMPDIR/$name.out" 2>/dev/null || true)"
  if [ "$rc" = "0" ] && [ -n "$out" ]; then
    echo "ok: $name" >&2
    SUCCESS_COUNT=$((SUCCESS_COUNT + 1))
    OK_LIST="${OK_LIST}${OK_LIST:+,}$name"
    OUTPUT="${OUTPUT}## Panelist: $name
${out}

"
  else
    echo "fail: $name (rc=$rc)" >&2
    ABSENT_LIST="${ABSENT_LIST}${ABSENT_LIST:+,}$name(rc=$rc)"
  fi
done

if [ "$SUCCESS_COUNT" -eq 0 ]; then
  exit 1
fi

# 縮退の常時可視化: 1行目にパネル出欠を必ず出す。2026-07-28 P-A v6走行4本で
# codex/agyが25回全欠席していたのに、成功席が1つでもあると黙って通る仕様の
# ため誰も気づけなかった。この行は下流のLLMプロンプトにも混ざるが1行の実害
# より走行ログでの可視性を優先する。
printf '[panel ok:%s absent:%s]\n\n%s' "${OK_LIST:-none}" "${ABSENT_LIST:-none}" "$OUTPUT"
exit 0
