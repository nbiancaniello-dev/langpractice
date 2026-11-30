#!/usr/bin/env bash
# Smoke test for a running stack (docker compose up --build) with a real GOOGLE_API_KEY.
#
# Usage:
#   scripts/smoke_test.sh                     # API at http://localhost:8000
#   API_URL=http://localhost:8080/api scripts/smoke_test.sh   # through the web container's nginx
#
# Needs only bash and curl. It prints every answer and intent with a PASS/FAIL hint.
# The answers come from Gemini, so the hints are heuristics (keywords), not exact checks:
# read the answers too. Exit code: 0 if every check passed, 1 otherwise, 2 if the API
# is not usable (down, or no GOOGLE_API_KEY).

set -u

API_URL="${API_URL:-http://localhost:8000}"
API_URL="${API_URL%/}"
RUN_ID="smoke-$(date +%s)-$$"
PASSED=0
FAILED=0

if [ -t 1 ]; then
  GREEN=$'\033[32m' RED=$'\033[31m' BOLD=$'\033[1m' DIM=$'\033[2m' RESET=$'\033[0m'
else
  GREEN='' RED='' BOLD='' DIM='' RESET=''
fi

pass() { PASSED=$((PASSED + 1)); printf '  %sPASS%s %s\n' "$GREEN" "$RESET" "$1"; }
fail() { FAILED=$((FAILED + 1)); printf '  %sFAIL%s %s\n' "$RED" "$RESET" "$1"; }

# Escape a string for a JSON string literal (backslash, quote, newlines, tabs).
json_escape() {
  local s=$1
  s=${s//\\/\\\\}
  s=${s//\"/\\\"}
  s=${s//$'\n'/\\n}
  s=${s//$'\t'/\\t}
  printf '%s' "$s"
}

# Extract a top-level string field from a JSON object (good enough for this API's answers).
json_field() {
  local field=$1 body=$2
  # sed -E works with both GNU sed (Linux, Git Bash) and BSD sed (macOS).
  printf '%s' "$body" | sed -nE "s/.*\"$field\":[[:space:]]*\"(([^\"\\\\]|\\\\.)*)\".*/\1/p" | head -n 1
}

# Turn JSON escapes back into text for printing.
unescape() {
  printf '%b' "$(printf '%s' "$1" | sed 's/\\"/"/g; s/\\\//\//g')"
}

BODY=''
STATUS=''
# POST /chat. Sets BODY and STATUS.
chat() {
  local thread=$1 role=$2 message=$3 out
  local payload
  payload=$(printf '{"thread_id":"%s","role":"%s","message":"%s"}' \
    "$(json_escape "$thread")" "$role" "$(json_escape "$message")")
  out=$(curl -sS --max-time 120 -w '\n%{http_code}' -X POST "$API_URL/chat" \
    -H 'Content-Type: application/json' --data-binary "$payload" 2>&1) || {
    BODY=$out
    STATUS=000
    return
  }
  STATUS=${out##*$'\n'}
  BODY=${out%$'\n'*}
}

# Ask one question, print it, and check the intent and answer keywords.
#   ask <title> <thread> <role> <message> <expected intent> <answer regex (case-insensitive)>
ask() {
  local title=$1 thread=$2 role=$3 message=$4 want_intent=$5 want_answer=$6
  printf '\n%s%s%s %s(%s)%s\n' "$BOLD" "$title" "$RESET" "$DIM" "$role" "$RESET"
  printf '  > %s\n' "$message"
  chat "$thread" "$role" "$message"
  if [ "$STATUS" != "200" ]; then
    fail "HTTP $STATUS: $BODY"
    if [ "$STATUS" = "503" ]; then
      printf '\n%sThe API answered 503: %s%s\n' "$RED" "$(unescape "$(json_field detail "$BODY")")" "$RESET"
      printf 'Set GOOGLE_API_KEY in .env at the repo root and run: docker compose up -d api\n'
      exit 2
    fi
    return
  fi
  local intent answer
  intent=$(json_field intent "$BODY")
  answer=$(unescape "$(json_field answer "$BODY")")
  printf '%s\n' "$answer" | sed 's/^/  | /'
  printf '  intent: %s   sources: %s\n' "$intent" "$(printf '%s' "$BODY" | sed -n 's/.*"sources":[[:space:]]*\(\[[^]]*\]\).*/\1/p')"
  if [ "$intent" = "$want_intent" ]; then pass "intent is $want_intent"; else fail "intent is '$intent', expected $want_intent"; fi
  if printf '%s' "$answer" | grep -qiE "$want_answer"; then
    pass "answer matches /$want_answer/"
  else
    fail "answer does not match /$want_answer/ (check it by hand)"
  fi
}

printf '%sSmoke test against %s%s\n' "$BOLD" "$API_URL" "$RESET"

# 1. Health
printf '\n%sGET /health%s\n' "$BOLD" "$RESET"
health=$(curl -sS --max-time 10 "$API_URL/health" 2>&1) || {
  fail "API not reachable at $API_URL ($health)"
  printf 'Start the stack with: docker compose up --build\n'
  exit 2
}
printf '  %s\n' "$health"
if printf '%s' "$health" | grep -Eq '"database": *"ok"'; then pass "database ok"; else fail "database not ok"; fi
if printf '%s' "$health" | grep -Eq '"gemini_configured": *true'; then
  pass "GOOGLE_API_KEY is set"
else
  fail "GOOGLE_API_KEY is not set: /chat will answer 503"
fi

# 2. Customer FAQ (RAG)
ask "Customer FAQ (RAG)" "$RUN_ID-faq" cliente \
  "¿Hasta qué hora abren los sábados?" faq "14(:00)?"

# 3. Customer order lookup (order agent + consultar_pedido)
ask "Customer order lookup" "$RUN_ID-order" cliente \
  "¿Dónde está mi pedido P-1038? Mi email es valentina.diaz@example.com" order_status "enviado|CA563102056AR"

# 4. Customer asking about stock: the router must refuse (fallback, no tools)
ask "Customer asks about stock (must be refused)" "$RUN_ID-refuse" cliente \
  "¿Cuánto stock les queda de avena?" inventory "solo para el equipo de la tienda"

# 5. Owner low stock (owner agent + productos_bajo_stock)
ask "Owner low stock" "$RUN_ID-owner" dueno \
  "¿Qué productos están por debajo del stock mínimo?" inventory "avena|arroz|caf[eé]"

# 6. Memory: two turns on one thread_id (the checkpointer keeps the first turn)
memory_thread="$RUN_ID-memory"
ask "Memory, turn 1: order number only" "$memory_thread" cliente \
  "Quiero saber el estado de mi pedido P-1038" order_status "mail"
ask "Memory, turn 2: email only (needs turn 1)" "$memory_thread" cliente \
  "Mi email es valentina.diaz@example.com" order_status "enviado|CA563102056AR"

printf '\n%s%d passed, %d failed%s\n' "$BOLD" "$PASSED" "$FAILED" "$RESET"
[ "$FAILED" -eq 0 ]
