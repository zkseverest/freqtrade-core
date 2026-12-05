#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Watchdog для FreqUI webserver (freqtrade webserver, режим просмотра бэктестов)
#
# Зачем: контейнер с политикой restart=always НЕ поднимается Docker'ом обратно,
# если его остановили явной командой (docker stop / compose stop / compose down).
# Ровно так 20.08.2026 webserver на VPS-2 пролежал 5 суток незамеченным.
# Watchdog закрывает и этот случай, и зависший процесс: он проверяет живой ответ
# HTTP-эндпойнта, а не статус контейнера.
#
# Логика: /api/v1/ping → при N неудачах подряд → docker compose up -d <сервис>.
# Cooldown защищает от бесконечного цикла подъёмов, если контейнер не стартует.
#
# Настраивается переменными окружения (значения по умолчанию — локальная машина):
#   COMPOSE_DIR, SERVICE, URL, LOG, FAILS_NEEDED, COOLDOWN
# ---------------------------------------------------------------------------
set -uo pipefail

COMPOSE_DIR="${COMPOSE_DIR:-/home/dev/trade/user-data-ai}"
SERVICE="${SERVICE:-freqtrade-freqai}"
URL="${URL:-http://127.0.0.1:8090/api/v1/ping}"
LOG="${LOG:-${COMPOSE_DIR}/logs/frequi_watchdog.log}"
FAILS_NEEDED="${FAILS_NEEDED:-2}"   # неудач подряд до вмешательства (2 × 2 мин ≈ 4 мин)
COOLDOWN="${COOLDOWN:-600}"         # минимум секунд между попытками подъёма

STATE_DIR="/tmp/frequi_watchdog"
STAMP="${STATE_DIR}/${SERVICE}.last_up"
FAILS_FILE="${STATE_DIR}/${SERVICE}.fails"

mkdir -p "$STATE_DIR" "$(dirname "$LOG")" 2>/dev/null

# Запись строки в лог с меткой времени UTC
log() {
    printf '%s %s\n' "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" "$1" >> "$LOG"
}

# Проверка живости API: ping не требует авторизации и отвечает {"status":"pong"}
ping_ok() {
    curl -fsS --max-time 10 "$URL" 2>/dev/null | grep -q pong
}

if ping_ok; then
    echo 0 > "$FAILS_FILE"
    exit 0
fi

fails=$(( $(cat "$FAILS_FILE" 2>/dev/null || echo 0) + 1 ))
echo "$fails" > "$FAILS_FILE"
log "ping не прошёл (${URL}); неудач подряд: ${fails}/${FAILS_NEEDED}"

if [ "$fails" -lt "$FAILS_NEEDED" ]; then
    exit 0
fi

now=$(date +%s)
last=$(cat "$STAMP" 2>/dev/null || echo 0)
elapsed=$(( now - last ))
if [ "$elapsed" -lt "$COOLDOWN" ]; then
    log "подъём пропущен: с прошлой попытки ${elapsed} с, cooldown ${COOLDOWN} с"
    exit 0
fi
echo "$now" > "$STAMP"

log "подъём контейнера: docker compose up -d ${SERVICE} (dir=${COMPOSE_DIR})"
out=$(cd "$COMPOSE_DIR" && docker compose up -d "$SERVICE" 2>&1)
log "вывод compose: $(printf '%s' "$out" | tr '\n' '|')"

sleep 20
if ping_ok; then
    log "ВОССТАНОВЛЕН: ping отвечает"
    echo 0 > "$FAILS_FILE"
else
    log "ОШИБКА: после подъёма ping по-прежнему не отвечает — нужна ручная проверка"
fi
