#!/bin/bash
# Главный batch-runner для длинной FreqAI сессии на VPS-2.
#
# Архитектура:
#   - Читает plan.yaml: список шагов с командами
#   - Каждый шаг логируется в logs/step_NN.log
#   - state.json обновляется атомарно после каждого шага
#   - При ошибке шага: останавливается, обновляет state, выходит
#   - Все шаги выполняются последовательно (не параллельно)
#
# Запуск (внутри tmux):
#   tmux new -s freqai_session
#   bash /root/freqtrade-ai/sessions/<id>/run.sh
#   Ctrl-B D  (detach — сессия продолжит работать)
#
# Проверка статуса:
#   cat /root/freqtrade-ai/sessions/<id>/state.json | jq

set -uo pipefail

SESSION_DIR="${SESSION_DIR:-$(dirname "$(readlink -f "$0")")}"
PLAN_FILE="${SESSION_DIR}/plan.yaml"
STATE_FILE="${SESSION_DIR}/state.json"
LOGS_DIR="${SESSION_DIR}/logs"

mkdir -p "$LOGS_DIR"

# Утилита: обновить state.json атомарно
update_state() {
    local key="$1"
    local value="$2"
    local tmp=$(mktemp)
    jq --arg k "$key" --arg v "$value" '.[$k] = $v | .last_update = (now | strftime("%Y-%m-%dT%H:%M:%SZ"))' \
        "$STATE_FILE" > "$tmp" && mv "$tmp" "$STATE_FILE"
}

update_state_step() {
    local step_idx="$1"
    local step_name="$2"
    local status="$3"
    local tmp=$(mktemp)
    jq --argjson i "$step_idx" --arg name "$step_name" --arg s "$status" \
       '.current_step = $i | .current_step_name = $name | .status = $s | .last_update = (now | strftime("%Y-%m-%dT%H:%M:%SZ"))' \
       "$STATE_FILE" > "$tmp" && mv "$tmp" "$STATE_FILE"
}

# Инициализация state если первый запуск
if [[ ! -f "$STATE_FILE" ]]; then
    cat > "$STATE_FILE" <<EOF
{
  "session_id": "$(basename "$SESSION_DIR")",
  "started_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "last_update": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "status": "starting",
  "current_step": 0,
  "current_step_name": "",
  "errors": []
}
EOF
fi

log_global() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "${LOGS_DIR}/runner.log"
}

# Парсим plan.yaml через python (yq может не быть)
STEPS_JSON=$(python3 -c "
import yaml, json, sys
with open('$PLAN_FILE') as f:
    p = yaml.safe_load(f)
print(json.dumps(p.get('steps', [])))
")

N_STEPS=$(echo "$STEPS_JSON" | jq 'length')
log_global "Plan: $N_STEPS шагов"

# Проверяем с какого шага продолжать (resume)
CURRENT=$(jq -r '.current_step' "$STATE_FILE")
RESUME_FROM=0

if [[ "$CURRENT" -gt 0 ]]; then
    STATUS=$(jq -r '.status' "$STATE_FILE")
    if [[ "$STATUS" == "completed_step" ]]; then
        RESUME_FROM=$((CURRENT + 1))
        log_global "Resume: продолжаю с шага $RESUME_FROM (предыдущий $CURRENT завершён)"
    elif [[ "$STATUS" == "failed" ]]; then
        log_global "STOP: предыдущий запуск упал на шаге $CURRENT. Исправь ошибку и сбрось state."
        exit 1
    else
        log_global "STOP: непонятный status=$STATUS. Сбрось state вручную."
        exit 1
    fi
fi

for ((i=RESUME_FROM; i<N_STEPS; i++)); do
    NAME=$(echo "$STEPS_JSON" | jq -r ".[$i].name")
    CMD=$(echo "$STEPS_JSON" | jq -r ".[$i].cmd")
    CWD=$(echo "$STEPS_JSON" | jq -r ".[$i].cwd // \"$SESSION_DIR\"")
    STEP_LOG="${LOGS_DIR}/step_$(printf '%02d' $i)_${NAME}.log"

    log_global "=== Шаг $i/$((N_STEPS-1)): $NAME ==="
    log_global "    cmd: $CMD"
    log_global "    log: $STEP_LOG"
    update_state_step "$i" "$NAME" "running"

    START_TS=$(date +%s)
    (
        cd "$CWD"
        echo "[START $(date)] $CMD" >> "$STEP_LOG"
        eval "$CMD" >> "$STEP_LOG" 2>&1
    )
    RC=$?
    END_TS=$(date +%s)
    DURATION=$((END_TS - START_TS))

    if [[ $RC -eq 0 ]]; then
        log_global "    ✅ OK за ${DURATION}s"
        update_state_step "$i" "$NAME" "completed_step"
    else
        log_global "    ❌ FAILED (rc=$RC) за ${DURATION}s. См. $STEP_LOG"
        # Записываем ошибку
        tmp=$(mktemp)
        jq --arg i "$i" --arg name "$NAME" --arg rc "$RC" --arg log "$STEP_LOG" \
           '.status = "failed" | .errors += [{step: $i, name: $name, rc: $rc, log: $log, at: (now | strftime("%Y-%m-%dT%H:%M:%SZ"))}]' \
           "$STATE_FILE" > "$tmp" && mv "$tmp" "$STATE_FILE"
        exit 2
    fi
done

log_global "=== ВСЕ ШАГИ ЗАВЕРШЕНЫ УСПЕШНО ==="
update_state "status" "all_completed"
