# VPS-2 Session Scripts

Скрипты для запуска длинной FreqAI сессии на VPS-2 (212.8.229.89).

## Что внутри

| Файл | Назначение |
|---|---|
| `session_runner.sh` | Batch-runner: читает `plan.yaml`, выполняет шаги последовательно, обновляет `state.json` |
| `plan_ppr_session.yaml` | План конкретной сессии (двухстадийный FL + walk-forward на PPR) |
| `upload_model_to_s3.sh` | Загрузка обученной модели в S3 beget с проверкой и опциональной очисткой |

## Подготовка VPS-2 (один раз)

```bash
# 1. Базовое ПО
apt-get update && apt-get install -y tmux jq htop python3-yaml

# 2. rclone
curl https://rclone.org/install.sh | bash
# Скопировать rclone config с VPS-1:
mkdir -p /root/.config/rclone
scp root@77.73.232.19:/root/.config/rclone/rclone.conf /root/.config/rclone/rclone.conf
rclone ls beget:1659b4b9af66-laudable-luchia/backups/ | head -5

# 3. Создать ветки в S3
rclone mkdir beget:1659b4b9af66-laudable-luchia/models/freqai
rclone mkdir beget:1659b4b9af66-laudable-luchia/backups/vps2/sessions

# 4. Структура директорий
mkdir -p /root/scripts /root/logs /root/freqtrade-ai/sessions

# 5. Клонировать analytics/ из локального репо (с локальной машины):
# rsync -avz /home/dev/trade/analytics/ root@212.8.229.89:/root/analytics/

# 6. Скопировать скрипты сюда:
# rsync -avz /home/dev/trade/scripts/vps2/ root@212.8.229.89:/root/scripts/
# chmod +x /root/scripts/*.sh
```

## Запуск сессии

```bash
# 1. Создать директорию сессии и положить туда plan
SESSION_ID="ppr_atr_hit_21_$(date +%Y%m%d_%H%M%S)"
SESSION_DIR="/root/freqtrade-ai/sessions/$SESSION_ID"
mkdir -p "$SESSION_DIR"
cp /root/scripts/plan_ppr_session.yaml "$SESSION_DIR/plan.yaml"
cp /root/scripts/session_runner.sh "$SESSION_DIR/run.sh"
chmod +x "$SESSION_DIR/run.sh"

# 2. Запустить в tmux
tmux new -d -s freqai "bash $SESSION_DIR/run.sh"

# 3. (опционально) Посмотреть прогресс
tmux attach -t freqai
# Ctrl-B D — detach (сессия продолжит)
```

## Проверка статуса (с любого места)

```bash
# Текущий шаг и статус
ssh root@212.8.229.89 "ls -td /root/freqtrade-ai/sessions/*/ | head -1 | xargs -I {} cat {}state.json | jq"

# Лог последнего шага
ssh root@212.8.229.89 "ls -td /root/freqtrade-ai/sessions/*/logs/step_*.log | head -1 | xargs tail -30"

# Сессия в tmux ещё живёт?
ssh root@212.8.229.89 "tmux ls"
```

## state.json — формат

```json
{
  "session_id": "ppr_atr_hit_21_20260523_142500",
  "started_at": "2026-05-23T14:25:00Z",
  "last_update": "2026-05-23T14:35:12Z",
  "status": "running | completed_step | failed | all_completed",
  "current_step": 2,
  "current_step_name": "feature_overlap_analysis",
  "errors": [
    {"step": "1", "name": "stage2_fl_ppr", "rc": "1", "log": "...", "at": "..."}
  ]
}
```

## Resume после ошибки

1. Прочитать ошибку: `cat $SESSION_DIR/state.json` → поле `errors`
2. Прочитать лог: `cat $SESSION_DIR/logs/step_NN_*.log`
3. Исправить причину
4. Сбросить статус: `jq '.status = "completed_step"' state.json` (или вручную поменять `current_step`)
5. Перезапустить: `bash $SESSION_DIR/run.sh` — продолжит со следующего шага
