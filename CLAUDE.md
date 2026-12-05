# CLAUDE.md — Контекст и индекс агента проекта Freqtrade / FreqAI (`vps-74`)

При работе на этом сервере (`45.67.57.74` / `vps-74`) в каталоге `/root/freqtrade-ai` следуй полной инструкции **Агент Freqtrade / FreqAI**:
- Локальный скилл Claude Code на `vps-74`: `/root/.claude/skills/agent-freqtrade/SKILL.md`
- На управляющем сервере (`vps-control`):
  - Antigravity: `/home/zhdanov/.gemini/config/skills/agent-freqtrade/SKILL.md`
  - Claude Code: `/home/zhdanov/.claude/skills/agent-freqtrade/SKILL.md`
  - Единый индекс всех агентов и серверов: `/home/zhdanov/projects/AGENTS.md` и `/home/zhdanov/projects/CLAUDE.md`

---

## 1. Контейнеры, порты и сетевая защита

1. **Торговля Dry-Run (`freqtrade-dryrun`)**:
   - URL (FreqUI / REST API): `https://freq.ksz332.xyz` -> `127.0.0.1:8091 -> 8080` (`mem_limit: 4g`)
   - Стратегия: `MACrossBaseline_2h` (`/freqtrade/user_data/strategies_macross2h_rt`), конфиг `/root/freqtrade-ai/config_dryrun.json`, БД сделок `trades/tradesv3.dryrun_m2h.sqlite`, лог `logs/freqtrade_dryrun.log`.
2. **Боевой контур бэктестов + FreqUI (`freqtrade-freqai`)**:
   - URL (FreqUI Backtesting): `https://freqtest.ksz332.xyz` -> `127.0.0.1:8090 -> 8080` (`mem_limit: 10g`)
   - Режим `webserver` (`/root/freqtrade-ai/config_webserver.json`), смонтированы все 25 папок `strategies*` и все папки моделей `freqai_models*` (`XGBoostMultiMACross`, `XGBoostRegressorMACross`, `XGBoostRegressorMultiTarget` и др.).
   - Все скрипты и раннеры запускают тесты именно в этом сервисе (`docker compose run --rm freqtrade-freqai backtesting ...` / `docker exec -it freqtrade-freqai ...`).
   - В `config_webserver.json` не включать `recursive_strategy_search: true` (из-за верхнеуровневых скриптов в `strategies/_offline/`).
3. **Защита периметра и реквизиты входа**:
   - Файрвол `ufw` активен (`default deny incoming`): открыты только `22/tcp`, `80/tcp`, `443/tcp`, `1080/tcp`, `1081/tcp`, `1081/udp`. Соседние сервисы `gost.service` (`:1080`, `:1081`) и сайт `via1.ksz332.xyz` не затрагивать.
   - В Nginx включены HTTP/2, HSTS, `ssl_reject_handshake on` по голому IP, блокировка скрытых файлов `/.*` и `limit_req` (`6r/m`) на `/api/v1/token/login`; в `fail2ban` активен фильтр `freqtrade-auth`.
   - Авторизация в FreqUI — **нативная** (`username: freqtrader`). Полные реквизиты хранятся в защищённом файле `/root/freqtrade-ai/FREQTRADE_ACCESS.md` (`chmod 600`, исключён из Git).

---

## 2. Лаборатории, данные и GitHub-синхронизация

- **Python 3.12 (`uv`)**: `/root/analytics_venv` (`source /root/analytics_venv/bin/activate`) — **Target Lab** (`analytics/target_lab/`), **Feature Lab** (`analytics/feature_lab/`), **Inversion Lab** (`analytics/inversion_lab/`), индекс 4 277 `.md`-заметок: `RESEARCH_MD_INDEX.md`.
- **Данные Binance Futures (`perp`)**: `data/binance/futures/` (`.feather`, 33 пары из `pairs_33_perp_2021_2022.json`, `1h`/`2h`/`4h`/`1d` + `mark` + `funding_rate`).
- **Публикация zip-результатов оркестраторов в FreqUI**: `python3 scripts/publish_to_frequi.py --root /root/freqtrade-ai/backtest_results --notes "..." <zip>`.
- **Автосинхронизация в GitHub** (`zkseverest/freqtrade-core` и `zkseverest/freqtrade-archive-2026`): таймер `freqtrade-git-sync.timer` каждые 6 ч (`systemctl start freqtrade-git-sync.service`).

## 3. Обязательные правила

- Всегда общайся и рассуждай на **русском языке**.
- Проверяй актуальные стабильные версии Freqtrade/Docker/Python через **Context7** / официальную документацию.
- Никогда не записывай пароли, токены и ключи из `FREQTRADE_ACCESS.md` и `config_*.json` в код, `.md`-документы или Git.
