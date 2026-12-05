# Freqtrade / FreqAI — Основной репозиторий (freqtrade-core)

Актуальное рабочее ядро торговой и исследовательской системы Freqtrade 2026.11 (stable_freqaitorch + 4 патча) и лабораторий Target Lab / Feature Lab / Signals.

## Структура репозитория
- strategies*, freqai_models* — все актуальные стратегии, кастомные модели XGBoost и исследовательские журналы (.md).
- analytics/{target_lab,feature_lab,inversion_lab,signals,reports} — аналитические лаборатории.
- research/ и runs/ — исследовательские модули и сводные таблицы кампаний (Crypto Index, LTF Exit, Grid-Range v5, Extrema, MACross).
- configs/ — актуальные портфельные конфигурации (pairs/m2h, _best, macross*, sol, zec). Полный архив всех свипов (25 000+ JSON/CSV) вынесен в freqtrade-archive-2026.
- Dockerfile, docker-compose.yml, patch_*.py — сборка контейнеров freqtrade-dryrun и freqtrade-webserver.
- config_dryrun.example.json, config_webserver.example.json — обезличенные шаблоны боевых конфигов.
- RESEARCH_MD_INDEX.md — полный навигатор по исследовательским журналам и лабораториям.
