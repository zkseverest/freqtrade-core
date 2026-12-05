"""
Группа inter_pair_indices: фичи на основе агрегированных индексов корзин криптопар.

СТАТУС: реализована 27.10.2026 (фабрика Grid_1h4h_P6, блок C2, бриф `agent/factory/briefs/Grid_1h4h_P6_2026-10.md` §2.3); до этого — заглушка (май 2026).
Выбран Variant C из плана ниже: внешний процесс `analytics/feature_lab/build_indices.py` пишет feather индексов (каталог `user-data-ai/data/indices/`),
`feature_lab/cli.py` подмешивает колонки ix_* по ключу конфига `pair_indices` (каталог), группа отдаёт их как есть (без нормировок — описание, не обучение).
Формулы и окна — `analytics/signals/grid_ix.py` (единая точка истины; окна в часах — одно имя = одна формула на любом ТФ, #43).
Префикс ix_: источники maj / btc / eth / top10 / alt × (ret, dd, sig_rank, flat50_03, sig_rank_d, gk_30 (btc / eth), atrp_rank_365, ema_slope, trend_age, accel_24,
vhf_28); структура рынка (breadth_ema50 / 200, breadth_up24, breadth_flat, disp_24, corr_50, fund_mean / fund_disp); пара против MAJ (rel_24 / 100, beta_100, corr_100,
resid_z_100, rs_rank_24, rel_d24, beta_d100). Нет колонок ix_ в df (ключ не задан / feather не найден) → группа тихо пуста.

Исходный план (май 2026, сохранён):
Группа создана как точка интеграции для будущих индексов.
Сами индексы (alt-breadth, CVX, alt-equal-weighted, correlation index) будут
реализованы отдельно — через cached singleton или внешний процесс с feather-кэшем.

Архитектура (выбор реализации обсуждается):
- Variant A: runtime в strategy.populate_indicators → дорого на 31+ парах
- Variant B: cached singleton (рекомендован для первой итерации)
- Variant C: внешний процесс пишет user_data/data/indices/*.feather

Планируемые фичи (приоритет 1):
- alt_breadth_50        % альтов выше своей EMA50
- alt_index_ret_1       1h возврат корзины (контекст)
- alt_index_ret_24      24h движение корзины (режим)
- rel_strength_24       (pair_ret - index_ret) / index_vol
- cvx_realized          средний realized_vol_30 по корзине (крипто-VIX)
- correlation_index     средняя попарная корреляция за 50 баров

Планируемые фичи (приоритет 2):
- momentum_dispersion   std(returns) across pairs
- up_down_volume_ratio  институциональное давление по корзине
- breadth_divergence    пара растёт vs breadth не подтверждает

Источник данных:
- Backtest: чтение feather файлов всех компонентов корзины
- Live: либо informative_pairs + DataProvider, либо pre-computed feather

Lookahead-safe: индексы агрегируют ТЕКУЩИЕ (закрытые) бары компонентов.
Никаких shift(-N), никаких HTF без shift(+1).
"""
import pandas as pd

GROUP = "inter_pair_indices"


def build(df: pd.DataFrame) -> pd.DataFrame:
    """Колонки ix_* (подмешаны `cli._mix_pair_indices`, без уровней ix_lvl_*) — как есть; нет колонок — пустой DataFrame с индексом df."""
    cols = [c for c in df.columns if c.startswith("ix_") and not c.startswith("ix_lvl_")]
    if not cols:
        return pd.DataFrame(index=df.index)
    return df[cols].astype(float).copy()
