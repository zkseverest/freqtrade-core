"""
Группа grid_area: метрики области стоимости Grid — сдвиг POC за окно области (со знаком и по модулю), ширина области в ATR, концентрация объёма у POC, доля объёма
крайних четвертей области, наклон объёма (фабрика Grid_1h4h_P6, решение пользователя 27.10 ≈ 13:10 UTC; без обучения).

Формулы — `analytics/signals/grid_area.py` (единая точка истины; = метрики `p4_table` стенда частей 4–6, паритет |Δ| ≤ 1e-9 — `analytics/runs/grid_range/gd_c5.py`).
ТФ определяется по шагу индекса df; пресеты ядра опор линии по ТФ: 1h — f1a (F1а-фин) и gw8 (GW8-фин), 2h — k1 (К1 / № 1), 4h — b4h (F4б-обе / GW8-обе); окно области у всех —
100 часов (100 / 50 / 25 баров). Имена — ga_<пресет>_<метрика>: poc_drift, poc_drift_abs, va_w, vol_conc, vol_slope, vol_edge. Только закрытые бары (профиль — по предыдущим барам),
без shift(−N). Нет объёма или ТФ вне 1h / 2h / 4h → группа тихо пуста. Ядро Grid — версия `_tf` (ВПС2); запускать там же, где стенд.
"""
import numpy as np
import pandas as pd

GROUP = "grid_area"


def _tf_of(df: pd.DataFrame) -> str:
    """ТФ по медианному шагу индекса (1h / 2h / 4h), иначе пусто."""
    idx = df.index if isinstance(df.index, pd.DatetimeIndex) else pd.DatetimeIndex(pd.to_datetime(df["date"], utc=True))
    if len(idx) < 3:
        return ""
    step = pd.Series(idx).diff().median()
    hours = step / pd.Timedelta(hours=1) if pd.notna(step) else np.nan
    return {1.0: "1h", 2.0: "2h", 4.0: "4h"}.get(float(hours), "")


def build(df: pd.DataFrame) -> pd.DataFrame:
    """Метрики области по пресетам ТФ df: колонки ga_<пресет>_<метрика>."""
    out = pd.DataFrame(index=df.index)
    if "volume" not in df.columns:
        return out
    tf = _tf_of(df)
    if not tf:
        return out
    try:
        from analytics.signals import grid_area as ga
    except ImportError:                                  # запуск из analytics/ (python -m feature_lab.cli) без корня проекта в sys.path
        from signals import grid_area as ga
    for preset in ga.TF_PRESETS[tf]:
        m = ga.area_metrics(df, tf, preset)
        for c in ga.METRICS:
            out[f"ga_{preset}_{c}"] = m[c].values
    return out
