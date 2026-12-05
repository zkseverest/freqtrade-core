"""
Grid 1h / 4h, часть 5, блок H (бриф §2.3): признаки правила шорта 4h из деревьев c·11 — единая точка истины для стенда `gc_stand.py` (ключ `h_short`) и движка
`strategies_gs/GridRangeP5.py` (тот же ключ). Формулы — как в Feature Lab (паритет с кэшем `ml_ws` проверяется скриптом `gc_hparity.py`):
  vhf28   — `grid_geometry.build`: колонка vhf28 таблицы ядра Grid (`grid_labels._context` → `grid_range.build_indicators` с параметрами ядра G);
  htf_age — `mr_geometry.build`: tanh(число баров с последней смены дневного тренда EMA20 / EMA50 по закрытым дням / (30 × баров в дне)); NaN, пока тренда нет.
Значения бара t — по закрытию бара t (дневной тренд — по закрытым дням, `mr_core.daily_trend`).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from analytics.signals import grid_labels as gl
from analytics.signals import mr_core as mc


def features(df: pd.DataFrame, tf: Optional[str] = None) -> pd.DataFrame:
    """vhf28 и htf_age на строках df (индекс результата = индекс df; df — с DatetimeIndex или колонкой date)."""
    d, ind, tf_ = gl._context(df, tf)
    st = mc.daily_trend(d, tf_)["htf_state"]
    chg = (st != st.shift(1)).cumsum()
    age_bars = st.groupby(chg).cumcount().astype(float)
    htf_age = np.tanh(age_bars / (30.0 * mc.bars_per_day(tf_))).where(st.notna())
    return pd.DataFrame({"vhf28": ind["vhf28"].values.astype(float), "htf_age": htf_age.values.astype(float)}, index=df.index)


def short_mask(feats: pd.DataFrame, spec: str) -> np.ndarray:
    """Маска «шорт разрешён» по спецификации «имя:мин:макс+…» (имена vhf28 / htf_age; пусто — без границы; NaN — нет)."""
    ok = np.ones(len(feats), dtype=bool)
    with np.errstate(invalid="ignore"):
        for atom in [x for x in spec.split("+") if x]:
            name, mn, mx = (atom.split(":") + ["", ""])[:3]
            arr = feats[name].values.astype(float)
            c = np.isfinite(arr)
            if mn != "":
                c &= arr >= float(mn)
            if mx != "":
                c &= arr <= float(mx)
            ok &= c
    return ok
