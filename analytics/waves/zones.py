"""
WaveZones: зоны разворота через ансамбль вариантов ZigZag (ТФ × порог × источник пивота).

Каждый вариант на каждом подтверждении пивота даёт состояния (counts.states_from_pivots) → проекции
завершения текущей волны. Проекция = уровень возможного разворота со стороной:
  support (+1)    — текущая волна идёт ВНИЗ (w2/w4 в импульсе вверх, w3/w5 в импульсе вниз) → ждём отскок вверх
  resistance (−1) — текущая волна идёт ВВЕРХ (w3/w5 вверх, w2/w4 вниз) → ждём отскок вниз
Уровни живут до следующего подтверждения того же варианта и пока не сработала инвалидация разметки.
Зона = кластер уровней от РАЗНЫХ вариантов в пределах полосы bw; голоса = число различных вариантов.
Все временные метки переводятся на сетку 1h; проекция становится известна с первого 1h-бара,
открывающегося не раньше ЗАКРЫТИЯ бара подтверждения на своём ТФ (без lookahead).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from analytics.waves.counts import states_from_pivots
from analytics.waves.data import prepare
from analytics.waves.zigzag import zigzag_atr

TF_HOURS = {"1h": 1, "4h": 4, "1d": 24}

# Вложенные наборы вариантов — ось исследования «сколько раскладок нужно для согласия»
VARIANT_SETS: dict[str, list[tuple[str, float, str]]] = {
    "V5": [("1h", 2.0, "hl"), ("1h", 3.5, "hl"), ("4h", 2.0, "hl"), ("4h", 3.5, "hl"), ("1d", 2.0, "hl")],
}
VARIANT_SETS["V7"] = VARIANT_SETS["V5"] + [("1h", 2.0, "close"), ("4h", 2.0, "close")]
VARIANT_SETS["V10"] = VARIANT_SETS["V7"] + [("1h", 5.0, "hl"), ("4h", 5.0, "hl"), ("1d", 3.5, "hl")]


@dataclass
class Level:
    """Один проецируемый уровень одного варианта."""

    variant: int
    price: float
    weight: float
    side: int        # +1 support / −1 resistance
    direction: int   # направление импульса разметки (для инвалидации)
    inval: float
    state: str


def side_of(name: str, direction: int) -> int:
    """Сторона зоны по состоянию и направлению импульса."""
    corrective = name in ("w2", "w4")
    return direction if corrective else -direction


def variant_events(pair: str, variants: list[tuple[str, float, str]], df1: pd.DataFrame,
                   cache: dict) -> list[tuple[int, int, list[Level]]]:
    """
    Поток событий (t1h, variant_id, уровни) по всем вариантам, отсортированный по t1h.
    cache: словарь {tf: подготовленный df} — чтобы не пересчитывать ресэмпл/ATR.
    """
    dates1 = df1["date"].to_numpy()
    events: list[tuple[int, int, list[Level]]] = []
    for vid, (tf, thr, src) in enumerate(variants):
        dft = cache.get(tf)
        if dft is None:
            dft = df1 if tf == "1h" else prepare(pair, tf)
            cache[tf] = dft
        piv = zigzag_atr(dft, thr, src)
        tf_dates = dft["date"].to_numpy()
        delta = np.timedelta64(TF_HOURS[tf], "h")
        prices = piv["price"].to_list()
        kinds = piv["kind"].to_list()
        conf = piv["conf_idx"].to_list()
        for j in range(len(piv)):
            known_at = tf_dates[conf[j]] + delta
            t1 = int(np.searchsorted(dates1, known_at))
            if t1 >= len(dates1):
                break
            sts = states_from_pivots(prices[max(0, j - 4): j + 1], kinds[max(0, j - 4): j + 1])
            levels = [Level(vid, lvl, s.score, side_of(s.name, s.direction), s.direction, s.inval, s.name)
                      for s in sts for lvl in s.proj]
            events.append((t1, vid, levels))
    events.sort(key=lambda e: e[0])
    return events


def cluster_levels(levels: list[Level], bw: float) -> list[dict]:
    """Жадная кластеризация уровней одной стороны по цене в пределах полосы bw."""
    if not levels:
        return []
    lv = sorted(levels, key=lambda x: x.price)
    clusters: list[list[Level]] = [[lv[0]]]
    for x in lv[1:]:
        if x.price - clusters[-1][-1].price <= bw:
            clusters[-1].append(x)
        else:
            clusters.append([x])
    out = []
    for c in clusters:
        variants = {x.variant for x in c}
        states: dict[str, int] = {}
        for x in c:
            states[x.state] = states.get(x.state, 0) + 1
        out.append(dict(lo=c[0].price, hi=c[-1].price, votes=len(variants), n_levels=len(c),
                        wsum=sum(x.weight for x in c), states=states))
    return out
