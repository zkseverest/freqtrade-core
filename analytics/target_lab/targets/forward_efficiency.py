"""
Таргет: Forward Path Efficiency — «гладкость» будущего хода на горизонте H.

Гипотеза: предсказуемо НЕ направление (мы доказали IC≈0), а КАЧЕСТВО/амплитуда хода.
efficiency = |нетто-ход| / |пройденный путь| ∈ [0, 1]:
  ≈1 → прямое, гладкое движение (хороший risk-adjusted трейд в ЛЮБУЮ сторону)
  ≈0 → пила, рынок ходил туда-сюда (плохой трейд независимо от направления)

Назначение (НЕ гейт направления):
  - сайзинг позиции: stake ∝ predicted efficiency (conviction)
  - дистанция выхода: высокая efficiency → шире TP/трейл; низкая → быстрый фикс

⚠️ ВАЖНО про «псевдо-классификатор» (см. пояснение в чате):
Это ИСТИННО непрерывный таргет — efficiency ∈ (0,1) с гладким унимодальным
распределением, БЕЗ точечной массы и БЕЗ дисбаланса классов. В отличие от
TP/SL first-hit ({-1,0,+1} с спайком в 0), здесь регрессор оценивает условное
матожидание непрерывной величины — задача, для которой регрессор и предназначен.
Кроме того, efficiency используется как непрерывный множитель (сайзинг/выход),
а НЕ порогуется в класс → классификации нет нигде.

⚠️ reference_feature — past-only. Lookahead отсутствует.
"""
import numpy as np
import pandas as pd

TARGET_TYPE  = "regression"
HORIZON_TYPE = "fixed"


def compute(
    df: pd.DataFrame,
    horizon: int = 24,
    min_path: float = 1e-6,
    **kwargs,
) -> pd.Series:
    """
    Эффективность будущего хода на барах t+1..t+horizon.

    net  = |close[t+horizon] / close[t] − 1|        (нетто-перемещение)
    path = Σ |ret[t+1 .. t+horizon]|                  (суммарный путь)
    efficiency = net / path ∈ [0, 1]

    Направление-агностичный (модуль): измеряет только «прямоту» хода.
    Последние horizon баров невалидны (нет будущего).
    """
    ret = df["close"].pct_change()
    # нетто-ход за окно: close[t+H]/close[t] − 1
    net = (df["close"].shift(-horizon) / df["close"] - 1.0).abs()
    # путь: сумма |ret| по t+1..t+H  (rolling(H).sum в точке t+H, сдвиг к t)
    path = ret.abs().rolling(horizon).sum().shift(-horizon)
    eff = net / path.where(path >= min_path)
    eff = eff.clip(0.0, 1.0)
    eff.iloc[-horizon:] = np.nan
    return eff.rename(f"fwd_eff_h{horizon}")


def reference_feature(
    df: pd.DataFrame,
    horizon: int = 24,
    min_path: float = 1e-6,
    **kwargs,
) -> pd.Series:
    """
    Past-only аналог: эффективность ПРЕДЫДУЩЕГО хода за horizon баров.
    Гипотеза: режим «гладкого» рынка автокоррелирован → прошлая efficiency
    положительно связана с будущей.

    ⚠️ Только прошлые/текущие данные: close[t]/close[t−H], rolling по закрытым барам.
    """
    ret = df["close"].pct_change()
    net = (df["close"] / df["close"].shift(horizon) - 1.0).abs()
    path = ret.abs().rolling(horizon).sum()
    eff = net / path.where(path >= min_path)
    return eff.clip(0.0, 1.0).rename(f"past_eff_h{horizon}")
