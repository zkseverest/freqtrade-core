"""
Группа smart_money: Fair Value Gaps / Order Blocks / Market Structure / Equal Highs-Lows.

Smart Money Concepts (SMC) — моделирование поведения институциональных игроков:
  - FVG (Fair Value Gap): разрывы дисбаланса между свечами
  - Order Block (OB): зоны накопления институциональных ордеров
  - BOS (Break of Structure): пробой структуры / смена характера
  - EQH/EQL (Equal Highs/Lows): кластеры ликвидности (скопление стопов)

Lookahead-безопасность:
  - FVG: вычисляется на закрытом баре i через h[i-2] — causal
  - OB: OB-бар = shift(1) перед импульсом — causal
  - BOS: swing_high/low через rolling.max().shift(1) — causal
  - EQH/EQL: rolling lookback только на прошлых барах — causal
"""
import numpy as np
import pandas as pd

GROUP = "smart_money"

# ── Константы ────────────────────────────────────────────────────────────────
_FVG_LOOK_BACK: int = 50       # окно поиска ближайшего FVG
_OB_LOOK_BACK: int = 50        # окно поиска Order Blocks
_MIN_IMPULSE_ATR: float = 0.8  # порог тела импульсной свечи в ATR для OB
_EQ_TOL: float = 0.0025        # допуск для «равных» хаёв/лоёв (0.25% от цены)
_DIST_CLIP: float = 20.0       # клип ATR-нормированных дистанций


# ── Вспомогательные функции ──────────────────────────────────────────────────

def _bars_since(flag: pd.Series) -> pd.Series:
    """Количество баров с последнего True в flag (0 = текущий бар, NaN = ещё не было)."""
    idx = np.arange(len(flag))
    flag_arr = flag.fillna(False).astype(bool).values
    last_true = np.where(flag_arr, idx.astype(float), np.nan)
    last_true_filled = pd.Series(last_true, index=flag.index).ffill().values
    result = (idx - last_true_filled).astype(float)
    result[np.isnan(last_true_filled)] = np.nan
    return pd.Series(result, index=flag.index)


# ── FVG ──────────────────────────────────────────────────────────────────────

def _add_fvg(
    out: pd.DataFrame,
    h: pd.Series, l: pd.Series, c: pd.Series,
    atr: pd.Series,
) -> None:
    """
    Fair Value Gap — ценовой дисбаланс между тремя свечами.

    Бычий FVG: low[i] > high[i-2]  → gap = [high[i-2], low[i]]  (зона поддержки)
    Медвежий FVG: high[i] < low[i-2] → gap = [high[i], low[i-2]] (зона сопротивления)
    """
    # Размер gap на баре i (нормирован ATR)
    bull_gap = (l - h.shift(2)).clip(lower=0.0)
    bear_gap = (l.shift(2) - h).clip(lower=0.0)

    out["fvg_bull_size"] = (bull_gap / atr).fillna(0.0)
    out["fvg_bear_size"] = (bear_gap / atr).fillna(0.0)

    # Насыщенность рынка дисбалансами за N баров
    bull_flag = (bull_gap > 0).astype(float)
    bear_flag = (bear_gap > 0).astype(float)
    for w in [10, 30, _FVG_LOOK_BACK]:
        out[f"fvg_bull_count_{w}"] = bull_flag.rolling(w, min_periods=1).sum()
        out[f"fvg_bear_count_{w}"] = bear_flag.rolling(w, min_periods=1).sum()

    # Ближайший незакрытый FVG: rolling max/min уровней в окне
    # Бычий FVG: верхняя граница gap = low[i] — ближайшая поддержка снизу
    bull_fvg_top = l.where(bull_gap > 0)  # NaN где FVG нет
    bear_fvg_bot = h.where(bear_gap > 0)  # нижняя граница bear gap = high[i]

    bull_support = bull_fvg_top.rolling(_FVG_LOOK_BACK, min_periods=1).max()
    bear_resist = bear_fvg_bot.rolling(_FVG_LOOK_BACK, min_periods=1).min()

    # Знак: положительный = FVG ниже цены (поддержка), отрицательный = выше (уже заполнен снизу)
    out["fvg_bull_support_dist"] = ((c - bull_support) / atr).clip(
        -_DIST_CLIP, _DIST_CLIP
    )
    # Знак: положительный = FVG выше цены (сопротивление), отрицательный = ниже (пройден)
    out["fvg_bear_resist_dist"] = ((bear_resist - c) / atr).clip(
        -_DIST_CLIP, _DIST_CLIP
    )


# ── Order Blocks ─────────────────────────────────────────────────────────────

def _add_order_blocks(
    out: pd.DataFrame,
    h: pd.Series, l: pd.Series, c: pd.Series, o: pd.Series,
    atr: pd.Series,
) -> None:
    """
    Order Block — последняя свеча противоположного цвета перед импульсом.

    Бычий OB: последняя медвежья свеча (c<o) перед бычьим импульсом (body > k*ATR).
    Медвежий OB: последняя бычья свеча (c>o) перед медвежьим импульсом.
    """
    body = c - o

    bull_impulse = (body > _MIN_IMPULSE_ATR * atr).fillna(False)
    bear_impulse = ((o - c) > _MIN_IMPULSE_ATR * atr).fillna(False)

    # OB находится на баре i-1 — предыдущий бар противоположного цвета
    ob_bull = bull_impulse & (c.shift(1) < o.shift(1))
    ob_bear = bear_impulse & (c.shift(1) > o.shift(1))

    # Midpoint OB-бара (уровень поддержки / сопротивления)
    ob_bull_mid = ((h.shift(1) + l.shift(1)) / 2).where(ob_bull)
    ob_bear_mid = ((h.shift(1) + l.shift(1)) / 2).where(ob_bear)

    # Rolling max/min: ближайший OB снизу (бычий) и сверху (медвежий)
    ob_bull_support = ob_bull_mid.rolling(_OB_LOOK_BACK, min_periods=1).max()
    ob_bear_resist = ob_bear_mid.rolling(_OB_LOOK_BACK, min_periods=1).min()

    # Если OB не найден в окне — sentinel _DIST_CLIP (нет поддержки/сопротивления видимой)
    out["ob_bull_dist"] = (
        ((c - ob_bull_support) / atr).clip(-_DIST_CLIP, _DIST_CLIP).fillna(_DIST_CLIP)
    )
    out["ob_bear_dist"] = (
        ((ob_bear_resist - c) / atr).clip(-_DIST_CLIP, _DIST_CLIP).fillna(_DIST_CLIP)
    )

    # Цена в зоне OB (в пределах 0.5 ATR от midpoint)
    out["in_ob_bull"] = (out["ob_bull_dist"].abs() <= 0.5).astype(float)
    out["in_ob_bear"] = (out["ob_bear_dist"].abs() <= 0.5).astype(float)

    # Возраст последнего OB (в барах)
    out["ob_bull_age"] = _bars_since(ob_bull).clip(0, _OB_LOOK_BACK)
    out["ob_bear_age"] = _bars_since(ob_bear).clip(0, _OB_LOOK_BACK)


# ── Market Structure ──────────────────────────────────────────────────────────

def _add_market_structure(
    out: pd.DataFrame,
    h: pd.Series, l: pd.Series, c: pd.Series,
    atr: pd.Series,
) -> None:
    """
    Break of Structure (BOS) — пробой рыночной структуры.

    BOS бычий: close > rolling_max(high, sw) за прошлое окно → продолжение роста.
    BOS медвежий: close < rolling_min(low, sw) → продолжение падения.
    CHoCH (Change of Character) = первый BOS в противоположную сторону.
    """
    for sw in [10, 20]:
        # Структурные уровни: max/min окна, сдвинутого на 1 (lookahead-safe)
        swing_high = h.rolling(sw).max().shift(1)
        swing_low = l.rolling(sw).min().shift(1)

        bos_bull = (c > swing_high).fillna(False).astype(float)
        bos_bear = (c < swing_low).fillna(False).astype(float)

        out[f"bos_bull_{sw}"] = bos_bull
        out[f"bos_bear_{sw}"] = bos_bear

        # ATR-нормированные дистанции до уровней структуры
        out[f"bos_high_dist_{sw}"] = ((c - swing_high) / atr).clip(
            -_DIST_CLIP, _DIST_CLIP
        )
        out[f"bos_low_dist_{sw}"] = ((c - swing_low) / atr).clip(
            -_DIST_CLIP, _DIST_CLIP
        )

    # Направление текущей структуры: +1 бычья, -1 медвежья (forward-fill последнего BOS)
    bos_bull_20 = (c > h.rolling(20).max().shift(1)).fillna(False)
    bos_bear_20 = (c < l.rolling(20).min().shift(1)).fillna(False)
    bos_event = pd.Series(
        np.where(bos_bull_20, 1.0, np.where(bos_bear_20, -1.0, np.nan)),
        index=c.index,
    )
    out["structure_dir"] = bos_event.ffill().fillna(0.0)

    # CHoCH: смена структуры — бычий BOS после медвежьего периода и наоборот
    prev_dir = out["structure_dir"].shift(1)
    out["choch_bull"] = (bos_bull_20 & (prev_dir < 0)).astype(float)
    out["choch_bear"] = (bos_bear_20 & (prev_dir > 0)).astype(float)


# ── Equal Highs / Equal Lows ──────────────────────────────────────────────────

def _add_liquidity(
    out: pd.DataFrame,
    h: pd.Series, l: pd.Series, c: pd.Series,
    atr: pd.Series,
) -> None:
    """
    Equal Highs (EQH) / Equal Lows (EQL) — зоны ликвидности.

    Несколько хаёв/лоёв на близких ценовых уровнях = скопление стоп-ордеров ретейла.
    Институционалы выносят эту ликвидность перед разворотом.

    eqh_count: сколько хаёв в окне близко к rolling_max (= кластер сопротивления/ликвидности).
    eql_count: аналог для лоёв.
    """
    for w in [20, 50]:
        roll_max = h.rolling(w, min_periods=5).max()
        roll_min = l.rolling(w, min_periods=5).min()

        # Кол-во баров в окне, где h ≈ rolling_max (равные хаи)
        out[f"eqh_count_{w}"] = h.rolling(w, min_periods=5).apply(
            lambda x: float(np.sum(np.abs(x - x.max()) <= x.mean() * _EQ_TOL)),
            raw=True,
        )
        # Кол-во баров где l ≈ rolling_min (равные лои)
        out[f"eql_count_{w}"] = l.rolling(w, min_periods=5).apply(
            lambda x: float(np.sum(np.abs(x - x.min()) <= x.mean() * _EQ_TOL)),
            raw=True,
        )

        # ATR-нормированное расстояние до кластера ликвидности
        out[f"eqh_dist_{w}"] = ((roll_max - c) / atr).clip(0.0, _DIST_CLIP)
        out[f"eql_dist_{w}"] = ((c - roll_min) / atr).clip(0.0, _DIST_CLIP)


# ── Публичный интерфейс ───────────────────────────────────────────────────────

def build(df: pd.DataFrame) -> pd.DataFrame:
    """Строит все SMC-признаки. Ожидает колонки: open, high, low, close."""
    if df.empty:
        return df

    out = pd.DataFrame(index=df.index)
    h, l, c, o = df["high"], df["low"], df["close"], df["open"]

    # ATR как нормировщик (14-барный True Range)
    atr = (h - l).rolling(14, min_periods=5).mean().replace(0, np.nan)

    _add_fvg(out, h, l, c, atr)
    _add_order_blocks(out, h, l, c, o, atr)
    _add_market_structure(out, h, l, c, atr)
    _add_liquidity(out, h, l, c, atr)

    return out
