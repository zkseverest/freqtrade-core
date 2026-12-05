"""
Группа ichimoku_ext: ПРОИЗВОДНЫЕ признаки Ишимоку (расширение fl_ichimoku по образцу
prediction_proxy — агрегация сырых сигналов в композитные скоры + динамика + перцентили).

Четыре семейства (все lookahead-safe, окна калиброваны под 4h):

1. КОМПОЗИТНЫЙ СКОР (стиль prediction_proxy): три компоненты сетапа в {−1,0,+1}
   (цена vs облако / TK / Chikou) → score = mean ∈ [−1,+1]; score=±1 ⟺ полный гейт.
   Rolling-агрегаты по окнам [6,18,42] баров (24ч / 72ч=жизнь сделки / 7д):
   consensus (куда смотрит сетап в среднем), uncertainty (std = смена режима),
   flip_rate (частота смены знака = пила).

2. ЗРЕЛОСТЬ СОСТОЯНИЯ (мотив — батч №3 журнала IchimokuFreqAI_4h_ETH: деньги в ЗРЕЛЫХ
   состояниях, onset = whipsaw): state_age (log-возраст активного полного гейта),
   bars_since_cloud_cross / bars_since_tk_cross (log-давность последнего пересечения).

3. ДИНАМИКА ЛИНИЙ: наклоны Tenkan/Kijun, изменение толщины облака (ATR-норм).

4. ФОРВАРДНОЕ ОБЛАКО (уникальное свойство Ишимоку, БЕЗ lookahead: облако, которое будет
   действовать через 26 баров, вычислимо УЖЕ СЕЙЧАС из текущих Tenkan/Kijun/52-mid):
   future_twist (направление будущего облака), price_vs_future_cloud_top/bot,
   future_thickness (тонкое будущее облако = лёгкий пробой).

+ перцентили геометрии (толщина облака и |дистанция до Kijun| в ранге 200 баров).
"""
import numpy as np
import pandas as pd

GROUP = "ichimoku_ext"

WINDOWS = [6, 18, 42]  # 24ч / 72ч (= жизнь сделки te72) / 7д — калибровка под 4h


def _midpoint(high: pd.Series, low: pd.Series, window: int) -> pd.Series:
    """Mid rolling high/low — основа линий Ichimoku (как в fl_ichimoku)."""
    return (high.rolling(window).max() + low.rolling(window).min()) / 2.0


def _bars_since(event: pd.Series) -> pd.Series:
    """Число баров с последнего True в event (на баре события = 0)."""
    grp = event.cumsum()
    return event.groupby(grp).cumcount().astype(float)


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    if df.empty:
        return out

    c, h, l = df["close"], df["high"], df["low"]
    atr14 = (h - l).rolling(14).mean().replace(0, np.nan)

    tenkan = _midpoint(h, l, 9)
    kijun = _midpoint(h, l, 26)
    senkou_a_calc = (tenkan + kijun) / 2.0
    senkou_b_calc = _midpoint(h, l, 52)
    cloud_top = pd.concat([senkou_a_calc.shift(26), senkou_b_calc.shift(26)], axis=1).max(axis=1)
    cloud_bot = pd.concat([senkou_a_calc.shift(26), senkou_b_calc.shift(26)], axis=1).min(axis=1)
    thickness = (cloud_top - cloud_bot) / atr14

    # ── 1. Композитный скор сетапа ──
    cloud_sig = pd.Series(
        np.select([c > cloud_top, c < cloud_bot], [1.0, -1.0], default=0.0), index=df.index
    )
    tk_sig = pd.Series(np.sign(tenkan - kijun), index=df.index)
    chikou_sig = pd.Series(np.sign(c - c.shift(26)), index=df.index)
    score = (cloud_sig + tk_sig + chikou_sig) / 3.0

    for w in WINDOWS:
        out[f"ichi_consensus_{w}"] = score.rolling(w).mean()
        out[f"ichi_uncertainty_{w}"] = score.rolling(w).std()
        flips = (np.sign(score).diff().abs() > 0).astype(float)
        out[f"ichi_flip_rate_{w}"] = flips.rolling(w).mean()

    # ── 2. Зрелость состояния ──
    active = score.abs() >= 1.0  # полный гейт (любая сторона)
    blk = (active != active.shift()).cumsum()
    age = active.groupby(blk).cumcount() + 1
    out["state_age"] = np.where(active, np.log1p(age), 0.0)

    cloud_cross = cloud_sig != cloud_sig.shift()
    tk_cross = tk_sig != tk_sig.shift()
    out["bars_since_cloud_cross"] = np.log1p(_bars_since(cloud_cross))
    out["bars_since_tk_cross"] = np.log1p(_bars_since(tk_cross))

    # ── 3. Динамика линий ──
    out["tenkan_slope_3"] = (tenkan - tenkan.shift(3)) / atr14
    out["kijun_slope_6"] = (kijun - kijun.shift(6)) / atr14
    out["thickness_change_12"] = thickness - thickness.shift(12)

    # ── 4. Форвардное облако (известно сейчас, действует через 26 баров) ──
    fut_top = pd.concat([senkou_a_calc, senkou_b_calc], axis=1).max(axis=1)
    fut_bot = pd.concat([senkou_a_calc, senkou_b_calc], axis=1).min(axis=1)
    out["future_twist"] = (senkou_a_calc - senkou_b_calc) / atr14
    out["price_vs_future_top"] = (c - fut_top) / atr14
    out["price_vs_future_bot"] = (c - fut_bot) / atr14
    out["future_thickness"] = (fut_top - fut_bot) / atr14

    # ── Перцентили геометрии ──
    out["thickness_pct_200"] = thickness.rolling(200).rank(pct=True)
    out["kijun_dist_pct_200"] = ((c - kijun).abs() / atr14).rolling(200).rank(pct=True)

    return out.replace([np.inf, -np.inf], np.nan)
