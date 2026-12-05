"""
Сетап «идёт W3»: W1 завершена, W2 откатила в диапазон W1 (r ∈ [R_MIN, R_MAX]), начало W1 не пересечено.
Торговый план: стоп за P0 (минус буфер), TP1 = P2 + 1.0×W1, TP2 = P2 + 1.618×W1, тайм-экзит.

Триггеры входа (все три считаются на каждый сетап, независимо друг от друга):
  zz  — подтверждение P2 самим ZigZag (вход по закрытию бара conf_idx)
  brk — первое закрытие выше P1 после подтверждения (классическое «W3 стартовала»), до инвалидации
  cdl — свечной триггер (поглощение / пин-бар) в зоне 0.5–0.786×W1 на КАЖДОМ откате после подтверждённого P1,
        без знания, чем откат закончится (агрессивный; ⚠️ первая версия отбирала только откаты, ставшие
        валидной W2 — утечка будущего, PF 1.4–1.8 был артефактом)

Симуляция: бары после входа; стоп и TP в одном баре → стоп (консервативно); комиссии+проскальзывание 0.15% round-trip.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

R_MIN, R_MAX = 0.382, 0.9
FEE_RT = 0.0015
STOP_BUF_ATR = 0.1
HOLD_BASE = {"1h": 24, "4h": 12, "1d": 6}
HOLD_CAP = {"1h": 240, "4h": 120, "1d": 60}


@dataclass
class Trade:
    """Результат симуляции одного плана."""

    exit_idx: int
    exit_price: float
    reason: str  # tp / sl / time


def simulate(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, direction: int,
             entry_idx: int, entry: float, stop: float, tp: float, max_hold: int) -> Trade | None:
    """Проход по барам после входа; возвращает None, если данных не хватило до любого исхода."""
    n = len(c)
    end = min(n - 1, entry_idx + max_hold)
    for t in range(entry_idx + 1, end + 1):
        if direction == 1:
            if l[t] <= stop:
                return Trade(t, stop, "sl")
            if h[t] >= tp:
                return Trade(t, tp, "tp")
        else:
            if h[t] >= stop:
                return Trade(t, stop, "sl")
            if l[t] <= tp:
                return Trade(t, tp, "tp")
    if end > entry_idx and end == entry_idx + max_hold:
        return Trade(end, c[end], "time")
    return None


def _is_bull_candle_trigger(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, t: int) -> bool:
    """Бычье поглощение (тело накрывает тело предыдущей медвежьей) или пин-бар (нижняя тень ≥2×тела, верхняя ≤0.5×тела)."""
    body = abs(c[t] - o[t])
    rng = h[t] - l[t]
    if rng <= 0:
        return False
    engulf = c[t] > o[t] and c[t-1] < o[t-1] and c[t] >= o[t-1] and o[t] <= c[t-1]
    lower = min(o[t], c[t]) - l[t]
    upper = h[t] - max(o[t], c[t])
    pin = body > 0 and lower >= 2 * body and upper <= 0.5 * body
    return bool(engulf or pin)


def wave3_events(df: pd.DataFrame, piv: pd.DataFrame, tf: str) -> pd.DataFrame:
    """
    Все сетапы W3 (лонг и шорт) по пивотам одного варианта ZigZag + исходы трёх триггеров.
    Возвращает по одной строке на (сетап × триггер) с планом, исходами TP1 и TP2 и признаками геометрии.
    """
    o, h, l, c = (df[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    atr = df["atr"].to_numpy(float)
    dates = df["date"].to_numpy()
    n = len(c)
    P = piv.reset_index(drop=True)
    rows: list[dict] = []
    for i in range(2, len(P)):
        k0, k1, k2 = P.kind[i-2], P.kind[i-1], P.kind[i]
        if not (k0 == k2 and k1 == -k0):
            continue
        d = 1 if k2 == -1 else -1  # последний пивот low → импульс вверх
        P0, P1, P2 = P.price[i-2], P.price[i-1], P.price[i]
        i0, i1, i2, conf = int(P.idx[i-2]), int(P.idx[i-1]), int(P.idx[i]), int(P.conf_idx[i])
        len1 = (P1 - P0) * d
        if len1 <= 0:
            continue
        r = (P1 - P2) * d / len1
        if not (R_MIN <= r <= R_MAX):
            continue
        if conf >= n - 2:
            continue
        a_conf = atr[conf]
        if not np.isfinite(a_conf) or a_conf <= 0:
            continue
        stop = P0 - d * STOP_BUF_ATR * a_conf
        tp1 = P2 + d * 1.0 * len1
        tp2 = P2 + d * 1.618 * len1
        dur = conf - i0
        max_hold = int(min(HOLD_CAP[tf], max(HOLD_BASE[tf], 3 * dur)))
        base = dict(dir=d, P0=P0, P1=P1, P2=P2, i0=i0, i1=i1, i2=i2, conf=conf, r=r,
                    len1_atr=len1 / a_conf, dur1=i1 - i0, dur2=i2 - i1, lag_conf=conf - i2,
                    stop=stop, tp1=tp1, tp2=tp2, max_hold=max_hold)

        # Триггер zz — вход по закрытию бара подтверждения
        entries = [("zz", conf, c[conf])]
        # Триггер brk — первое закрытие за P1 после подтверждения, до инвалидации (P0) и в пределах max_hold
        for t in range(conf + 1, min(n - 1, conf + max_hold)):
            if (l[t] <= stop if d == 1 else h[t] >= stop):
                break
            if (c[t] > P1 if d == 1 else c[t] < P1):
                entries.append(("brk", t, c[t]))
                break
        for e in entries:
            trig, t_in, px = e[0], e[1], e[2]
            tp1_e, tp2_e = (e[3], e[4]) if len(e) > 3 else (tp1, tp2)
            risk = (px - stop) * d
            if risk <= 0:
                continue
            row = dict(base, trigger=trig, entry_idx=t_in, entry=px, entry_date=dates[t_in],
                       risk_atr=risk / a_conf, rr1=(tp1_e - px) * d / risk, rr2=(tp2_e - px) * d / risk)
            for name, tp in (("tp1", tp1_e), ("tp2", tp2_e)):
                if (tp - px) * d <= 0:
                    row[f"{name}_pnl"] = np.nan
                    row[f"{name}_reason"] = "skip"
                    continue
                tr = simulate(o, h, l, c, d, t_in, px, stop, tp, max_hold)
                if tr is None:
                    row[f"{name}_pnl"] = np.nan
                    row[f"{name}_reason"] = "na"
                    continue
                pnl = (tr.exit_price - px) * d / px - FEE_RT
                row[f"{name}_pnl"] = pnl
                row[f"{name}_reason"] = tr.reason
                row[f"{name}_bars"] = tr.exit_idx - t_in
            rows.append(row)

    # Триггер cdl — на КАЖДОМ откате после подтверждённого P1, без знания, чем откат закончится
    # (окно: от подтверждения P1 до подтверждения следующего пивота или конца данных; один вход на откат)
    for i in range(1, len(P)):
        k0, k1 = P.kind[i-1], P.kind[i]
        if k1 != -k0:
            continue
        d = 1 if k1 == 1 else -1  # P1 high → импульс вверх, откат вниз
        P0, P1 = P.price[i-1], P.price[i]
        i0, i1, conf1 = int(P.idx[i-1]), int(P.idx[i]), int(P.conf_idx[i])
        len1 = (P1 - P0) * d
        if len1 <= 0:
            continue
        t_end = int(P.conf_idx[i+1]) if i + 1 < len(P) else n - 1
        for t in range(conf1 + 1, min(t_end, n - 2)):
            run_ext = l[i1+1:t+1].min() if d == 1 else h[i1+1:t+1].max()
            if (run_ext <= P0 if d == 1 else run_ext >= P0):
                break  # начало W1 пробито — разметка инвалидирована
            r_run = (P1 - run_ext) * d / len1
            if not (0.5 <= r_run <= 0.786):
                continue
            ok = _is_bull_candle_trigger(o, h, l, c, t) if d == 1 else _is_bull_candle_trigger(-o, -l, -h, -c, t)
            if not ok:
                continue
            a_t = atr[t]
            if not np.isfinite(a_t) or a_t <= 0:
                break
            stop = P0 - d * STOP_BUF_ATR * a_t
            px = c[t]
            risk = (px - stop) * d
            if risk <= 0:
                break
            tp1_c = run_ext + d * 1.0 * len1
            tp2_c = run_ext + d * 1.618 * len1
            dur = t - i0
            max_hold = int(min(HOLD_CAP[tf], max(HOLD_BASE[tf], 3 * dur)))
            row = dict(dir=d, P0=P0, P1=P1, P2=run_ext, i0=i0, i1=i1, i2=-1, conf=conf1, r=r_run,
                       len1_atr=len1 / a_t, dur1=i1 - i0, dur2=t - i1, lag_conf=t - conf1,
                       stop=stop, tp1=tp1_c, tp2=tp2_c, max_hold=max_hold,
                       trigger="cdl", entry_idx=t, entry=px, entry_date=dates[t],
                       risk_atr=risk / a_t, rr1=(tp1_c - px) * d / risk, rr2=(tp2_c - px) * d / risk)
            for name, tp in (("tp1", tp1_c), ("tp2", tp2_c)):
                if (tp - px) * d <= 0:
                    row[f"{name}_pnl"], row[f"{name}_reason"] = np.nan, "skip"
                    continue
                tr = simulate(o, h, l, c, d, t, px, stop, tp, max_hold)
                if tr is None:
                    row[f"{name}_pnl"], row[f"{name}_reason"] = np.nan, "na"
                    continue
                row[f"{name}_pnl"] = (tr.exit_price - px) * d / px - FEE_RT
                row[f"{name}_reason"] = tr.reason
                row[f"{name}_bars"] = tr.exit_idx - t
            rows.append(row)
            break
    return pd.DataFrame(rows)
