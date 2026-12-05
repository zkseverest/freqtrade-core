"""
Группа changepoint: CUSUM-признаки (последовательный тест Пейджа) — детекция смены режима.

ИДЕЯ (López de Prado, AFML гл. 2.5.2.1 «symmetric CUSUM filter»): вместо оконной статистики
(«что было за последние N баров») — НАКОПИТЕЛЬ отклонений со сбросом. Мелкий шум съедается
дрейфом k, накопление срабатывает только когда снос устойчив. Отсюда два принципиально новых
для фичсета типа информации:
  • «заполненность копилки» (cusum_fill) — непрерывная мера незавершённого накопления;
  • ВОЗРАСТ и ЧАСТОТА событий смены — время, измеренное в событиях, а не в барах.

ПРИЧИННОСТЬ. Все компоненты используют только прошлое: накопитель по построению рекурсивен,
rolling-статистики с min_periods, никакой нормализации по всему периоду (запрет INCUMBENT_REGISTRY
и правил анти-lookahead). Warmup (прогрев ATR) = NaN, не заполняется нулями.

НОРМИРОВКА (обязательная обёртка, INCUMBENT_REGISTRY) — ДВА слоя, оба причинные:
  1) ÷ATR(14) — безразмерность и робастность к разрывам (ATR учитывает hi/lo, не только close);
  2) ÷rolling-σ(96) полученного ряда — приведение к единичной шкале, чтобы пороги k и h
     означали ровно то, что означают в теории Пейджа (доли σ), а не зависели от того,
     какую долю ATR составляет типичный ход бара.
Счётчики нормированы на длину окна, хвостатые величины сжаты tanh/log1p. Абсолютных
цен/объёмов на выходе нет — все признаки ограничены по шкале.

КАЛИБРОВКА k И h (2026-07-22, по ЧАСТОТЕ СОБЫТИЙ, не по таргету — подгонки под результат нет).
Сетка (k=0.05σ; h=3/6/12σ) даёт 1 событие на ~12 / ~39 / ~160 баров — полсуток / полтора суток /
неделя, три реально различимых масштаба режима (шаг ×4 по частоте).

⭐ ЧАСТОТЫ НЕ ЗАВИСЯТ ОТ ПЕРИОДА И ПАРЫ — проверено на пяти срезах, включая данные ВНЕ окна
отбора SOL (ETH 2020–2022, где SOL ещё не торговался), разброс <10%:
    h    ETH 20-22  ETH 23-25  SOL 23-24  SOL 25-H1.26  BTC 24-25
    3       12         13         12          11           12
    6       39         41         39          36           39
   12      148        166        163         158          163
Причина устойчивости: после двухслойной нормировки ряд близок к случайному блужданию
(variance ratio 24h = 0.99–1.04 на всех срезах), поэтому время достижения порога задаётся
геометрией теста, а не рыночным режимом. Практический вывод: k и h можно считать
пред-зарегистрированными константами, они не требуют per-fold рефита и не создают
пересечения окна калибровки с окном отбора признаков.

СОСТАВ:
  цена, 3 масштаба h ∈ {3, 6, 12} σ:
    cusum_net_h*        (S⁺+S⁻)/h ∈ [−1,1]  — знаковый баланс накопления
    cusum_ratio_h*      S⁺/(S⁺−S⁻) ∈ [0,1]  — доля бычьего накопления (fillna 0.5 = нейтраль)
    cusum_fill_h*       max(S⁺,−S⁻)/h ∈ [0,1) — «заполненность копилки» до события
    cusum_bars_since_h* log1p(баров с последнего события) — возраст режима
    cusum_last_sign_h*  знак последнего события {−1,0,+1}
    cusum_rate_h*       доля баров с событием в окне 96 — нестабильность режима
    cusum_asym_h*       (событий↑ − событий↓)/96 — знаковая асимметрия
    cusum_flips_h*      доля смен знака событий в окне 96 — пила vs тренд
    cusum_run_h*        tanh(длина серии одноимённых событий / 5)
  мульти-масштаб:
    cusum_align_fast_slow  согласование быстрого и медленного масштаба (+1 тренд подтверждён,
                           −1 быстрый развернулся против медленного — ранний признак слома)
    cusum_gap_fast_slow    fill(быстрый) − fill(медленный) — расхождение скоростей накопления
  другие носители (CUSUM применим к любому ряду, не только к цене):
    cusum_obv_*         накопление объёмного дисбаланса (OBV-приращения ÷ их rolling std)
    cusum_of_*          накопление тейкерской дельты (только если подмешан ордерфлоу of_delta)
    cusum_fund_*        сдвиг позиционирования (только если подмешан pos_funding)
  интеракции (компоненты считаются ЛОКАЛЬНО — контракт build(df), чужие группы недоступны):
    cusum_x_hurst / cusum_x_chop / cusum_x_vol / cusum_x_cvd / cusum_x_streak

⚠️ ЧЕГО ЗДЕСЬ НЕТ И ПОЧЕМУ: интеракция с HMM (cusum_x_hmm) не реализована сознательно —
группа `hmm` работает в режиме C1 (global fit + сглаженные posteriors = осознанный lookahead,
«SCREENING ONLY», см. hmm.py). Затянув её сюда, мы заразили бы причинную группу утечкой.
Если такая интеракция нужна — её место в группе `hmm`, где leak уже принят и задокументирован.

⚠️ ПРИРОДА (FEATURE_NATURE_AUDIT §2): группа класса А (эндогенная, трансформация прошлого
собственного ряда). По аудиту такие группы не дают направления безусловно; ожидаемое
применение — ось РЕЖИМА для каскада и КОНТЕКСТ мета-таргета исхода сетапа, а также вола-гейт.
Носители of/funding — класс В/позиционирование, для них ожидание выше.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

GROUP = "changepoint"

# ── Параметры (калибровка по частоте событий, см. докстринг; не по таргету) ────
ATR_N: int = 14                     # окно ATR-нормализации ретёрнов
DRIFT_K: float = 0.05               # дрейф Пейджа в σ-единицах: съедает микрошум
H_LIST: tuple[float, ...] = (3.0, 6.0, 12.0)  # пороги событий (σ-единицы) ≈ 12/39/160 баров
CARRIER_H: float = 6.0              # порог для не-ценовых носителей (средний масштаб)
RATE_WIN: int = 96                  # окно частотных признаков (4 суток на 1h)
STD_WIN: int = 96                   # окно нормировки не-ценовых носителей
RANK_WIN: int = 200                 # окно перцентильных рангов интеракций
EPS: float = 1e-12

try:                                # numba опциональна: без неё — тот же чистый цикл
    from numba import njit
except ImportError:                 # pragma: no cover
    def njit(**_kwargs):            # type: ignore[misc]
        def deco(func):
            return func
        return deco


# ─────────────────────────────────────────────────────────────────────────────
# ЯДРО CUSUM
# ─────────────────────────────────────────────────────────────────────────────
@njit(cache=True)
def _cusum_kernel(r: np.ndarray, k: float, h: float):
    """
    Симметричный CUSUM Пейджа со сбросом (AFML, Листинг 2.4).

    S⁺ = max(0, S⁺ + r − k), S⁻ = min(0, S⁻ + r + k); при |S| > h — событие и сброс
    соответствующего накопителя в 0. Векторизация невозможна: состояние зависит от сброса.

    Возвращает (s_pos, s_neg, event) — состояние НА ЗАКРЫТИИ бара (причинно).
    NaN во входе не двигает накопители (пропуск, состояние переносится).
    """
    n = r.shape[0]
    s_pos = np.empty(n, dtype=np.float64)
    s_neg = np.empty(n, dtype=np.float64)
    event = np.zeros(n, dtype=np.int8)
    sp = 0.0
    sn = 0.0
    for i in range(n):
        x = r[i]
        if np.isfinite(x):
            sp = max(0.0, sp + x - k)
            sn = min(0.0, sn + x + k)
            if sp > h:
                event[i] = 1
                sp = 0.0
            elif sn < -h:
                event[i] = -1
                sn = 0.0
        s_pos[i] = sp
        s_neg[i] = sn
    return s_pos, s_neg, event


@njit(cache=True)
def _event_kernel(event: np.ndarray, start: int):
    """
    Производные последовательности событий (все причинны).

    start — индекс первого валидного бара (до него признаки не определены).
    Возвращает (bars_since, last_sign, run_same_sign, flip):
      bars_since     баров с последнего события; до первого события — баров с start;
      last_sign      знак последнего события (0 до первого);
      run_same_sign  длина серии одноимённых событий подряд;
      flip           1 на баре события, чей знак противоположен предыдущему событию.
    """
    n = event.shape[0]
    bars_since = np.full(n, np.nan)
    last_sign = np.zeros(n, dtype=np.float64)
    run = np.zeros(n, dtype=np.float64)
    flip = np.zeros(n, dtype=np.float64)
    last_pos = -1
    prev_sign = 0
    cur_run = 0.0
    for i in range(n):
        if i < start:
            continue
        e = event[i]
        if e != 0:
            if e == prev_sign:
                cur_run += 1.0
            else:
                if prev_sign != 0:
                    flip[i] = 1.0
                cur_run = 1.0
            prev_sign = e
            last_pos = i
        bars_since[i] = 0.0 if last_pos == i else float(i - (last_pos if last_pos >= 0 else start))
        last_sign[i] = float(prev_sign)
        run[i] = cur_run
    return bars_since, last_sign, run, flip


def _atr(df: pd.DataFrame, n: int = ATR_N) -> pd.Series:
    """ATR Уайлдера (ewm). Отдельная локальная реализация — гарантия воспроизводимости
    в прод-двойнике (ошибка #30: ta.atr ≠ SMA-версия движка)."""
    h, l, c = df["high"], df["low"], df["close"]
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def _first_valid_pos(s: pd.Series) -> int:
    """Позиция первого валидного значения (граница warmup)."""
    idx = s.to_numpy()
    valid = np.flatnonzero(np.isfinite(idx))
    return int(valid[0]) if valid.size else len(s)


def _cusum_block(r: pd.Series, h: float, prefix: str, k: float = DRIFT_K,
                 rate_win: int = RATE_WIN) -> pd.DataFrame:
    """Полный блок признаков одного носителя на одном пороге h."""
    idx = r.index
    start = _first_valid_pos(r)
    s_pos, s_neg, event = _cusum_kernel(r.to_numpy(dtype="float64"), float(k), float(h))
    bars_since, last_sign, run, flip = _event_kernel(event, start)

    ev = pd.Series(event.astype(float), index=idx)
    is_ev = (ev != 0).astype(float)
    up = (ev > 0).astype(float)
    dn = (ev < 0).astype(float)
    flip_s = pd.Series(flip, index=idx)

    sp = pd.Series(s_pos, index=idx)
    sn = pd.Series(s_neg, index=idx)
    denom = sp - sn

    out = pd.DataFrame(index=idx)
    out[f"{prefix}_net"] = ((sp + sn) / h).clip(-1.0, 1.0)
    # обе копилки пусты (сразу после события / на старте) → нейтраль 0.5, а не 0
    out[f"{prefix}_ratio"] = (sp / (denom + EPS)).where(denom > EPS, 0.5)
    out[f"{prefix}_fill"] = (np.maximum(sp, -sn) / h).clip(0.0, 1.0)
    out[f"{prefix}_bars_since"] = np.log1p(pd.Series(bars_since, index=idx))
    out[f"{prefix}_last_sign"] = pd.Series(last_sign, index=idx)
    out[f"{prefix}_rate"] = is_ev.rolling(rate_win, min_periods=rate_win // 4).mean()
    out[f"{prefix}_asym"] = (up.rolling(rate_win, min_periods=rate_win // 4).mean()
                             - dn.rolling(rate_win, min_periods=rate_win // 4).mean())
    out[f"{prefix}_flips"] = flip_s.rolling(rate_win, min_periods=rate_win // 4).mean()
    out[f"{prefix}_run"] = np.tanh(pd.Series(run, index=idx) / 5.0)

    # warmup носителя → NaN (не заполняем нулями: drop_low_quality сам решит судьбу)
    if start > 0:
        out.iloc[:start] = np.nan
    return out


def _zscale(s: pd.Series, win: int = STD_WIN) -> pd.Series:
    """Деление ряда на его rolling-σ (past-only, БЕЗ вычитания среднего).

    Среднее не вычитается сознательно: медленный снос — это ровно то, что CUSUM должен
    накапливать; удаление rolling-mean стёрло бы сигнал. Роль фильтра шума играет дрейф k.
    """
    sd = s.rolling(win, min_periods=win // 3).std()
    return (s / (sd + EPS)).clip(-10.0, 10.0)


def _norm_series_diff(s: pd.Series, win: int = STD_WIN) -> pd.Series:
    """Приращение произвольного ряда в σ-единицах — общий носитель для не-ценовых рядов."""
    return _zscale(s.diff(), win)


def _rank(s: pd.Series, win: int = RANK_WIN) -> pd.Series:
    """Перцентильный ранг в скользящем окне — шкало-стабильная нормировка компоненты."""
    return s.rolling(win, min_periods=30).rank(pct=True)


def _hurst_rs(x: np.ndarray) -> float:
    """Hurst через R/S: размах кумулятивных отклонений ÷ σ. <0.5 MR, >0.5 персистентность.
    (Локальная копия формулы regime.py — группы независимы по контракту.)"""
    s = np.std(x)
    if not np.isfinite(s) or s == 0:
        return np.nan
    z = np.cumsum(x - x.mean())
    return float(np.log((z.max() - z.min()) / s) / np.log(len(x)))


# ─────────────────────────────────────────────────────────────────────────────
# ТОЧКА ВХОДА
# ─────────────────────────────────────────────────────────────────────────────
def build(df: pd.DataFrame) -> pd.DataFrame:
    """CUSUM-признаки. df: OHLCV (+ опционально of_delta / pos_funding, подмешанные cli)."""
    out = pd.DataFrame(index=df.index)
    if df.empty or len(df) < ATR_N * 3:
        return out

    c = df["close"]
    atr = _atr(df)
    # Ценовой носитель: ход бара ÷ATR (безразмерность, робастность) ÷rolling-σ (единичная шкала)
    r_price = _zscale((c.diff() / (atr + EPS)).clip(-20.0, 20.0))

    blocks: dict[str, pd.DataFrame] = {}
    for h in H_LIST:
        tag = f"h{int(h)}"
        blocks[tag] = _cusum_block(r_price, h, f"cusum_{tag}")
        out = pd.concat([out, blocks[tag]], axis=1)

    # ── мульти-масштабные согласования ──────────────────────────────────────
    fast, slow = f"h{int(H_LIST[0])}", f"h{int(H_LIST[-1])}"
    out["cusum_align_fast_slow"] = (out[f"cusum_{fast}_last_sign"]
                                    * out[f"cusum_{slow}_last_sign"])
    out["cusum_gap_fast_slow"] = out[f"cusum_{fast}_fill"] - out[f"cusum_{slow}_fill"]

    # ── другие носители: тот же тест на другом ряде ─────────────────────────
    out = pd.concat([out, _build_carriers(df)], axis=1)

    # ── интеракции (компоненты считаются локально) ──────────────────────────
    out = pd.concat([out, _build_interactions(df, out, atr)], axis=1)

    return out.replace([np.inf, -np.inf], np.nan)


def _build_carriers(df: pd.DataFrame) -> pd.DataFrame:
    """CUSUM на не-ценовых носителях. Порог один (CARRIER_H) — экономия ширины набора.

    OBV — всегда (объём есть в OHLCV); of_delta и pos_funding — только если cli их подмешал
    (см. _mix_orderflow / _mix_positioning в feature_lab/cli.py); иначе носитель тихо
    пропускается, как это делают группы orderflow/positioning.
    """
    parts: list[pd.DataFrame] = []
    c, v = df["close"], df["volume"]

    # Объёмный дисбаланс: OBV = кумулятивный знаковый объём; берём его приращение в σ-единицах
    obv = (np.sign(c.diff()).fillna(0.0) * v).cumsum()
    parts.append(_cusum_block(_norm_series_diff(obv), CARRIER_H, "cusum_obv"))

    # Тейкерская дельта (реальный поток из aggTrades) — класс В по аудиту природы
    if "of_delta" in df.columns and df["of_delta"].notna().any():
        of = df["of_delta"].astype(float)
        parts.append(_cusum_block(_norm_series_diff(of.cumsum()), CARRIER_H, "cusum_of"))

    # Позиционирование: накопленный сдвиг funding (уже availability-aligned в cli)
    if "pos_funding" in df.columns and df["pos_funding"].notna().any():
        # funding дублируется ffill'ом на 1h-сетке → накапливаем ИЗМЕНЕНИЯ (settlement-шаги),
        # иначе ffill инфлировал бы накопитель (см. комментарий positioning.py:105-108)
        fnd = df["pos_funding"].astype(float)
        steps = fnd.where(fnd.diff() != 0.0)          # только моменты фактического апдейта
        parts.append(_cusum_block(_norm_series_diff(steps.ffill()), CARRIER_H, "cusum_fund"))

    return pd.concat(parts, axis=1) if parts else pd.DataFrame(index=df.index)


def _build_interactions(df: pd.DataFrame, cs: pd.DataFrame, atr: pd.Series) -> pd.DataFrame:
    """
    Интеракции CUSUM × контекст. Компоненты (Hurst, choppiness, возраст расширения волы,
    CVD-прокси, streak) считаются ЗДЕСЬ локально: контракт группы — build(df), доступа к
    колонкам чужих групп нет, а дублирование формулы дешевле связности между модулями
    (тот же приём в interactions.py).

    Логика: сырые уровни нестабильны между эпохами — стабильны ОТНОШЕНИЯ и СОГЛАСОВАНИЯ ЗНАКОВ.
    """
    out = pd.DataFrame(index=df.index)
    h, l, c, v = df["high"], df["low"], df["close"], df["volume"]
    mid = f"h{int(H_LIST[1])}"          # средний масштаб — опора интеракций
    net_m = cs[f"cusum_{mid}_net"]
    fill_m = cs[f"cusum_{mid}_fill"]

    # 1) накопление × персистентность: положительно только когда оба «за тренд»
    ret = c.pct_change()
    hurst = ret.rolling(50, min_periods=50).apply(_hurst_rs, raw=True)
    out["cusum_x_hurst"] = net_m * (hurst - 0.5)

    # 2) заполнение копилки × чистота тренда (chop низкий = чистый тренд)
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    hh, ll = h.rolling(14).max(), l.rolling(14).min()
    chop = 100 * np.log10(tr.rolling(14).sum() / (hh - ll).replace(0, np.nan)) / np.log10(14)
    out["cusum_x_chop"] = fill_m * (1.0 - _rank(chop))

    # 3) заполнение × фаза волатильности: копилка в расширении = импульс, в сжатии = ложь.
    # Контекст берём НЕПРЕРЫВНЫЙ (ранг atr_ratio), а не «возраст расширения»: дискретный
    # возраст равен нулю на большинстве баров, и произведение вырождалось в копию самого
    # возраста (ρ=0.95 с volatility__expansion_age_96 на SOL) — дубля инкумбента не нужно.
    atr_fast = tr.ewm(alpha=1.0 / 14, adjust=False, min_periods=14).mean()
    atr_slow = tr.ewm(alpha=1.0 / 100, adjust=False, min_periods=100).mean()
    vol_exp = _rank(atr_fast / (atr_slow + EPS))       # ∈[0,1]: 1 = расширение, 0 = сжатие
    out["cusum_x_vol"] = fill_m * (vol_exp - 0.5)

    # 4) согласие цены и потока: цена накапливает вверх, а дельта против → выдох тренда
    signed_vol = v * np.sign(c - df["open"])
    cvd_rel = (signed_vol.rolling(20).sum()
               / (v.rolling(20).sum() + EPS))          # ∈ [−1,1], безразмерно
    out["cusum_x_cvd"] = np.sign(net_m) * cvd_rel

    # 5) свежесть события относительно длины ценовой серии: свежее событие после длинной
    #    серии = кульминация; протухшее при короткой серии = вязкий рынок
    sign_c = np.sign(c.diff()).fillna(0.0)
    streak = sign_c.groupby((sign_c != sign_c.shift()).cumsum()).cumsum().abs()
    bars_since_raw = np.expm1(cs[f"cusum_h{int(H_LIST[0])}_bars_since"])
    out["cusum_x_streak"] = np.tanh(bars_since_raw / (streak + 1.0) / 5.0)

    return out
