"""
PPRFreqAI_1h_ATR_DT — DOUBLE TARGET (ортогональная двухтаргетная архитектура)
==============================================================================

Наследование: DT → v18_fi → v18 → v17 → v16 → v15 → v9.
База v19 (winning-конфиг ipc15+shift1+depth6+colsample_bynode0.5) задаётся ЧЕРЕЗ
КОНФИГ — код DT её не хардкодит, чтобы DT тестировался поверх лучшей точки v19.

────────────────────────────────────────────────────────────────────────────
ПРОБЛЕМА, которую решает DT
────────────────────────────────────────────────────────────────────────────
v16 уже была «двухтаргетной» (&-tp First-Hit + &-fwd_sharpe). НО эти два таргета
из ОДНОГО направленного семейства:
    corr(atr_hit, fwd_sharpe)      = +0.42
    corr(atr_hit, triple_barrier)  = +0.89
    corr(fwd_sharpe, excursion)    = +0.84
Второй таргет ДУБЛИРОВАЛ первый («оба говорят: пойдёт ли цена вверх»), поэтому
v17 ушёл в sharpe-only — потеря второго таргета ничего не стоила.

DT-тезис: оставить проверенный направленный движок `&-fwd_sharpe` (T1) и добавить
ИСТИННО ОРТОГОНАЛЬНЫЙ второй таргет (T2), кодирующий ДРУГОЙ механизм рынка —
не «куда пойдёт», а «в каком режиме». Эмпирика BTC 1h (2025),
analyze_orthogonal_targets.py:
    corr(fwd_sharpe, atr_ratio_h12)   = −0.04   ← строго ортогональны ✅
    corr(fwd_sharpe, bb_width_h12)    = −0.02   ← строго ортогональны ✅
    corr(fwd_sharpe, extrema)         = −0.32   ← слабо анти-корр (разный механизм)
    corr(atr_hit,    bb_width_h12)    = −0.008  ← строго ортогональны ✅

XGBoostRegressorMultiTarget обучает оба таргета на ОБЩЕМ пуле фич; ортогональные
таргеты заставляют модель извлекать НЕпересекающуюся информацию.

────────────────────────────────────────────────────────────────────────────
ВАРИАНТЫ T2 (config: freqai.dt_second_target)
────────────────────────────────────────────────────────────────────────────
  "atr_ratio"  — DT-A: Направление × Расширение волатильности (РЕКОМЕНДУЕТСЯ).
                 T2 = mean((H-L)/C за t+1..t+N) / mean за последние atr_period − 1.
                 Вход: PPR + fwd_sharpe подтверждает направление И vol расширяется
                 (есть простор для движения; режет сигналы в штиле/сжатии).
  "bb_width"   — DT-D: Направление × BB-breakout (сжатие→расширение Боллинджера).
  "extrema"    — DT-B: Направление × Риск разворота (exhaustion-guard).
                 T2 ∈ [−1,+1]: +1 = у локального максимума, −1 = у минимума.
                 Вход long блокируется у вершины, short — у дна.
  "abs_return" — DT-C: |Сила движения| × (направление от PPR). ES-СОВМЕСТИМ
                 (fwd_sharpe ломает Early Stopping, abs_return — нет, см. журнал v19).
  "none"       — контрольный ран (≡ v18_fi sharpe-only).

────────────────────────────────────────────────────────────────────────────
LOOKAHEAD
────────────────────────────────────────────────────────────────────────────
Все T2 используют будущее окно ТОЛЬКО в самом таргете (это ЗАДАЧА предсказания,
не баг): shift(-N).rolling(N) либо future high/low loop. Фичи остаются past-only.
Последние N баров → NaN → FreqAI их дропает (как у &-fwd_sharpe).

Конфиг (новые ключи freqai):
   "dt_second_target": "atr_ratio",
   "dt_params": {"horizon": 12, "atr_period": 14, "bb_period": 20, "bb_std": 2.0,
                 "extrema_order": 12, "abs_clip_atr": 5.0},
   "entry_params": {"min_sharpe_long": 0.6, "min_sharpe_short": 0.6,
                    "dt_min_vol_expand": 0.0, "dt_max_extrema": 0.3,
                    "dt_extrema_mode": "guard",   # "guard" | "seek" (reversal-seek инверсия)
                    "dt_min_extrema": 0.3,        # порог для seek-режима
                    "dt_min_abs_return": 0.3}
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Optional

import numpy as np
import talib.abstract as ta
from pandas import DataFrame

from PPRFreqAI_1h_ATR_v18_fi import PPRFreqAI_1h_ATR_v18_fi

EPS = 1e-9
# Трендовые таргеты TC (порт формул Target Lab) — через единый _named_target().
_NAMED = {"ema_slope_angle", "signed_abs_return", "traj_slope", "traj_mono",
          "regime_persistence", "sign_flip_rate", "excursion_mfe", "dual_barrier",
          "dual_barrier_atr_norm", "excursion_atr", "extrema_smoothed", "atr_ratio",
          "realized_vol_ratio", "parkinson_natr", "bb_width_change"}
# Допустимые значения второго таргета (защита от опечатки в конфиге).
_VALID_T2 = {"atr_ratio", "bb_width", "extrema", "abs_return", "none"} | _NAMED
# Барьерные таргеты (Пакет B) — first-hit {-1,0,+1}, знаковые (вход по знаку).
_BARRIER = {"ppr_native_structural", "triple_barrier", "atr_hit_21"}
# Допустимые ПЕРВИЧНЫЕ таргеты (одиночные конфиги TC). Все знаковые (вход по знаку).
_VALID_PRIMARY = {"fwd_sharpe", "ema_slope_angle", "signed_abs_return", "traj_slope", "traj_mono",
                  "dual_barrier", "dual_barrier_atr_norm", "excursion_atr", "extrema_smoothed",
                  "atr_ratio", "realized_vol_ratio", "parkinson_natr",
                  "bb_width_change", "regime_persistence"} | _BARRIER
_TRAJ_POINTS = [12, 24, 36, 48]


class PPRFreqAI_1h_ATR_DT(PPRFreqAI_1h_ATR_v18_fi):
    """DT: проверенный fwd_sharpe (T1) + ОРТОГОНАЛЬНЫЙ второй таргет (T2) по конфигу."""

    # ── FreqUI: подграфики предсказаний/сигналов для DT-линии ─────────────────
    # БАГ (исправлен): базовый plot_config (PPRFreqAI_1h_ATR) ссылался на
    # &-tp_long / &-tp_short — это таргеты v9, которых в DT-линии НЕТ (DT обучает
    # &-fwd_sharpe + &-dt_<target>). FreqUI молча пропускал отсутствующие колонки →
    # ML-подграфик был пустым ("не видно предсказаний"). Переопределяем под реальные
    # колонки DT. Перечислены ВСЕ варианты T2 — FreqUI отрисует только присутствующую.
    plot_config = {
        "main_plot": {},
        "subplots": {
            "PPR": {
                "ppr_long_mark":  {"color": "#26a69a", "type": "bar"},
                "ppr_short_mark": {"color": "#ef5350", "type": "bar"},
            },
            "ML T1 fwd_sharpe": {
                "&-fwd_sharpe": {"color": "#1e88e5"},
            },
            "ML T2 (dt_second_target)": {
                "&-dt_atr_ratio":  {"color": "#8e24aa"},
                "&-dt_bb_width":   {"color": "#6a1b9a"},
                "&-dt_abs_return": {"color": "#ab47bc"},
                "&-dt_extrema":    {"color": "#ba68c8"},
            },
            "FreqAI gate": {
                "do_predict": {"color": "#fdd835", "type": "bar"},
                "DI_values":  {"color": "#fb8c00"},
            },
        },
    }

    def __init__(self, config: Dict[str, Any] = None) -> None:
        super().__init__(config)
        _fr = self.config.get("freqai", {})

        # Какой ортогональный T2 обучаем/гейтим. "none" → контрольный sharpe-only.
        self.dt_second_target: str = str(_fr.get("dt_second_target", "atr_ratio")).lower()
        if self.dt_second_target not in _VALID_T2:
            raise ValueError(
                f"freqai.dt_second_target='{self.dt_second_target}' недопустим; "
                f"разрешено: {sorted(_VALID_T2)}"
            )

        # TC: ПЕРВИЧНЫЙ таргет (одиночные конфиги). "fwd_sharpe" (дефолт) → штатный движок v16;
        # иначе ПЕРЕЗАПИСЫВАЕМ значения колонки &-fwd_sharpe выбранным трендовым таргетом
        # (имя колонки сохраняем — downstream вход по знаку работает для знаковых таргетов).
        self.primary_target: str = str(_fr.get("primary_target", "fwd_sharpe")).lower()
        if self.primary_target not in _VALID_PRIMARY:
            raise ValueError(
                f"freqai.primary_target='{self.primary_target}' недопустим; "
                f"разрешено: {sorted(_VALID_PRIMARY)}"
            )

        # Параметры расчёта T2 (дефолты совпадают с протестированными в Target Lab).
        _dp = _fr.get("dt_params", {})
        self.dt_horizon: int = int(_dp.get("horizon", 12))
        self.dt_atr_period: int = int(_dp.get("atr_period", 14))
        # TC: периоды EMA для трендовых таргетов (ema_slope_angle / signed_abs_return / regime_persistence).
        self.dt_ema_period: int = int(_dp.get("ema_period", 50))
        self.dt_ema_fast: int = int(_dp.get("ema_fast", 50))
        self.dt_ema_slow: int = int(_dp.get("ema_slow", 200))
        self.dt_bb_period: int = int(_dp.get("bb_period", 20))
        self.dt_bb_std: float = float(_dp.get("bb_std", 2.0))
        self.dt_extrema_order: int = int(_dp.get("extrema_order", 12))
        self.dt_abs_clip_atr: float = float(_dp.get("abs_clip_atr", 5.0))
        # TC traj_short: точки траектории (часы) для traj_slope/traj_mono — конфиг-управляемы.
        # Дефолт [12,24,36,48] (канон traj_slope). Короткий горизонт под тайм-экзит ≤24h: [8,16,24]
        # (ортогонален канону, corr 0.39). Гипотеза: горизонт таргета ≈ горизонт удержания → чище эдж.
        self.dt_traj_points: list[int] = [int(x) for x in _dp.get("traj_points", [12, 24, 36, 48])]
        # DT-B2: отдельный ДЛИННЫЙ extrema-таргет ТОЛЬКО для выхода (T3). 0 = выключен (выход по T2).
        # Идея: вход у среднего экстремума (o12 seek), выход у КРУПНОГО разворота (o24) → тренду дать добежать.
        self.dt_exit_extrema_order: int = int(_dp.get("exit_extrema_order", 0))

        # Пороги гейта T2 во входе (config-driven, не hyperopt — как у Шарп-порогов).
        _ep = _fr.get("entry_params", {})
        # atr_ratio / bb_width: требуем предсказанное расширение волатильности > порога.
        self.dt_min_vol_expand: float = float(_ep.get("dt_min_vol_expand", 0.0))
        # ВЕРХНЯЯ граница vol-режима (None = без ограничения). Позволяет инвертировать гейт:
        # торговать в зоне предсказанного СЖАТИЯ (t2 < dt_max_vol_expand). Phase 3 DT-A показал,
        # что прибыльные PPR-сделки сидят в режиме сжатия, а не расширения.
        _mve = _ep.get("dt_max_vol_expand", None)
        self.dt_max_vol_expand: float | None = float(_mve) if _mve is not None else None
        # extrema: |предсказание| должно быть НИЖЕ порога со стороны входа (не на истощении).
        self.dt_max_extrema: float = float(_ep.get("dt_max_extrema", 0.3))
        # extrema-режим гейта: "guard" (exhaustion-guard, по умолчанию — не входить у экстремума)
        # или "seek" (reversal-seek ИНВЕРСИЯ — входить ТОЛЬКО у предсказанного экстремума).
        # Аналог инверсии DT-A (dt_max_vol_expand): наивный guard может не платить, а seek — выстрелить,
        # т.к. PPR сам по себе разворотный паттерн (концентрация на предсказанных экстремумах).
        self.dt_extrema_mode: str = str(_ep.get("dt_extrema_mode", "guard")).lower()
        if self.dt_extrema_mode not in ("guard", "seek"):
            raise ValueError(
                f"freqai.entry_params.dt_extrema_mode='{self.dt_extrema_mode}' недопустим; "
                f"разрешено: 'guard' | 'seek'"
            )
        # Порог для seek-режима: |предсказание| должно быть ВЫШЕ него со стороны входа
        # (long требует t2 < −dt_min_extrema = у дна; short требует t2 > +dt_min_extrema = у вершины).
        self.dt_min_extrema: float = float(_ep.get("dt_min_extrema", 0.3))
        # ── DT-B2: выход по предсказанному ОБРАТНОМУ экстремуму (вместо/вместе с 2ATR-TP) ──
        # "off" — штатный 2ATR-TP (база); "replace" — выход ТОЛЬКО по extrema (SL/time остаются);
        # "both" — extrema ИЛИ 2ATR (что раньше). Long выходит у предсказанной вершины (t2>+thr),
        # short — у предсказанного дна (t2<−thr). Используется тот же предсказанный &-dt_extrema.
        self.extrema_exit_mode: str = str(_ep.get("extrema_exit_mode", "off")).lower()
        if self.extrema_exit_mode not in ("off", "replace", "both"):
            raise ValueError(
                f"freqai.entry_params.extrema_exit_mode='{self.extrema_exit_mode}' недопустим; "
                f"разрешено: 'off'|'replace'|'both'"
            )
        self.extrema_exit_thr: float = float(_ep.get("extrema_exit_thr", 0.10))
        # abs_return: предсказанная сила движения (в ATR) выше порога.
        self.dt_min_abs_return: float = float(_ep.get("dt_min_abs_return", 0.3))
        # TC: режим ВХОДА. "ppr_any" (дефолт, как DT-A) | "ppr_trend" (E1 — PPR, отфильтрованный по
        # направлению тренда EMA50/200: long только в бычьем режиме, short в медвежьем). ppr_trend
        # переиспользует структурный стоп PPR (без риска зомби). Не-PPR входы (ma_pullback/donchian/
        # pa_trend) реализуются отдельно с ATR-барьером (паттерн v25_mlrr).
        self.entry_mode: str = str(_ep.get("entry_mode", "ppr_any")).lower()
        self.dt_ema_fast2: int = int(_ep.get("entry_ema_fast", 50))
        self.dt_ema_slow2: int = int(_ep.get("entry_ema_slow", 200))

    # ── имя колонки второго таргета ───────────────────────────────────────────
    @property
    def _t2_col(self) -> str:
        return f"&-dt_{self.dt_second_target}"

    # ── имя колонки ДЛИННОГО extrema-таргета для выхода (T3, DT-B2) ─────────────
    @property
    def _t3_exit_col(self) -> str:
        return "&-dt_extrema_exit"

    # ── TC: единый расчёт трендовых таргетов (порт формул Target Lab) ──────────
    def _named_target(self, name: str, df: DataFrame, N: int) -> "DataFrame":
        """Значения трендового таргета (lookahead ТОЛЬКО через shift(-N) — это задача таргета).
        Считается на ВСЕХ барах (без mask, правило #24). Хвост (нет будущего) → NaN."""
        c, h, l = df["close"], df["high"], df["low"]
        atr = ta.ATR(h, l, c, timeperiod=self.dt_atr_period)
        atr_pct = (atr / c).clip(lower=EPS)

        if name == "ema_slope_angle":
            ema = c.ewm(span=self.dt_ema_period, adjust=False).mean()
            slope = (ema.shift(-N) - ema) / ema / N
            out = np.sin(np.arctan(slope / atr_pct))
        elif name == "signed_abs_return":
            ema = c.ewm(span=self.dt_ema_period, adjust=False).mean()
            direction = np.sign((ema - ema.shift(5)) / ema.shift(5))
            abs_log = np.abs(np.log(c.shift(-N) / c))
            out = (abs_log / atr_pct).clip(upper=self.dt_abs_clip_atr) * direction
        elif name in ("traj_slope", "traj_mono"):
            clip = self.dt_abs_clip_atr * 4
            TP = self.dt_traj_points  # конфиг-управляемые точки (канон [12,24,36,48] или короткий [8,16,24])
            rets = {p: ((c.shift(-p) / c - 1.0) / atr_pct).clip(-clip, clip) for p in TP}
            if name == "traj_slope":
                hh = np.array(TP, float); hc = hh - hh.mean()
                out = sum(hc[i] * rets[TP[i]] for i in range(len(TP))) / float((hc ** 2).sum())
            else:
                r_last = rets[TP[-1]]  # return к последней точке горизонта (не хардкод 48)
                same = sum((np.sign(rets[p]) == np.sign(r_last)).astype(float) for p in TP) / len(TP)
                out = r_last * same
        elif name == "regime_persistence":
            ef = c.ewm(span=self.dt_ema_fast, adjust=False).mean()
            es = c.ewm(span=self.dt_ema_slow, adjust=False).mean()
            regime = np.sign(ef - es)
            out = sum((regime.shift(-k) == regime).astype(float) for k in range(1, N + 1)) / N
        elif name == "sign_flip_rate":
            s = np.sign(c.pct_change())
            out = sum((s.shift(-(j + 1)) != s.shift(-j)).astype(float) for j in range(1, N)) / (N - 1)
        elif name == "excursion_mfe":
            fwd_high = h.rolling(N).max().shift(-N)
            out = ((fwd_high - c) / atr).clip(lower=0, upper=6.0)
        elif name == "dual_barrier":
            # net opportunity score: max_profit(up) + min_loss(down<0) за след. N баров,
            # clip ±0.15. Знак = направление большей возможности (long>0/short<0),
            # величина = асимметрия. Порт target_lab.dual_barrier mode='net'.
            clip = 0.15
            fwd_high = h.rolling(N).max().shift(-N)   # max(high[i+1..i+N])
            fwd_low = l.rolling(N).min().shift(-N)     # min(low[i+1..i+N])
            max_profit = (fwd_high - c) / c
            min_loss = (fwd_low - c) / c               # ≤ 0
            out = (max_profit + min_loss).clip(-clip, clip)
        elif name == "dual_barrier_atr_norm":
            # dual_barrier, нормированный на ATR вместо close (net÷ATR). Порт
            # target_lab.dual_barrier_atr_norm mode='net'. Редундант dual_barrier.
            clip = 15.0
            fwd_high = h.rolling(N).max().shift(-N)
            fwd_low = l.rolling(N).min().shift(-N)
            profit_atr = (fwd_high - c) / atr
            loss_atr = (fwd_low - c) / atr             # ≤ 0
            out = (profit_atr + loss_atr).clip(-clip, clip)
        elif name == "excursion_atr":
            # MAE (max adverse excursion) long, ÷ATR, clip [0,6]. БЕЗНАКОВЫЙ (vol-класс).
            # Порт target_lab.excursion_atr mode='mae' direction='long'.
            fwd_low = l.rolling(N).min().shift(-N)
            out = ((c - fwd_low) / atr).clip(lower=0, upper=6.0)
        elif name == "extrema_smoothed":
            # Разворотный: близость к локальному экстремуму (±order баров), gaussian-сглажен.
            # −1 у лок. минимума (ждём отскок вверх), +1 у максимума. Порт target_lab.
            from scipy.signal import argrelextrema
            from scipy.ndimage import gaussian_filter1d
            order = N
            lows, highs = l.to_numpy(), h.to_numpy()
            lab_arr = np.zeros(len(c), dtype=float)
            min_idx = argrelextrema(lows, np.less_equal, order=order)[0]
            max_idx = argrelextrema(highs, np.greater_equal, order=order)[0]
            lab_arr[min_idx] = -1.0
            lab_arr[max_idx] = 1.0
            sm = gaussian_filter1d(lab_arr, sigma=max(1.0, order / 4.0))
            pos = np.where(sm > 0, sm, 0.0)
            neg = np.where(sm < 0, sm, 0.0)
            mp, mn = pos.max(), abs(neg.min())
            if mp > 0:
                pos = pos / mp
            if mn > 0:
                neg = neg / mn
            out = c.copy()               # Series с нужным индексом (pd не импортирован)
            out.iloc[:] = pos + neg
            out.iloc[:order] = np.nan
        elif name == "atr_ratio":
            # Пакет D: future_vol / current_vol − 1. >0 → расширение диапазона, <0 → сжатие.
            # БЕЗНАКОВЫЙ режим-таргет (величина волатильности, НЕ направление). Порт
            # target_lab.atr_ratio (идентичен T2-коду DT-A, стр.~444). Хвост -N → NaN ниже.
            hl_range = (h - l) / c
            current = hl_range.rolling(self.dt_atr_period).mean()
            current = current.where(current > EPS, np.nan)
            future = hl_range.shift(-N).rolling(N).mean()
            out = future / current - 1.0
        elif name == "realized_vol_ratio":
            # Пакет D: rv_future / rv_current − 1, где rv = std(log-returns). Строже atr_ratio
            # (полное распределение ретёрнов). БЕЗНАКОВЫЙ. Порт target_lab.realized_vol_ratio
            # (rv_period = dt_atr_period). Ожидаемо РОДНЯ atr_ratio (проверить corr предсказаний).
            lr = np.log(c / c.shift(1))
            rv_cur = lr.rolling(self.dt_atr_period).std()
            rv_cur = rv_cur.where(rv_cur > EPS, np.nan)
            rv_fut = lr.shift(-N).rolling(N).std()
            out = rv_fut / rv_cur - 1.0
        elif name == "parkinson_natr":
            # Пакет D: (park_future/park_current − 1) / NATR. Оценка Паркинсона из |log(H/L)|
            # (4-5× точнее close-to-close), нормирована NATR по масштабу цены. БЕЗНАКОВЫЙ.
            # Порт target_lab.parkinson_natr (lookback=dt_atr_period). Родня atr_ratio (HL-vol).
            park = np.sqrt(1.0 / (4.0 * np.log(2))) * np.abs(np.log(h / l))
            park_cur = park.rolling(self.dt_atr_period).mean()
            park_cur = park_cur.where(park_cur > EPS, np.nan)
            park_fut = park.shift(-N).rolling(N).mean()
            pc = c.shift(1)
            tr = np.maximum(h - l, np.maximum((h - pc).abs(), (l - pc).abs()))
            natr = (tr.rolling(14).mean() / c * 100.0)
            natr = natr.where(natr > EPS, np.nan)
            out = (park_fut / park_cur - 1.0) / natr
        elif name == "bb_width_change":
            # Пакет D: mean(bb_width future N) / bb_width_current − 1. BB Width=(верх−низ)/среднее.
            # >0 расширение (после squeeze), <0 сжатие. БЕЗНАКОВЫЙ. Порт target_lab.bb_width_change
            # (=T2-код bb_width, стр.~488). DT-D: corr pred 0.737 с atr_ratio (редундант, mean-rev от bb_width_20).
            mid = c.rolling(self.dt_bb_period).mean()
            std = c.rolling(self.dt_bb_period).std()
            bbw = (2.0 * self.dt_bb_std * std) / mid
            bbw = bbw.where(bbw > EPS, np.nan)
            future_bbw = bbw.shift(-N).rolling(N).mean()
            out = future_bbw / bbw - 1.0
        else:
            raise ValueError(f"_named_target: неизвестный таргет {name!r}")

        tail = max(self.dt_traj_points) if name in ("traj_slope", "traj_mono") else N
        out.iloc[-tail:] = np.nan
        return out

    # ── Барьерные таргеты (Пакет B): порт формул Target Lab, first-hit {-1,0,+1} ──────
    @staticmethod
    def _atr_wilder(h: "np.ndarray", l: "np.ndarray", c: "np.ndarray",
                    period: int = 14) -> "np.ndarray":
        """
        ATR по Уайлдеру (RMA от True Range) — совпадает с pandas_ta.atr,
        который использован в tautology-аудите triple_barrier. Возвращает np.ndarray,
        первые `period` значений = NaN. Past-only (TR[i] из баров i,i-1).
        """
        n = len(c)
        tr = np.empty(n, dtype="float64")
        tr[0] = h[0] - l[0]
        prev_c = c[:-1]
        tr[1:] = np.maximum.reduce([
            h[1:] - l[1:],
            np.abs(h[1:] - prev_c),
            np.abs(l[1:] - prev_c),
        ])
        atr = np.full(n, np.nan, dtype="float64")
        if n > period:
            atr[period] = tr[1:period + 1].mean()  # первый ATR = SMA(TR) (Wilder seed)
            alpha = 1.0 / period
            for i in range(period + 1, n):
                atr[i] = atr[i - 1] + alpha * (tr[i] - atr[i - 1])
        return atr

    def _barrier_target(self, name: str, df: DataFrame, N: int) -> "np.ndarray":
        """
        First-hit барьерные таргеты (регрессия на {-1,0,+1}). Lookahead ТОЛЬКО
        через окно [i+1 : i+1+N] будущих баров (задача таргета, не утечка).
        Хвост (нет будущего окна) и первый бар → NaN. Считается на ВСЕХ барах (#24).
        """
        c = df["close"].to_numpy(dtype="float64")
        h = df["high"].to_numpy(dtype="float64")
        l = df["low"].to_numpy(dtype="float64")
        n = len(c)
        lab = np.zeros(n, dtype="float32")

        if name == "ppr_native_structural":
            # SL = структурный экстремум C1 (prev_low/prev_high), TP = 2×C1_range.
            tp_mult = 2.0
            for i in range(1, n - N):
                c1 = h[i - 1] - l[i - 1]
                if c1 <= 0:
                    continue
                e = c[i]
                tp_long, sl_long = e + tp_mult * c1, l[i - 1]
                tp_short, sl_short = e - tp_mult * c1, h[i - 1]
                fh, fl = h[i + 1:i + 1 + N], l[i + 1:i + 1 + N]
                lt = np.where(fh >= tp_long)[0]; ls = np.where(fl <= sl_long)[0]
                st = np.where(fl <= tp_short)[0]; ss = np.where(fh >= sl_short)[0]
                lti = lt[0] if len(lt) else N; lsi = ls[0] if len(ls) else N
                sti = st[0] if len(st) else N; ssi = ss[0] if len(ss) else N
                long_hit, short_hit = lti < lsi, sti < ssi
                if long_hit and (not short_hit or lti <= sti):
                    lab[i] = 1.0
                elif short_hit:
                    lab[i] = -1.0

        elif name == "triple_barrier":
            # Симметричные ATR-барьеры вокруг close: +1 если +TP_K×ATR достигнут
            # раньше −TP_K×ATR, иначе −1; 0 = таймаут. НЕ структурная геометрия
            # (close по построению не за барьером на входе) → не тавтология.
            tp_k, atr_p = 2.0, 14
            atr = self._atr_wilder(h, l, c, atr_p)
            for i in range(n - N):
                a = atr[i]
                if not np.isfinite(a) or a <= 0:
                    continue
                e = c[i]
                tp_up, tp_dn = e + tp_k * a, e - tp_k * a
                fh, fl = h[i + 1:i + 1 + N], l[i + 1:i + 1 + N]
                up = np.where(fh >= tp_up)[0]; dn = np.where(fl <= tp_dn)[0]
                hu, hd = len(up) > 0, len(dn) > 0
                if hu and (not hd or up[0] < dn[0]):
                    lab[i] = 1.0
                elif hd:
                    lab[i] = -1.0
            lab[:atr_p] = np.nan

        elif name == "atr_hit_21":
            # Асимметричный first-hit: TP=TP_K×ATR, SL=SL_K×ATR (TP>SL). +1 long TP
            # первым, −1 short TP первым, 0 таймаут/SL. Порт target_lab.atr_hit_21.
            tp_k, sl_k, atr_p = 2.0, 1.0, 14
            atr = self._atr_wilder(h, l, c, atr_p)
            for i in range(n - N):
                a = atr[i]
                if not np.isfinite(a) or a <= 0:
                    continue
                e = c[i]
                ltp, lsl = e + tp_k * a, e - sl_k * a
                stp, ssl = e - tp_k * a, e + sl_k * a
                fh, fl = h[i + 1:i + 1 + N], l[i + 1:i + 1 + N]
                lt = np.where(fh >= ltp)[0]; lsh = np.where(fl <= lsl)[0]
                st = np.where(fl <= stp)[0]; ssh = np.where(fh >= ssl)[0]
                lwin = len(lt) > 0 and (len(lsh) == 0 or lt[0] < lsh[0])
                swin = len(st) > 0 and (len(ssh) == 0 or st[0] < ssh[0])
                if lwin:
                    lab[i] = 1.0
                elif swin:
                    lab[i] = -1.0
            lab[:atr_p] = np.nan
        else:
            raise ValueError(f"_barrier_target: неизвестный таргет {name!r}")

        lab[0] = np.nan
        lab[-N:] = np.nan
        return lab

    # ── set_freqai_targets: T1 (fwd_sharpe из v16 / primary_target) + ортогональный T2 ─
    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        # super() (цепочка v16) даёт &-fwd_sharpe (T1, направленный движок v19).
        dataframe = super().set_freqai_targets(dataframe, metadata, **kwargs)
        # TC: одиночный конфиг — ПЕРЕЗАПИСЫВАЕМ первичную колонку трендовым таргетом
        # (имя &-fwd_sharpe сохраняем; вход по знаку работает для знаковых таргетов).
        if (self.primary_target != "fwd_sharpe" and not dataframe.empty
                and "&-fwd_sharpe" in dataframe.columns):
            if self.primary_target in _BARRIER:
                dataframe["&-fwd_sharpe"] = self._barrier_target(
                    self.primary_target, dataframe, self.dt_horizon).astype("float32")
            else:
                dataframe["&-fwd_sharpe"] = self._named_target(
                    self.primary_target, dataframe, self.dt_horizon).astype("float32")
        if dataframe.empty or self.dt_second_target == "none":
            return dataframe

        N = self.dt_horizon
        c, h, l = dataframe["close"], dataframe["high"], dataframe["low"]

        if self.dt_second_target == "atr_ratio":
            # Расширение нормированного диапазона: future_vol / current_vol − 1.
            # >0 → волатильность вырастет, <0 → сожмётся. (Target Lab atr_ratio.py)
            hl_range = (h - l) / c
            current = hl_range.rolling(self.dt_atr_period).mean()
            current = current.where(current > EPS, np.nan)
            future = hl_range.shift(-N).rolling(N).mean()
            dataframe[self._t2_col] = (future / current - 1.0).astype("float32")

        elif self.dt_second_target == "bb_width":
            # Изменение ширины полос Боллинджера (squeeze→expansion). (bb_width_change.py)
            mid = c.rolling(self.dt_bb_period).mean()
            std = c.rolling(self.dt_bb_period).std()
            bbw = (2.0 * self.dt_bb_std * std) / mid
            bbw = bbw.where(bbw > EPS, np.nan)
            future_bbw = bbw.shift(-N).rolling(N).mean()
            dataframe[self._t2_col] = (future_bbw / bbw - 1.0).astype("float32")

        elif self.dt_second_target == "extrema":
            dataframe[self._t2_col] = self._extrema_target(
                dataframe, self.dt_extrema_order
            ).astype("float32")
            # DT-B2: дополнительный ДЛИННЫЙ extrema-таргет (T3) для выхода у крупного разворота.
            if self.dt_exit_extrema_order > 0:
                dataframe[self._t3_exit_col] = self._extrema_target(
                    dataframe, self.dt_exit_extrema_order
                ).astype("float32")

        elif self.dt_second_target == "abs_return":
            # |log(close.shift(-N)/close)| / (ATR14/close): сила движения в ATR.
            # ВСЕГДА положителен → ES не может «обнулить» модель (см. v19_estest).
            future_close = c.shift(-N)
            abs_log = np.abs(np.log(future_close / c))
            atr = ta.ATR(h, l, c, timeperiod=self.dt_atr_period)
            atr_norm = (atr / c).clip(lower=EPS)
            dataframe[self._t2_col] = (
                (abs_log / atr_norm).clip(upper=self.dt_abs_clip_atr).astype("float32")
            )

        elif self.dt_second_target in _NAMED:
            # TC: трендовый T2 через единый помощник (regime_persistence/sign_flip_rate/excursion_mfe/…).
            dataframe[self._t2_col] = self._named_target(
                self.dt_second_target, dataframe, N).astype("float32")

        return dataframe

    # ── extrema-таргет (gaussian-smoothed локальные экстремумы) ────────────────
    @staticmethod
    def _extrema_target(dataframe: DataFrame, order: int) -> "np.ndarray":
        """
        +1 у локального максимума, −1 у минимума, плавно через gaussian-smoothing.
        Lookahead присутствует ТОЛЬКО в таргете (±order будущих баров) — это норма.
        Если scipy недоступен → возвращаем нули (T2 нейтрализуется, не падаем).
        """
        try:
            from scipy.ndimage import gaussian_filter1d
            from scipy.signal import argrelextrema
        except Exception:
            return np.zeros(len(dataframe), dtype=float)

        lows = dataframe["low"].values
        highs = dataframe["high"].values
        n = len(dataframe)
        labels = np.zeros(n, dtype=float)

        min_idx = argrelextrema(lows, np.less_equal, order=order)[0]
        max_idx = argrelextrema(highs, np.greater_equal, order=order)[0]
        labels[min_idx] = -1.0
        labels[max_idx] = 1.0

        sigma = max(1.0, order / 4.0)
        sm = gaussian_filter1d(labels, sigma=sigma)
        pos = np.where(sm > 0, sm, 0.0)
        neg = np.where(sm < 0, sm, 0.0)
        if pos.max() > 0:
            pos = pos / pos.max()
        if abs(neg.min()) > 0:
            neg = neg / abs(neg.min())
        out = pos + neg
        out[:order] = np.nan
        return out

    # ── populate_entry_trend: AND-гейт T1 (sharpe) И ортогональный гейт T2 ────
    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        Базовый sharpe-гейт берём у v16 (ppr + do_predict + знак fwd_sharpe), затем
        накладываем ДОПОЛНИТЕЛЬНЫЙ AND-фильтр по ортогональному T2.

        Семантика T2-гейта по типу:
          atr_ratio / bb_width — режим, направление-агностичен: расширение > порога
                                  требуется и для long, и для short.
          extrema              — знаковый guard: long блокируется у максимума
                                  (T2 > +порога), short — у минимума (T2 < −порога).
          abs_return           — сила движения > порога (для обоих направлений).
        """
        # v16 проставляет enter_long/enter_short по ppr + sharpe-гейту.
        dataframe = super().populate_entry_trend(dataframe, metadata)

        # TC E1: trend-aligned PPR — оставить long только в бычьем EMA-режиме, short в медвежьем.
        if self.entry_mode == "ppr_trend" and not dataframe.empty:
            cc = dataframe["close"]
            bull = (cc.ewm(span=self.dt_ema_fast2, adjust=False).mean()
                    > cc.ewm(span=self.dt_ema_slow2, adjust=False).mean())
            dataframe.loc[~bull, "enter_long"] = 0
            dataframe.loc[bull, "enter_short"] = 0

        # НЕ-PPR вход inside_bar: ПОДМЕНЯЕМ PPR-вход родителя на IB-сигналы (колонки ib_long/ib_short
        # считает стратегия в populate_indicators), сохраняя ТОТ ЖЕ sharpe+do_predict гейт (v16).
        # T2-гейт ниже применяется поверх. Структурный/ATR стоп — в confirm_trade_entry стратегии.
        if self.entry_mode == "inside_bar" and not dataframe.empty:
            dataframe["enter_long"] = 0
            dataframe["enter_short"] = 0
            ts = "&-fwd_sharpe"
            if all(c in dataframe.columns for c in ("ib_long", "ib_short", ts, "do_predict")):
                dp = dataframe["do_predict"] == 1
                _md = getattr(self, "ib_mode", "both")
                cl = dataframe["ib_long"].astype(bool) & dp & (dataframe[ts] > self.min_sharpe_long)
                cs = dataframe["ib_short"].astype(bool) & dp & (dataframe[ts] < -self.min_sharpe_short)
                dataframe.loc[cl, "enter_long"] = 1
                dataframe.loc[cl, "enter_tag"] = f"ib_long_{_md}"
                dataframe.loc[cs, "enter_short"] = 1
                dataframe.loc[cs, "enter_tag"] = f"ib_short_{_md}"

        t2 = self._t2_col
        if self.dt_second_target == "none" or t2 not in dataframe.columns:
            return dataframe  # контрольный ран или нет предсказания T2 → только T1

        if self.dt_second_target in ("atr_ratio", "bb_width"):
            # Режимный фильтр: нижняя граница vol-режима (расширение > порога).
            keep = dataframe[t2] > self.dt_min_vol_expand
            # Опц. верхняя граница: позволяет инверсию (торговать в зоне сжатия t2 < порога).
            if self.dt_max_vol_expand is not None:
                keep &= dataframe[t2] < self.dt_max_vol_expand
            dataframe.loc[~keep, ["enter_long", "enter_short"]] = 0

        elif self.dt_second_target == "abs_return":
            keep = dataframe[t2] > self.dt_min_abs_return
            dataframe.loc[~keep, ["enter_long", "enter_short"]] = 0

        elif self.dt_second_target in ("regime_persistence", "sign_flip_rate"):
            # Направление-агностичные [0,1]/[~0.74,1.03] фильтры — общая логика порогов (как atr_ratio):
            #   keep = (t2 > dt_min_vol_expand) [& (t2 < dt_max_vol_expand)].
            # regime_persistence (TC fwd_sharpe D1): ПРЯМОЙ — вход в устойчивом тренде (t2 > 0.93/0.98);
            #   ИНВЕРСИЯ — вход у разворота режима (t2 < dt_max_vol_expand, напр. 0.86/0.78), логика DT-A.
            # sign_flip_rate (TC fwd_sharpe D2, ∈[0,1], мера чопа): ПРЯМОЙ — вход при низкой частоте
            #   смен знака = чистый тренд (t2 < dt_max_vol_expand, напр. 0.48); ИНВЕРСИЯ — вход в чопе
            #   (t2 > dt_min_vol_expand, напр. 0.54). gate off ⇔ dt_min_vol_expand=0.0 и dt_max_vol_expand=None.
            keep = dataframe[t2] > self.dt_min_vol_expand
            if self.dt_max_vol_expand is not None:
                keep &= dataframe[t2] < self.dt_max_vol_expand
            dataframe.loc[~keep, ["enter_long", "enter_short"]] = 0

        elif self.dt_second_target == "extrema":
            if self.dt_extrema_mode == "guard":
                # exhaustion-guard (momentum): НЕ входить у экстремума —
                # long нельзя у вершины (t2 > +порога); short нельзя у дна (t2 < −порога).
                block_long = dataframe[t2] > self.dt_max_extrema
                block_short = dataframe[t2] < -self.dt_max_extrema
                dataframe.loc[block_long, "enter_long"] = 0
                dataframe.loc[block_short, "enter_short"] = 0
            else:  # "seek"
                # reversal-seek (mean-reversion, ИНВЕРСИЯ): входить ТОЛЬКО у экстремума —
                # long требует t2 < −порога (близко к дну → отскок вверх),
                # short требует t2 > +порога (близко к вершине → отскок вниз).
                allow_long = dataframe[t2] < -self.dt_min_extrema
                allow_short = dataframe[t2] > self.dt_min_extrema
                dataframe.loc[~allow_long, "enter_long"] = 0
                dataframe.loc[~allow_short, "enter_short"] = 0

        return dataframe

    # ── DT-B2: выход по предсказанному обратному экстремуму ─────────────────────
    def custom_exit(
        self,
        pair: str,
        trade: "Any",
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        **kwargs,
    ) -> Optional[str]:
        """
        extrema_exit_mode='off' → штатный 2ATR-TP базы (super).
        'replace' → выход ТОЛЬКО по предсказанному обратному экстремуму (SL/time из базы остаются).
        'both'    → extrema ИЛИ 2ATR-TP (что наступит раньше).
        Long закрывается у предсказанной ВЕРШИНЫ (&-dt_extrema > +thr), short — у ДНА (< −thr).
        """
        if self.extrema_exit_mode == "off" or self.dt_second_target != "extrema":
            return super().custom_exit(
                pair, trade, current_time, current_rate, current_profit, **kwargs
            )

        # time_exit (как в базе) — форс-выход по длительности
        duration_h = (current_time - trade.open_date_utc).total_seconds() / 3600.0
        if duration_h >= float(self.max_trade_hours.value):
            return "time_exit"

        info = self.trade_data.get(trade.id)
        if info is None:
            return None
        if info.get("entry_time"):
            if 0 < (current_time - info["entry_time"]).total_seconds() < 3600:
                return None

        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return None
        # Выход по ДЛИННОМУ extrema-таргету (T3, o24), если обучен; иначе по T2 (o12).
        exit_col = self._t3_exit_col if self._t3_exit_col in df.columns else self._t2_col
        if exit_col not in df.columns:
            return None
        last = df.iloc[-1]
        ex_val = float(last[exit_col])

        # extrema-выход: long у (крупной) вершины, short у (крупного) дна
        if not trade.is_short and ex_val > self.extrema_exit_thr:
            return "extrema_top"
        if trade.is_short and ex_val < -self.extrema_exit_thr:
            return "extrema_bot"

        # 'both' — дополнительно штатный 2ATR-TP
        if self.extrema_exit_mode == "both":
            if not trade.is_short and float(last["high"]) >= info["tp_price"]:
                return "tp_long"
            if trade.is_short and float(last["low"]) <= info["tp_price"]:
                return "tp_short"

        return None
