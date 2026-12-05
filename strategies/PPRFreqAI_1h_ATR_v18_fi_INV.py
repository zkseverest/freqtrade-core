"""
PPRFreqAI_1h_ATR_v18_fi_INV — ИНВЕРСИОННЫЙ вариант v18_fi (шаблон bot19/bot20).
Ветка Inversion_StopRun_Research §Ф5 (2026-07).

Отличия от боевого v18_fi (всё прочее — feature engineering, модель, структурный SL,
capital/leverage/пары/каденция — наследуется/задаётся конфигом):
  1. ВХОД ИНВЕРТИРОВАН (fade паттерна): на ppr_long-сетапе → SHORT, на ppr_short → LONG.
  2. RR = 1:1 (rr_ratio default 2.0 → 1.0): симметричные барьеры, снимает геометрию
     near-stop/far-target (при монетке 1:1 = ровно breakeven до издержек — весь эдж должен
     дать ML-отбор, см. inv_gate_mode).
  3. Гейт модели конфигурируемый (freqai.inv_gate_mode):
       "raw"          — fade ВСЕХ сетапов, без ML-условия (baseline: ожидаем ≈ −издержки);
       "invert_gate"  — fade там, где модель НЕ уверена в ИСХОДНОМ направлении
                        («обучать на убыток»: берём fade проигрышных сетапов);
       "keep_gate"    — fade там, где модель УВЕРЕНА в исходном направлении
                        (контроль-группа: по Ф4 ожидаем ХУЖЕ — модель на v18_fi предиктивна).
     Порог берётся из freqai.min_sharpe (как у боевых, 0.6).

⚠️ ОТКРЫТО (предмет обсуждения «как обучать»): целевая переменная. Сейчас модель предсказывает
   &-fwd_sharpe ИСХОДНОГО направления (наследуется). Для инверсии корректнее отдельный таргет
   «выигрывает ли FADE свой 1:1-барьер» — не включён до согласования (см. журнал §Ф5).
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Optional

from pandas import DataFrame
from freqtrade.strategy import DecimalParameter, IntParameter

from PPRFreqAI_1h_ATR_v18_fi import PPRFreqAI_1h_ATR_v18_fi

logger = logging.getLogger(__name__)

# ⛔ ценз: минимальный потенциал (дистанция entry→TP), доля цены входа
MIN_TP_DIST = 0.006   # 0.6%


class PPRFreqAI_1h_ATR_v18_fi_INV(PPRFreqAI_1h_ATR_v18_fi):
    """Инверсионный v18_fi: fade PPR + RR 1:1 + fade-стоп + конфигурируемый ML-гейт.
    Правки 2026-07-08: тайм-экзит 12h; TP-филл по уровню (intrabar, рыночный при касании,
    через custom_exit_price); ценз потенциала TP ≥ 0.6%."""

    # RR 1:1 (боевой default 2.0)
    rr_ratio = DecimalParameter(0.5, 3.0, default=1.0, decimals=1, space="sell")
    # тайм-экзит 12h (боевой дефолт был 28h)
    max_trade_hours = IntParameter(4, 36, default=12, step=4, space="sell")

    def custom_exit_price(
        self, pair: str, trade: "Any", current_time: datetime, proposed_rate: float,
        current_profit: float, exit_tag: Optional[str] = None, **kwargs,
    ) -> float:
        """TP-филл ПО УРОВНЮ tp_price (рыночный при касании intrabar), а не по close/след.свече."""
        if exit_tag in ("tp_long", "tp_short"):
            info = self.trade_data.get(trade.id)
            if info and info.get("tp_price"):
                return float(info["tp_price"])
        return proposed_rate

    def confirm_trade_entry(
        self, pair: str, order_type: str, amount: float, rate: float,
        time_in_force: str, current_time: datetime, entry_tag: Optional[str],
        side: str, **kwargs,
    ) -> bool:
        """FADE-геометрия (RR по rr_ratio, дефолт 1:1; без ATR):
          TP fade = «бывший стоп» прямого PPR = prev_high/prev_low предыдущей свечи (уровень-магнит):
            fade SHORT (против бычьего): TP = prev_low×(1−off);
            fade LONG  (против медвежьего): TP = prev_high×(1+off).
          reward = |entry − TP|;  SL fade на расстоянии reward/rr_ratio по другую сторону входа
            (rr_ratio=reward:risk; при 1.0 → SL симметричен TP, RR 1:1)."""
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return False
        last = df.iloc[-1]
        entry_price = float(last["close"])
        # RR (reward:risk) из конфига (freqai.rr_override) с фолбэком на параметр;
        # rr<1 → стоп ДАЛЬШЕ TP (rr=0.5 → risk=2×reward, стоп 2:1 к TP).
        rr = float(self.config.get("freqai", {}).get("rr_override", self.rr_ratio.value))
        if side == "long":   # fade медвежьего PPR short → TP = бывший стоп шорта (prev_high, сверху)
            tp_price = float(last["prev_high"]) * (1.0 + self.SL_OFFSET)
            reward = tp_price - entry_price
            sl_price = entry_price - reward / rr
        else:                # fade бычьего PPR long → TP = бывший стоп лонга (prev_low, снизу)
            tp_price = float(last["prev_low"]) * (1.0 - self.SL_OFFSET)
            reward = entry_price - tp_price
            sl_price = entry_price + reward / rr
        risk = reward / rr
        if reward <= 0 or risk <= 0:
            return False
        # ⛔ ценз потенциала: не входить, если дистанция entry→TP < 0.6% цены входа
        if reward / entry_price < MIN_TP_DIST:
            return False
        temp_key = f"{pair}_{side}_{current_time.timestamp()}"
        self.trade_data[temp_key] = {
            "entry_price": entry_price, "sl_price": sl_price, "tp_price": tp_price,
            "risk": risk, "side": side, "entry_time": None,
        }
        logger.info("[INV] %s %s: entry=%.5f TP=%.5f(бывш.стоп) SL=%.5f(RR%.1f)",
                    pair, side, entry_price, tp_price, sl_price, rr)
        return True

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        t = "&-fwd_sharpe"
        if t not in dataframe.columns or "do_predict" not in dataframe.columns:
            return dataframe
        if "ppr_long" not in dataframe.columns:
            return dataframe

        base = dataframe["do_predict"] == 1
        thr = float(self.config.get("freqai", {}).get("min_sharpe", 0.6))
        mode = self.config.get("freqai", {}).get("inv_gate_mode", "raw")

        long_pat = dataframe["ppr_long"]     # исходный бычий сетап → fade = SHORT
        short_pat = dataframe["ppr_short"]   # исходный медвежий сетап → fade = LONG

        if mode == "invert_gate":            # fade проигрышных (модель не уверена в исходном)
            gate_short = long_pat & (dataframe[t] <= thr)
            gate_long = short_pat & (dataframe[t] >= -thr)
        elif mode == "keep_gate":            # контроль: fade уверенных (ожидаем хуже)
            gate_short = long_pat & (dataframe[t] > thr)
            gate_long = short_pat & (dataframe[t] < -thr)
        else:                                # "raw" — fade всех
            gate_short = long_pat
            gate_long = short_pat

        dataframe.loc[base & gate_short, "enter_short"] = 1
        dataframe.loc[base & gate_long, "enter_long"] = 1
        return dataframe
