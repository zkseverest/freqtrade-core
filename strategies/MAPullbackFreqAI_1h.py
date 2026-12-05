"""
MAPullbackFreqAI_1h — трендследящий ML-вход «откат к EMA50» (НЕ-PPR) + ATR/SuperTrend-выход.
============================================================================================

ОТКРЫТИЕ (вынесено из исследования TC §15, журнал PPRFreqAI_1h_ATR_TC_traj_slope.md §15–§15.3).
Самостоятельный кандидат в стратегию: вход НЕ по PPR (разворот), а по ТРЕНДУ — присоединение
на откате к скользящей средней. Фильтруется ML-моделью traj_slope (reuse моделей F0nf, без переобучения).

Наследование: MAPullbackFreqAI_1h → PPRFreqAI_TC_F0nf_noPPR → PPRFreqAI_TC_F0nf → … (цепочка F0nf).
Фичи/таргеты НАСЛЕДУЮТСЯ без изменений → модели tcf0nf_s4 / tcf0nf_d5 переиспользуются (RT=0).
Эта стратегия лишь фиксирует ИДЕНТИЧНОСТЬ: entry_mode = ma_pullback по умолчанию.

── Вход ma_pullback (трендследящий) ────────────────────────────────────────────────────────
  bull = EMA50 > EMA200 (восходящий тренд), bear = EMA50 < EMA200.
  long  = bull & (low  < EMA50) & (close > EMA50)   # откат к EMA50 фитилём вниз, закрытие выше → выкуп
  short = bear & (high > EMA50) & (close < EMA50)    # зеркально
  + ML-гейт: do_predict==1 & знак &-fwd_sharpe (traj_slope), |·| > min_sharpe (t0)
  + D5: regime-гейт (regime_persistence: прямой / инверсия)
  Низкий WR (30–40%), прибыль за счёт высокого RR («let winners run по тренду»).

── Выход (свипнут в §15.1–§15.3) ───────────────────────────────────────────────────────────
  Фикс ATR-барьер: SL = 1×ATR, TP = RR×ATR (entry_params.{sl_atr,tp_atr}). RR3 — оптимум.
  Альтернатива: 2-фазный SuperTrend (use_supertrend=true): Фаза 1 до RR×ATR-TP → при подтверждении ST
  Фаза 2 (breakeven-floor + ST-трейлинг). Лучше при позднем триггере (tp_atr=2.5), но фикс-RR не превзошёл.

── Лучшие конфиги по модели (5 пар TC, 2025; см. §15.3) ────────────────────────────────────
  s4  : t0=0.03, RR3              → Calmar 14.5, Profit 21.8%, DD 7.9%, PF 1.24
  d5  : t0=0.05, RR4              → Calmar 16.2, Profit 14.3%, DD 4.6%, PF 1.23
  i90 : t0=0.05, RR3 (или ST@2.5R)→ Calmar 22.6 (ST 21.2, DD 2.5%), PF 1.44

ВАЖНО: вход ортогонален по таймингу к DT-A/PPR (Jaccard входов = 0.000) — в портфель уместен,
но НЕ сильный диверсификатор (связка с DT-A не поднимает Calmar выше DT-A). Главная гипотеза —
сетап вероятно сильнее на ДРУГИХ парах: проверить на шаге расширения универсума.
"""
from __future__ import annotations

from typing import Any, Dict

from PPRFreqAI_TC_F0nf_noPPR import PPRFreqAI_TC_F0nf_noPPR


class MAPullbackFreqAI_1h(PPRFreqAI_TC_F0nf_noPPR):
    """Трендследящий ML-вход «откат к EMA50» + ATR/SuperTrend-выход (reuse моделей F0nf, RT=0)."""

    def __init__(self, config: Dict[str, Any] = None) -> None:
        super().__init__(config)
        # Идентичность стратегии: по умолчанию ma_pullback (можно переопределить entry_params.entry_mode).
        _ep = (self.config.get("freqai", {}) or {}).get("entry_params", {}) or {}
        self.entry_mode = str(_ep.get("entry_mode", "ma_pullback")).lower()
