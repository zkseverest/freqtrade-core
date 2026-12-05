"""
PPRFreqAI_1h_ATR_v17 — SHARPE-TRIGGER цикл (таргет ТОЛЬКО &-fwd_sharpe)
=======================================================================

Наследование: PPRFreqAI_1h_ATR_v17 → PPRFreqAI_1h_ATR_v16 → v15 → v9 (807 строк)

⚠️ Отличие от v16: v17 по умолчанию **sharpe-only** (use_tp_target=False).
   v16 был tp-центричным (default use_tp_target=True); v17 — отдельный цикл
   ИСКЛЮЧИТЕЛЬНО на Шарп-триггере.

Что наследуется от v16 (без изменений):
- set_freqai_targets: при use_tp_target=False считает ТОЛЬКО &-fwd_sharpe
  (Шарп возвратов на следующих N барах, знак=направление, на ВСЕХ барах)
- feature_engineering_standard: группа strategy_metrics (vov/sharpe/sortino/kurt/
  skew/win_rate/gain_pain) — топ-FI предикторы Шарпа
- populate_entry_trend: sharpe-only режим:
    Long:  ppr_long  AND &-fwd_sharpe > +min_sharpe_long  AND do_predict=1
    Short: ppr_short AND &-fwd_sharpe < −min_sharpe_short AND do_predict=1
- lookahead-fix (4h/1d resample+shift1), PPR-паттерн из populate_indicators

Уроки из v16 (зашиты в дизайн цикла, см. журнал PPRFreqAI_1h_ATR_v17.md):
- seed ОБЯЗАТЕЛЕН (seed=42) — иначе результат невоспроизводим (разброс ×4)
- Валидация на ДЛИННОМ периоде (4 мес вводят в заблуждение)
- wallet достаточный (5000) — иначе заморозка торговли при сливе искажает метрики
- DD-контроль: плечо ×10 + неогр. ATR-стоп → катастрофа; тестировать ↓плечо
- Устойчивые пары Шарпа (из v16 ES-свипа): TAO, HBAR, XRP

Конфиг (ключи freqai):
   "use_tp_target": false,        # ← v17 default
   "use_sharpe_target": true,
   "entry_params": {"min_sharpe_long": 0.5, "min_sharpe_short": 0.5},
   "trade_leverage": 5.0,         # ↓ от 10 для DD-контроля
   "model_training_parameters": {..., "seed": 42}
"""

from __future__ import annotations

from typing import Any, Dict

from PPRFreqAI_1h_ATR_v16 import PPRFreqAI_1h_ATR_v16


class PPRFreqAI_1h_ATR_v17(PPRFreqAI_1h_ATR_v16):
    """v17: sharpe-only цикл (наследует всю механику v16, меняет дефолт на Шарп)."""

    def __init__(self, config: Dict[str, Any] = None) -> None:
        super().__init__(config)
        _fr = self.config.get("freqai", {})
        # v17 ПО УМОЛЧАНИЮ sharpe-only (в отличие от v16 default use_tp_target=True).
        # Конфиг по-прежнему может переопределить.
        self.use_tp_target: bool = bool(_fr.get("use_tp_target", False))
        self.use_sharpe_target: bool = bool(_fr.get("use_sharpe_target", True))
