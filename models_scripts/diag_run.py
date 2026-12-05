"""Запуск бэктеста с перехватом проверки списка признаков — печатает РЕАЛЬНЫЙ diff."""
import sys
from freqtrade.freqai.freqai_interface import IFreqaiModel

_orig = IFreqaiModel.check_if_feature_list_matches_strategy


def patched(self, dk):
    cur = list(dk.training_features_list)
    old = list(dk.data.get("training_features_list", []))
    if cur != old:
        print("=== DIFF ===", flush=True)
        print("текущих:", len(cur), "в модели:", len(old), flush=True)
        print("только текущие:", [c for c in cur if c not in old][:20], flush=True)
        print("только в модели:", [c for c in old if c not in cur][:20], flush=True)
        if len(cur) == len(old):
            for i, (a, b) in enumerate(zip(cur, old)):
                if a != b:
                    print("порядок расходится на позиции", i, a, "!=", b, flush=True)
                    break
    return _orig(self, dk)


IFreqaiModel.check_if_feature_list_matches_strategy = patched

sys.argv = ["freqtrade", "backtesting",
            "--config", "/freqtrade/user_data/configs/ichimoku_hyp/ichi_clong_c1_2024.json",
            "--strategy", "IchimokuFreqAI_1h_ETH",
            "--freqaimodel", "CascadeIchimokuXGB", "--timeframe", "1h"]
from freqtrade.main import main
main()
