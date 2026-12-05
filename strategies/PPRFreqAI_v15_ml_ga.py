"""ML-only (no pattern filter), fset=ga. Вход на след свече после ML сигнала."""
from PPRFreqAI_v15_base import PPRFreqAI_v15_base

class PPRFreqAI_v15_ml_ga(PPRFreqAI_v15_base):
    PATTERN_CODE = "ml"
    FSET_CODE = "ga"
