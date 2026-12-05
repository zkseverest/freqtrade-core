"""v16 FP (focused_plus, 14 фич) с PPR mask. Используется для h=8 и h=24."""
from PPRFreqAI_v15_base import PPRFreqAI_v15_base


class PPRFreqAI_v16_ppr_fp(PPRFreqAI_v15_base):
    PATTERN_CODE = "ppr"
    FSET_CODE = "fp"
