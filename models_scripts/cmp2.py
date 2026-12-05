"""Дочистка сравнения: корректные корреляции (без NaN) + кросс-проверка «прошёл бы отбор»."""
import json
import numpy as np, pandas as pd
from scipy.stats import spearmanr

D = "/freqtrade/user_data/models/_long_s1"
reg = pd.read_csv(f"{D}/cmp_regime_ic_by_mask.csv")
meta = pd.read_csv(f"{D}/cmp_meta_ic_sides.csv")

print("=== Э1: режим-таргет ОДИН, маска разная — ранговая корреляция IC (попарный dropna) ===")
for a, b in (("any","lng"),("any","sht"),("lng","sht")):
    for yr in ("2024","2025"):
        v = reg[[f"{a}_ic_{yr}", f"{b}_ic_{yr}"]].dropna()
        rho = spearmanr(v.iloc[:,0], v.iloc[:,1]).correlation
        print(f"  {a} vs {b}, {yr}: rho={rho:+.3f}  (n={len(v)})")

print("\n=== Э1b: сколько признаков проходят критерий (знак совпал на 2024/2025) в каждом режиме ===")
for t in ("any","lng","sht"):
    v = reg.dropna(subset=[f"{t}_ic_2024", f"{t}_ic_2025"])
    ok = v[np.sign(v[f"{t}_ic_2024"]) == np.sign(v[f"{t}_ic_2025"])]
    print(f"  маска {t}: знак стабилен у {len(ok)}/{len(v)}; "
          f"медиана min|IC| среди них {ok[[f'{t}_ic_2024',f'{t}_ic_2025']].abs().min(axis=1).median():.4f}; "
          f"топ-15 min|IC| от {ok[[f'{t}_ic_2024',f'{t}_ic_2025']].abs().min(axis=1).nlargest(15).min():.3f} "
          f"до {ok[[f'{t}_ic_2024',f'{t}_ic_2025']].abs().min(axis=1).max():.3f}")

print("\n=== Э2b: мета — насколько сильна сторона по отдельности против склейки ===")
m = meta.dropna(subset=["mlng_mean","msht_mean","blend"])
print(f"  медиана |IC| long-меты {m['mlng_mean'].abs().median():.4f}; "
      f"short-меты {m['msht_mean'].abs().median():.4f}; склейки {m['blend'].abs().median():.4f}")
print(f"  топ-16 по |IC|: long от {m['mlng_mean'].abs().nlargest(16).min():.3f}, "
      f"short от {m['msht_mean'].abs().nlargest(16).min():.3f}, "
      f"склейка от {m['blend'].abs().nlargest(16).min():.3f}")
anti = m[np.sign(m["mlng_mean"]) != np.sign(m["msht_mean"])]
print(f"  антисимметричных всего {len(anti)}/{len(m)}; из них |IC|>0.05 хотя бы на одной стороне: "
      f"{int((anti[['mlng_mean','msht_mean']].abs().max(axis=1) > 0.05).sum())}")

print("\n=== Э3b: прошли бы наборы ЧУЖОЙ критерий? ===")
cfg = json.load(open("/freqtrade/user_data/configs/ichimoku_hyp/ichimoku1h_rr25am70_solo.json"))
sets = {"leader_s2": cfg["freqai"]["cascade_params"]["s2_features"]}
sets["long_s2"] = json.load(open("/freqtrade/user_data/configs/ichimoku_hyp/ichi_clong_c1_solo.json"))["freqai"]["cascade_params"]["s2_features"]
sets["short_s2"] = json.load(open(f"{D}/s2_features_short.json"))
mi = meta.set_index("feature")
for name, feats in sets.items():
    f = [x for x in feats if x in mi.index]
    lo = mi.loc[f]
    lng_ok = ((np.sign(lo["mlng_ic_2024"]) == np.sign(lo["mlng_ic_2025"])) & (lo[["mlng_ic_2024","mlng_ic_2025"]].abs().min(axis=1) >= 0.0348)).sum()
    sht_ok = ((np.sign(lo["msht_ic_2024"]) == np.sign(lo["msht_ic_2025"])) & (lo[["msht_ic_2024","msht_ic_2025"]].abs().min(axis=1) >= 0.0462)).sum()
    print(f"  {name:11s} (n={len(f)}): прошли бы long-критерий {lng_ok}, short-критерий {sht_ok}")
