"""FI Stage-2 меты K2 (последнее окно solo): топ фич для компактного Stage-2 (B2)."""
import glob
import joblib
import numpy as np

dirs = sorted(glob.glob("/freqtrade/user_data/models/ichimoku1h_k2_solo/sub-train-*"))
mf = glob.glob(dirs[-1] + "/*_model.joblib")
w = joblib.load(mf[0])
cols = [c[2:] for c in w.s2_cols] + [f"PRED:{h}" for h, _, _ in w.head_models]
fi = np.mean([m.feature_importances_ for m in w.stage2], axis=0)
order = np.argsort(-fi)
print("FI Stage-2 (медиа 3 сидов ансамбля, окно", dirs[-1].split("/")[-1], "):")
for i in order:
    print(f"{cols[i]:46s} {fi[i]:.4f}")
