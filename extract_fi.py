"""P-4c: сбор gain-важности из всех walk-forward моделей прогона p4c_fi (в контейнере)."""
import glob, joblib, pandas as pd
rows = []
for path in sorted(glob.glob("/freqtrade/user_data/models/p4c_fi/sub-train-*/*_model.joblib")):
    m = joblib.load(path)
    names = getattr(m, "feature_names_in_", None)
    if names is None:
        continue
    ts = path.split("sub-train-")[1].split("/")[0]
    rows.append(pd.Series(m.feature_importances_, index=list(names), name=ts))
df = pd.DataFrame(rows)
df.to_csv("/freqtrade/user_data/models/p4c_fi_windows.csv")
mean = df.mean().sort_values(ascending=False)
print("окон:", len(df), "| признаков:", df.shape[1])
print(mean.head(20).to_string())
