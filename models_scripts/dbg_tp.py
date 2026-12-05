"""Подбор: по какому бару и какой цене движок ставит SL/TP — решаем из initial_stop_loss_abs."""
import json, os, sys, zipfile, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eth_clong_tree as T

z = zipfile.ZipFile(os.environ["CELL_ZIP"])
res=[n for n in z.namelist() if n.endswith(".json") and "config" not in n and "market_change" not in n]
d=json.loads(z.read(res[0])); k=list(d["strategy"].keys())[0]
tr=pd.DataFrame(d["strategy"][k]["trades"])
tr["open_date"]=pd.to_datetime(tr["open_date"], utc=True)

df=pd.read_feather(T.DATA); df.index=pd.DatetimeIndex(df["date"])
atr=T.atr_wilder(df)

# подразумеваемая дистанция стопа и подразумеваемый ATR (если множитель 1.5)
implied = (tr["initial_stop_loss_abs"].to_numpy(float) - tr["open_rate"].to_numpy(float))
implied_abs = np.abs(implied)
implied_atr = implied_abs / 1.5
print("первые 6 сделок:")
for i in range(min(6, len(tr))):
    t = tr["open_date"].iloc[i]
    print(f"  {t}  short={tr['is_short'].iloc[i]}  open_rate={tr['open_rate'].iloc[i]:.2f} "
          f"sl_abs={tr['initial_stop_loss_abs'].iloc[i]:.2f}  |Δ|={implied_abs[i]:.2f} "
          f"({implied_abs[i]/tr['open_rate'].iloc[i]*100:.2f}%)  implied_ATR={implied_atr[i]:.3f}")

print("\nсравнение implied_ATR с ATR на разных барах (медиана относительной ошибки, %):")
for shift_h in (0, 1, 2, 3):
    t = tr["open_date"] - pd.Timedelta(hours=shift_h)
    a = atr.reindex(t).to_numpy(float)
    err = np.abs(a - implied_atr)/implied_atr*100
    print(f"  бар open_date−{shift_h}ч: медиана {np.nanmedian(err):7.3f}%  "
          f"доля |err|<1%: {np.nanmean(err<1)*100:5.1f}%")

# то же, но SL считается от close сигнального бара (а не от open_rate)
print("\nесли SL = close(сигнальный бар) ∓ 1.5*ATR(тот же бар):")
for shift_h in (1, 2):
    t = tr["open_date"] - pd.Timedelta(hours=shift_h)
    c = df["close"].reindex(t).to_numpy(float); a = atr.reindex(t).to_numpy(float)
    sl = np.where(tr["is_short"].to_numpy(bool), c + 1.5*a, c - 1.5*a)
    err = np.abs(sl - tr["initial_stop_loss_abs"].to_numpy(float))/tr["initial_stop_loss_abs"].to_numpy(float)*100
    print(f"  сигнальный бар = open_date−{shift_h}ч: медиана ошибки {np.nanmedian(err):7.4f}%  "
          f"доля <0.05%: {np.nanmean(err<0.05)*100:5.1f}%")
