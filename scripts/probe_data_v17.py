"""Проба структуры funding/mark/futures feather для дизайна derivatives-группы."""
import pandas as pd
base = "/root/freqtrade-ai/data/binance/futures"
for kind in ["funding_rate", "mark", "futures"]:
    f = f"{base}/BTC_USDT_USDT-1h-{kind}.feather"
    try:
        d = pd.read_feather(f)
        print(f"[{kind}] cols={list(d.columns)} rows={len(d)} "
              f"range={d['date'].min()}..{d['date'].max()}")
        # показать пример значений (последние 3 строки, числовые колонки)
        num = [c for c in d.columns if c != 'date']
        print("   tail:", d[num].tail(3).to_dict('records'))
    except Exception as e:
        print(f"[{kind}] ERROR {e!r}")
