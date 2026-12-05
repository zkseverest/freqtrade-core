from pathlib import Path
import pandas as pd

def load_feather(
    userdata_dir: str,
    exchange: str,
    pair: str,
    timeframe: str,
    candle_type: str = "futures",
    timerange: str = None,
) -> pd.DataFrame:
    """
    Загружает свечи freqtrade.
    Пример пути: user_data/data/binance/futures/BTC_USDT_USDT-1h-futures.feather
    """
    pair_file = pair.replace("/", "_").replace(":", "_")
    base = Path(userdata_dir) / "data" / exchange
    if candle_type == "futures":
        path = base / "futures" / f"{pair_file}-{timeframe}-futures.feather"
    else:
        path = base / f"{pair_file}-{timeframe}.feather"
    df = pd.read_feather(path)
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.set_index("date").sort_index()
    
    if timerange:
        start, end = timerange.split("-")
        if start:
            df = df.loc[start:]
        if end:
            df = df.loc[:end]
    
    return df[["open", "high", "low", "close", "volume"]]