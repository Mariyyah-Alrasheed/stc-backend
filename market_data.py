import io
import threading
import time

import pandas as pd
import requests
import yfinance as yf

# Yahoo Finance rate-limits shared cloud hosts, so every endpoint reads
# prices through this module: one download per company, cached in memory,
# with Stooq as a fallback source when Yahoo refuses the request.

CACHE_TTL_SECONDS = 60 * 60
HISTORY_START = "2024-01-01"

_cache = {}
_lock = threading.Lock()


def _flatten(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


def _from_yahoo(company):
    df = yf.download(company, start=HISTORY_START, progress=False, auto_adjust=True)
    df = _flatten(df)
    if df.empty or "Close" not in df.columns:
        raise ValueError("Yahoo Finance returned no data")
    return df


def _from_stooq(company):
    url = f"https://stooq.com/q/d/l/?s={company.lower()}.us&i=d"
    resp = requests.get(url, timeout=20)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text), parse_dates=["Date"], index_col="Date")
    df = df[df.index >= HISTORY_START]
    if df.empty or "Close" not in df.columns:
        raise ValueError("Stooq returned no data")
    return df


def get_history(company, start_date=HISTORY_START):
    """Daily price history (Close, Volume, ...) for a ticker from start_date."""
    company = company.upper()
    with _lock:
        cached = _cache.get(company)
        if cached and time.time() - cached[0] < CACHE_TTL_SECONDS:
            df = cached[1]
        else:
            df = None
            errors = []
            for source in (_from_yahoo, _from_stooq):
                try:
                    df = source(company)
                    break
                except Exception as e:  # try the next source
                    errors.append(f"{source.__name__}: {e}")
            if df is None:
                if cached:  # serve stale data rather than fail
                    df = cached[1]
                else:
                    raise RuntimeError("Could not fetch stock data (" + "; ".join(errors) + ")")
            else:
                _cache[company] = (time.time(), df)
    return df[df.index >= pd.Timestamp(start_date)].copy()
