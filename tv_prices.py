"""TradingView daily price files for the Strategy Lab: one CSV per market in data_tradingview/, fetched with tradingview/tv_fetch.py (TradingView's own data feed, standard library only),
read back as the OHLC frames the engine uses. The Lab and the lean app can take their prices from these files instead of Yahoo Finance ("Price source" in the sidebar).

    python tv_prices.py                      # fetch every market (about 2 minutes)
    python tv_prices.py Gold Cocoa           # only these
    python tv_prices.py --desktop            # also copy the CSVs to a folder on the Desktop

The files are what TradingView's anonymous (logged-out) feed gives: DELAYED futures data, the longest daily history it has, no volume for most markets. Stock indices use the index, commodities and
the Nasdaq/Dow/Russell... see MARKETS: the instrument type matches what the Lab got from Yahoo (indices as indices, commodities as front-month continuous futures)."""
import csv
import importlib.util
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data_tradingview")
MANIFEST = os.path.join(DATA_DIR, "_sources.csv")
REMOVED_DIR = os.path.join(DATA_DIR, "removed_monthly_bars")      # the monthly bars cut out of each file (kept for reference, never read by the Lab)

# Strategy Lab market -> TradingView symbol (the same kind of instrument as the Lab's Yahoo ticker: indices as indices, commodities as front-month continuous futures)
MARKETS = {
    "SP500": "TVC:SPX",              # Yahoo ^GSPC
    "Gold": "COMEX:GC1!",            # GC=F
    "Silver": "COMEX:SI1!",          # SI=F
    "Nasdaq": "NASDAQ:NDX",          # ^NDX
    "Bitcoin": "BITSTAMP:BTCUSD",    # BTC-USD
    "Ger40": "TVC:DAX",              # ^GDAXI
    "Platinum": "NYMEX:PL1!",        # PL=F
    "Palladium": "NYMEX:PA1!",       # PA=F
    "Copper": "COMEX:HG1!",          # HG=F
    "Nikkei225": "TVC:NI225",        # ^N225
    "Russell2000": "TVC:RUT",        # ^RUT
    "Dow": "TVC:DJI",                # ^DJI
    "CrudeOil": "NYMEX:CL1!",        # CL=F
    "Corn": "CBOT:ZC1!",             # ZC=F
    "Cocoa": "ICEUS:CC1!",           # CC=F
    # Stocks (added 2026-11-17): TradingView's own feed, daily bars adjusted for SPLITS (the same adjustment Yahoo's "Close" has; dividends are NOT in the prices, so Coca-Cola and JPMorgan
    # understate their total return by their dividend yield). The longest history TradingView has for each: Coca-Cola 1962, JPMorgan 1969, Apple 1980, Amazon 1997, Nvidia 1999, Robinhood 2021 (listed July 2021).
    "Apple": "NASDAQ:AAPL",          # AAPL
    "CocaCola": "NYSE:KO",           # KO
    "Nvidia": "NASDAQ:NVDA",         # NVDA
    "Amazon": "NASDAQ:AMZN",         # AMZN
    "JPMorgan": "NYSE:JPM",          # JPM
    "Robinhood": "NASDAQ:HOOD",      # HOOD
    # More stocks (added 2026-11-19), large US companies of every kind (winners and laggards, not picked on results), for trying different BUCKETS of stocks (STOCK_BUCKETS below). Same feed, same
    # split adjustment, no dividends in the prices.
    "Microsoft": "NASDAQ:MSFT",    # MSFT
    "Alphabet": "NASDAQ:GOOGL",    # GOOGL
    "Meta": "NASDAQ:META",         # META
    "Tesla": "NASDAQ:TSLA",        # TSLA
    "Netflix": "NASDAQ:NFLX",      # NFLX
    "Intel": "NASDAQ:INTC",        # INTC
    "AMD": "NASDAQ:AMD",           # AMD
    "Qualcomm": "NASDAQ:QCOM",     # QCOM
    "Micron": "NASDAQ:MU",         # MU
    "Broadcom": "NASDAQ:AVGO",     # AVGO
    "TexasInstruments": "NASDAQ:TXN", # TXN
    "BankOfAmerica": "NYSE:BAC",   # BAC
    "GoldmanSachs": "NYSE:GS",     # GS
    "MorganStanley": "NYSE:MS",    # MS
    "WellsFargo": "NYSE:WFC",      # WFC
    "Citigroup": "NYSE:C",         # C
    "Visa": "NYSE:V",              # V
    "Exxon": "NYSE:XOM",           # XOM
    "Chevron": "NYSE:CVX",         # CVX
    "ConocoPhillips": "NYSE:COP",  # COP
    "Schlumberger": "NYSE:SLB",    # SLB
    "JohnsonJohnson": "NYSE:JNJ",  # JNJ
    "Pfizer": "NYSE:PFE",          # PFE
    "Merck": "NYSE:MRK",           # MRK
    "UnitedHealth": "NYSE:UNH",    # UNH
    "EliLilly": "NYSE:LLY",        # LLY
    "AbbVie": "NYSE:ABBV",         # ABBV
    "ProcterGamble": "NYSE:PG",    # PG
    "PepsiCo": "NASDAQ:PEP",       # PEP
    "Walmart": "NASDAQ:WMT",       # WMT
    "Costco": "NASDAQ:COST",       # COST
    "McDonalds": "NYSE:MCD",       # MCD
    "Caterpillar": "NYSE:CAT",     # CAT
    "Boeing": "NYSE:BA",           # BA
    "GeneralElectric": "NYSE:GE",  # GE
    "LockheedMartin": "NYSE:LMT",  # LMT
    "Honeywell": "NASDAQ:HON",     # HON
    "HomeDepot": "NYSE:HD",        # HD
    "Nike": "NYSE:NKE",            # NKE
    "Starbucks": "NASDAQ:SBUX",    # SBUX
    "Disney": "NYSE:DIS",          # DIS
    "Ford": "NYSE:F",              # F
    "Verizon": "NYSE:VZ",          # VZ
    "ATT": "NYSE:T",               # T
    "NextEra": "NYSE:NEE",         # NEE
    "Coinbase": "NASDAQ:COIN",     # COIN
    "Palantir": "NASDAQ:PLTR",     # PLTR
}
# BUCKETS of stocks for the market pickers: a quick way to select a group (a stock can be in two buckets). Every stock of the Lab is in at least one.
STOCK_BUCKETS = {
    "Big tech": ("Apple", "Microsoft", "Alphabet", "Amazon", "Meta", "Nvidia", "Tesla", "Netflix"),
    "Semiconductors": ("Nvidia", "Intel", "AMD", "Qualcomm", "Micron", "Broadcom", "TexasInstruments"),
    "Banks and finance": ("JPMorgan", "BankOfAmerica", "GoldmanSachs", "MorganStanley", "WellsFargo", "Citigroup", "Visa"),
    "Energy": ("Exxon", "Chevron", "ConocoPhillips", "Schlumberger"),
    "Healthcare": ("JohnsonJohnson", "Pfizer", "Merck", "UnitedHealth", "EliLilly", "AbbVie"),
    "Consumer staples": ("CocaCola", "ProcterGamble", "PepsiCo", "Walmart", "Costco", "McDonalds"),
    "Industrials and defense": ("Caterpillar", "Boeing", "GeneralElectric", "LockheedMartin", "Honeywell"),
    "Consumer and retail": ("HomeDepot", "Nike", "Starbucks", "Disney", "Ford"),
    "Telecom and utilities": ("Verizon", "ATT", "NextEra"),
    "High growth": ("Robinhood", "Coinbase", "Palantir", "Tesla"),
}
STOCKS = tuple(dict.fromkeys(name for names in STOCK_BUCKETS.values() for name in names))      # the stock markets (the rest are futures and indices); leverage.py applies its margin loan to these
EXTRAS = {"SP500_futures_ES1": "CME_MINI:ES1!"}      # fetched and exported too, not used as a Lab market

# The Lab uses a market only from this date (the files themselves keep everything). Bitcoin: TradingView's file starts in 2011 when it cost $5-$900, and a backtest with per-contract futures fees
# then needs hundreds of thousands of contracts for one position (one 2012 trade paid $281,000 in fees on a $24,000 position and sank the account). 2014-09-17 is where the Yahoo series the Lab
# used before starts, so results stay comparable.
# Apple and JPMorgan: TradingView's first years are close-only bars (open = high = low = close on every day: Apple until 1982-11-09, JPMorgan until 1973-01-24), where an ATR or a stop level
# does not mean what it should (the same reason lab_data.py drops such years). The Lab starts them on the first day with a real high and low; the files keep everything.
LAB_START = {"Bitcoin": "2014-09-17", "Apple": "1982-11-10", "JPMorgan": "1973-01-26",
             # the stocks added 2026-11-19 whose first years are close-only too (open = high = low = close for runs of 10+ days): the day after the last such run in their first 4000 bars. Most NYSE
             # stocks start 1968 with close-only bars until the exchange's real highs and lows begin in December 1972.
             "Intel": "1982-10-04", "AMD": "1979-10-15", "Micron": "1984-08-07", "TexasInstruments": "1972-12-14", "BankOfAmerica": "1979-06-05", "WellsFargo": "1972-12-14",
             "ConocoPhillips": "1972-12-14", "Schlumberger": "1972-12-14", "Pfizer": "1972-12-14", "UnitedHealth": "1985-09-03", "EliLilly": "1972-12-14", "PepsiCo": "1972-12-14",
             "Walmart": "1972-12-14", "HomeDepot": "1983-02-08", "Nike": "1982-10-04", "Ford": "1971-01-04", "NextEra": "1972-12-14"}


def _fetcher():
    """tv_fetch.py, from this folder or from tradingview/ (loaded by path: it is a script, not a package)."""
    for path in (os.path.join(ROOT, "tv_fetch.py"), os.path.join(ROOT, "tradingview", "tv_fetch.py")):
        if os.path.exists(path):
            spec = importlib.util.spec_from_file_location("tv_fetch", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    raise FileNotFoundError("tv_fetch.py not found next to tv_prices.py or in tradingview/")


def first_daily_position(days, window: int = 60, max_gap: int = 7) -> int:
    """`days`: the bars' dates as whole day numbers, ascending. Returns the position of the first bar that starts a sustained daily stretch (the next `window` gaps are all `max_gap` days or less).
    Everything before it is the sparse part: TradingView's S&P 500 has about one point a month until 1949, not daily bars. 0 when the series is daily from its first bar (or too short to tell)."""
    gaps = np.diff(np.asarray(days, dtype="int64"))
    if len(gaps) < window:
        return 0
    running = np.concatenate([[0], np.cumsum(gaps > max_gap)])
    daily_from = np.flatnonzero(running[window:] - running[:-window] == 0)
    return int(daily_from[0]) if len(daily_from) else 0


def file_for(market: str) -> str:
    return os.path.join(DATA_DIR, f"{market}.csv")


def has(market: str) -> bool:
    return market in MARKETS and os.path.exists(file_for(market))


def load(market: str, start=None, end=None, lab: bool = True) -> pd.DataFrame:
    """The market's daily bars as an OHLC frame indexed by trading date. A futures bar is stamped with its session START (the evening before, 22:00 or 23:00 UTC), so the date is taken two hours later:
    the bar of the session that ENDS on a day carries that day's date, like Yahoo's. Index bars (opening 13:30 / 14:30 UTC and so on) keep their own date.
    lab=True (the default) starts a market no earlier than LAB_START says; lab=False does not apply LAB_START. Bars before the first sustained daily stretch (monthly points) are always left out."""
    df = pd.read_csv(file_for(market))
    cut = first_daily_position((df["unix"].astype("int64").to_numpy() + 2 * 3600) // 86400)      # monthly bars never reach a run, even from an old file
    df = df.iloc[cut:]
    index = pd.DatetimeIndex(pd.to_datetime(df["unix"].astype("int64") + 2 * 3600, unit="s")).normalize()
    out = pd.DataFrame({"Open": df["open"].to_numpy(float), "High": df["high"].to_numpy(float), "Low": df["low"].to_numpy(float), "Close": df["close"].to_numpy(float)}, index=index)
    out.index.name = "Date"
    out = out[~out.index.duplicated(keep="last")].sort_index()
    first = LAB_START.get(market) if lab else None
    if first is not None:
        start = pd.Timestamp(first) if start is None else max(pd.Timestamp(start), pd.Timestamp(first))
    if start is not None:
        out = out.loc[pd.Timestamp(start):]
    if end is not None:
        out = out.loc[:pd.Timestamp(end)]
    return out


def manifest() -> pd.DataFrame:
    cols = ["market", "requested", "resolved", "bars", "first", "last", "delay_min", "fetched_at", "monthly_removed"]
    return pd.read_csv(MANIFEST).reindex(columns=cols) if os.path.exists(MANIFEST) else pd.DataFrame(columns=cols)


def save_removed(market: str, removed: dict, tv=None):
    """Keeps the monthly bars cut out of a market's file in REMOVED_DIR (one CSV per market); deletes an old copy when nothing was cut this time."""
    path = os.path.join(REMOVED_DIR, f"{market}.csv")
    if not removed:
        if os.path.exists(path):
            os.remove(path)
        return
    os.makedirs(REMOVED_DIR, exist_ok=True)
    (tv or _fetcher()).write_csv(path, removed)


def strip_file(market: str) -> int:
    """Cuts the monthly bars out of an ALREADY DOWNLOADED file in place (the cut bars go to REMOVED_DIR). Returns how many were cut (0 = the file was already daily)."""
    path = file_for(market)
    df = pd.read_csv(path)
    cut = first_daily_position((df["unix"].astype("int64").to_numpy() + 2 * 3600) // 86400)
    if cut == 0:
        return 0
    os.makedirs(REMOVED_DIR, exist_ok=True)
    df.iloc[:cut].to_csv(os.path.join(REMOVED_DIR, f"{market}.csv"), index=False)
    df.iloc[cut:].to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)
    table = manifest()
    if market in set(table["market"]):
        kept = df.iloc[cut:]
        table.loc[table["market"] == market, ["bars", "first"]] = [len(kept), str(pd.Timestamp(int(kept["unix"].iloc[0]) + 2 * 3600, unit="s").date())]
        table.loc[table["market"] == market, "monthly_removed"] = cut
        table.to_csv(MANIFEST, index=False)
    return cut


def update(market: str, symbol: str = None, log=print) -> dict:
    """Fetches one market's whole daily history and replaces its file. Returns the manifest row; raises on failure (the old file is kept)."""
    symbol = symbol or MARKETS.get(market) or EXTRAS[market]
    tv = _fetcher()
    bars, info, feed = tv.fetch_history(symbol, "1D", 1_000_000, "regular", log=lambda *_: None)
    feed.close()
    if not bars:
        raise RuntimeError(f"{market}: no bars came back for {symbol}")
    times = sorted(bars)
    cut = first_daily_position((np.array(times, dtype="int64") + 2 * 3600) // 86400)           # the monthly bars at the start (S&P 500 before 1950) are cut out, not saved
    removed = {t: bars[t] for t in times[:cut]}
    bars = {t: bars[t] for t in times[cut:]}
    os.makedirs(DATA_DIR, exist_ok=True)
    save_removed(market, removed, tv)
    path = file_for(market)
    tv.write_csv(path + ".tmp", bars)
    os.replace(path + ".tmp", path)
    delay = info.get("delay_seconds") or 0
    row = {"market": market, "requested": symbol, "resolved": info.get("full_name") or symbol, "bars": len(bars), "first": tv.iso(min(bars))[:10], "last": tv.iso(max(bars))[:10],
           "delay_min": int(delay) // 60, "fetched_at": time.strftime("%Y-%m-%d %H:%M"), "monthly_removed": len(removed)}
    table = manifest()
    table = pd.concat([table[table["market"] != market], pd.DataFrame([row])], ignore_index=True)
    table.to_csv(MANIFEST, index=False)
    log(f"{market}: {row['bars']} bars {row['first']} -> {row['last']}  ({row['resolved']}" + (f", delayed {row['delay_min']} min" if row["delay_min"] else "")
        + (f", {len(removed)} monthly bars cut out" if removed else "") + ")")
    return row


def update_all(markets=None, include_extras: bool = True, log=print, pause: float = 1.0) -> list:
    """Fetches every market (or the given ones) one after the other; a market that fails is reported and the others carry on. Returns the manifest rows and a list of failures."""
    names = list(markets) if markets else list(MARKETS) + (list(EXTRAS) if include_extras else [])
    rows, failures = [], []
    for name in names:
        try:
            rows.append(update(name, log=log))
        except Exception as e:                                      # one market failing must not stop the others
            failures.append((name, str(e)))
            log(f"{name}: FAILED - {e}")
        time.sleep(pause)
    return rows, failures


def export_to(folder: str) -> list:
    """Copies every CSV (and the manifest) to `folder`. Returns the file names copied."""
    os.makedirs(folder, exist_ok=True)
    copied = []
    for name in sorted(os.listdir(DATA_DIR)):
        if name.endswith(".csv"):
            shutil.copy2(os.path.join(DATA_DIR, name), os.path.join(folder, name))
            copied.append(name)
    return copied


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    unknown = [a for a in args if a not in MARKETS and a not in EXTRAS]
    if unknown:
        sys.exit(f"Unknown market(s): {', '.join(unknown)}. Markets: {', '.join(list(MARKETS) + list(EXTRAS))}")
    done, failed = update_all(args or None)
    if "--desktop" in sys.argv:
        desktop = os.path.join(os.path.expanduser("~"), "Desktop", "tradingview_data")
        print(f"Copied {len(export_to(desktop))} files to {desktop}")
    print(f"{len(done)} markets fetched, {len(failed)} failed.")
    sys.exit(1 if failed else 0)
