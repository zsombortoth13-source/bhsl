"""THE BASELINE TEST: the default settings of every UI (the lean Monthly-high lab and the Strategy Lab), in one place.

A walk-forward started without touching any setting runs exactly this test. Its result (28 Nov 2026: full-size units, and the two lowest stop / take-profit multipliers out of the search): CAGR 24.0%, maximum drawdown -59.6%,
Sharpe 0.89, final equity $143,179,623,800, 14 windows, 13 of them positive. Seed 42 is the BEST of five seeds (7, 123, 43, 44 gave 22.1, 19.8, 21.7, 23.6% a year; the middle of the five is 22.1%).
The documents in docs/ describe it and prove it. Change a number here and both UIs follow (the walk-forward result will of course change too).

Markets            the nine below (the Strategy Lab has twenty-one: fifteen futures and index markets and six stocks; these nine are the ones the baseline uses)
Prices             TradingView daily files (data_tradingview/), from 1951-01-01
Test start         1951-01-01 too (the backtest's "Test from" and the optimizer's "Optimize from"): each market trades from its own first price bar, so a market whose file starts later
                   (Bitcoin 2014) simply joins later. The apps print which market starts last, to start the test only from when every market can be traded.
Account           $100,000, Interactive Brokers futures costs, micro contracts (whole contracts: the nearest number, at least one), margin calls on
Risk               1% of the account per unit. No other limit than the free margin: a unit whose full margin the account cannot fund is skipped, never bought smaller
Walk-forward       10-year rolling train window, 5-year test window, 40 Optuna trials per window ranked by CAGR, 3-year warm start, middle-of-top-N off, seed 42
Strategy           the eight monthly-high numbers below, all searched over the candidate lists below"""

MARKETS = ["SP500", "Gold", "Silver", "Nasdaq", "Bitcoin", "Ger40", "Dow", "Nikkei225", "Russell2000"]
PRICE_SOURCE = "tradingview"
HISTORY_START = "1951-01-01"
START_DATE = "1951-01-01"       # the backtest's "Test from" and the optimizer's "Optimize from" (and the TradingView scripts' "Start trading from"): trading starts here, indicators use the history before it

ACCOUNT = 100_000.0
CONTRACT_SIZE = "micro"
MARGIN_CALLS = True
TAKE_MIN_ONE = True
TAKE_MIN_MAX_RISK_PCT = 0.0        # risk limit of the forced one-contract unit, % of the account; 0 = no limit (the baseline has none, so its numbers are what they were)
# No margin slice, per-market notional cap or open-risk cap since 27 Nov 2026: only the account's free margin limits a unit, and a unit it cannot fund is skipped. Whole contracts are rounded to the nearest.
RISK_PER_UNIT_PCT = 1.0
MAX_UNITS_PER_TREND = 0            # the most units one trend may hold (the first entry counts as 1, so 1 = no pyramiding); 0 = no limit (the baseline has none, so its numbers are what they were)

# THE $10,000 SETUP: the button in both apps (a preset, not a default: nothing changes until it is pressed). It is the five-market setup of the $10,000 study (research/ten_k_account/, rerun 27 Nov 2026):
# five markets picked for how little cash one contract needs (not for past returns), nano contracts, at most 2 units per market, a single contract that is more than the risk asked for may risk at most
# 3% of the account. The eight strategy numbers go back to MH_VALUES, the risk per unit to 1%; Allocation and Leverage are switched off.
# What the study measured is in TEN_K_STUDY, the one text both apps show.
TEN_K_MARKETS = ["SP500", "Gold", "Bitcoin", "Dow", "Russell2000"]
TEN_K = {"capital": 10_000.0, "contract_size": "nano", "margin_calls": True, "take_min_one": True, "take_min_max_risk_pct": 3.0, "risk_per_unit_pct": 1.0, "max_units": 2}
TEN_K_BUTTON = "Set up for $10,000 (5 markets)"
TEN_K_STUDY = ("Sets S&P 500, Gold, Bitcoin, Dow and Russell 2000, a $10,000 account, Interactive Brokers nano contracts, margin calls on, 'at least one contract' with a 3% risk limit, 2 units per market, "
               "1% risk per unit (a target one contract usually cannot meet on $10,000 today), the default strategy numbers, and switches Allocation and Leverage off. "
               "Test of 28 Nov 2026 (5-year stretches started every quarter 1990-2021, contracts at today's dollar size): with these numbers never short of maintenance margin, lowest value $7,235, "
               "12.5% ended below $10,000; with the walk-forward's own settings (3 seeds) never short, 11% of starts fell below $7,500, lowest $5,553, 10% ended below $10,000. "
               "A replay of past price moves, not a promise. Reloading the page brings the normal settings back.")
TEN_K_LOADED = ("$10,000 setup loaded. At today's prices one contract usually risks more than 1% of $10,000 at its stop (13 Nov 2026: Russell 1.2%, Bitcoin 1.5%, Dow 1.7%, S&P 500 2.4%, gold 6.0%), "
                "so most units are a single contract and what really limits each one is the 3% rule (gold is skipped while it is over it). Backtests of old years "
                "trade contracts that were smaller than today's, so they size positions more finely than 10,000 dollars can today.")

TRAIN_YEARS = 10
TEST_YEARS = 5
TRIALS = 40
RANK_METRIC = "cagr"
SEARCH_METHOD = "optuna"
ANCHORED = False
WARM_START = True
PICK_MIDDLE = False
TOP_N = 10
SEED = 42

# the eight numbers of the monthly-high strategy: the value used when a number is not searched, and the candidate list the search draws from
# 28 Nov 2026 (the user): the two lowest multipliers of each were taken out of the search: stop 1.5 and 2, take-profit 3 and 6
MH_VALUES = {"mh_sma_period": 200, "mh_min_age": 20, "mh_max_age": 365, "entry_buffer_n_mult": 0.0, "n_atr_period": 185, "stop_n_mult": 6.0, "tp_atr_period": 185, "tp_n_mult": 30.0}
MH_CANDIDATES = {"mh_sma_period": "100, 150, 200, 250, 300", "mh_min_age": "10, 15, 20, 30, 40, 60", "mh_max_age": "120, 180, 250, 365, 500", "entry_buffer_n_mult": "0, 0.25, 0.5, 1, 1.5, 2",
                 "n_atr_period": "14, 20, 40, 60, 100, 185", "stop_n_mult": "3, 4, 6, 8", "tp_atr_period": "14, 20, 40, 100, 185", "tp_n_mult": "10, 20, 30"}


def market_buckets(all_markets, stocks) -> list:
    """The market-bucket buttons of both apps, as (key, button label, markets, help): the baseline test's markets, and every stock. Clicking one selects exactly those."""
    names = list(all_markets)
    nine = [m for m in MARKETS if m in names]
    shares = [m for m in names if m in set(stocks)]
    return [("baseline", f"Baseline test ({len(nine)})", nine, "Selects exactly the baseline test's markets: " + ", ".join(nine) + "."),
            ("stocks", f"All stocks ({len(shares)})", shares, "Selects every stock and nothing else. They are all companies that exist and are well known today, so a past result on them carries hindsight. "
                                                              "Stocks trade in fractional shares and fully paid for unless Leverage is on.")]


def ordered(markets, all_markets=None) -> list:
    """The markets in the ONE order every run uses: the baseline's markets first, in the baseline's order, then any others in the order of `all_markets`.
    The order is not cosmetic: when two markets signal on the same day and a cap (account open risk, margin slice, margin) cannot serve both, the one listed first is served first,
    so the same markets in another order can give a slightly different result. A fixed order makes the result depend on WHICH markets are chosen, not on the order they were clicked."""
    markets = list(markets)
    first = [m for m in MARKETS if m in markets]
    rest_order = list(all_markets) if all_markets is not None else markets
    rest = [m for m in rest_order if m in markets and m not in MARKETS]
    rest += [m for m in markets if m not in first and m not in rest]
    return first + rest
