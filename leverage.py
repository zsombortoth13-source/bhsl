"""Leverage for the stock markets: ONE function both apps call, so the lean app and the Strategy Lab apply exactly the same account.

    leverage.apply(td, 4.0, markets, rate_series=carry_data.tbill_series())

What "leverage L" means here (L = the most the account may be invested in total, as a multiple of its equity):
  1. A cap on the TOTAL value of every open position, all markets together: L x equity (td.MAX_GROSS_EXPOSURE_PCT). It is checked when a unit opens or is added, like every cap. It is set only when EVERY
     selected market is a stock: futures and indices have their own broker margin (often 5-10%, i.e. 10-20x), so a run that mixes them with stocks would be choked by a cap meant for the stocks; there
     the margin check itself (the free margin must fund each new unit, positions are sold down at maintenance) is what limits the account, and the stocks' own margin is 1 / L.
  2. Margin for the stocks: initial margin 1 / L of the position (L = 5 means 20%), maintenance margin half of that (the usual stop-out at 50% of the margin in use), margin calls modelled: when the
     account's equity falls below the maintenance margin of its positions the engine sells down, as a broker would. With the equal margin slice on, each market's slice of equity then buys
     L / (number of markets) of equity in that market, so the slices add up to L x equity.
  3. The cost of the borrowed money, with the engine's carry model: the short-term rate (the US T-bill yield, from the saved series; a flat rate before it starts) on each position's value and on the
     account's equity (idle cash earns the same rate), the stock's dividend yield credited (the prices are adjusted for splits, not for dividends), and a broker markup (default 1.5%) on the part of the
     positions' value that is more than the equity, i.e. on the loan. 4x leverage therefore pays the T-bill rate + 1.5% on three times the account.
Markets that are not stocks keep whatever margin they already have; the carry applies to the account as a whole (and the exposure cap only when every market is a stock, see 1.).
Two common settings: L = 2 is the US standard stock margin (Regulation T: 50% initial, 25% maintenance); L = 5 is a 20% margin (portfolio margin or a CFD account).

What it does NOT model: intraday margin changes, a broker raising margin in a crash, a stop-out price that gaps past the account's equity (equity can fall below zero in a gap; the engine then shows it),
and interest on cash that is lower than the borrowing rate. Brokers also cap stock leverage: a US margin account allows 2x (portfolio margin more), EU retail CFDs 5x on shares: check yours."""
import tv_prices

STOP_OUT = 0.5                  # maintenance margin = this share of the initial margin (the usual broker stop-out at 50% of the margin in use)
DEFAULT_BORROW_SPREAD_PCT = 1.5     # an annual markup over the benchmark rate on the borrowed part (IBKR's lowest tier for margin loans up to $100,000 is benchmark + 1.5%)
DEFAULT_FLAT_RATE = 0.03        # the short-term rate before the T-bill series starts, or when it cannot be loaded


def apply(td, leverage: float, markets, rate_series=None, spread_pct: float = DEFAULT_BORROW_SPREAD_PCT, flat_rate: float = DEFAULT_FLAT_RATE, dividend_scale: float = 1.0) -> list:
    """Sets the engine globals on `td` (the turtle_dual_system module) for an account that may be invested up to `leverage` times its equity. Call it AFTER the cost / margin settings of the run, so
    it can add the stocks' margin to them. Returns notes to show next to the result. leverage < 1 is rejected (that is not leverage)."""
    import carry_data
    L = float(leverage)
    if not L >= 1.0:
        raise ValueError(f"leverage must be at least 1 (got {leverage}); leave it off for the unlevered runs")
    markets = list(markets)
    stocks = [m for m in markets if m in tv_prices.STOCKS]
    td.MAX_GROSS_EXPOSURE_PCT = L * 100.0 if markets and len(stocks) == len(markets) else None          # see 1. above: stocks only
    initial = 1.0 / L
    spec = dict(td.MARGIN_SPEC) if td.MARGIN_SPEC else {}
    for m in stocks:
        spec[m] = (initial, initial * STOP_OUT)
    td.MARGIN_SPEC = spec
    td.USE_MARGIN_CALLS = True
    td.CARRY_MODE = "futures"
    td.CARRY_RATE_SERIES = rate_series
    td.CARRY_RATE_FLAT = float(flat_rate)
    td.CARRY_DIVIDEND_YIELD = carry_data.dividend_yields(float(dividend_scale), markets)
    td.CARRY_BORROW_SPREAD_PCT = float(spread_pct)
    capped = td.MAX_GROSS_EXPOSURE_PCT is not None
    notes = [f"Leverage {L:g}x: " + (f"the open positions of all markets together may be worth at most {L:g} times the account; " if capped else "")
             + f"stocks use {initial * 100:.3g}% initial margin and are sold down at {initial * STOP_OUT * 100:.3g}% maintenance margin"
             + ("" if capped else " (the futures keep their broker margin; the margin check limits the account as a whole)")
             + f"; borrowed money pays the T-bill rate + {float(spread_pct):g}%, idle cash earns the T-bill rate, dividends are credited."]
    if rate_series is None or len(rate_series) == 0:
        notes.append(f"No T-bill history could be loaded, so a flat {float(flat_rate) * 100:g}% a year is used for every date (the real rate was far higher in the 1970s-80s and near zero in 2009-15).")
    if not stocks:
        notes.append("No stock is selected, so only the total-exposure cap and the interest (carry) apply; the margin of the other markets is unchanged.")
    elif len(stocks) < len(markets):
        notes.append("Non-stock markets keep their own margin; the interest (carry) is charged on them too.")
    return notes
