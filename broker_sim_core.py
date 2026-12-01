"""The broker replay's data: the app's own backtest or walk-forward, rebuilt day by day as a broker account.

The trading is EXACTLY the engine's: for fixed settings core.run_backtest (the apps' Backtest button); for a walk-forward the apps' own walk-forward picks each window's settings, and those are
traded in ONE account that opens on the chosen day (trade_walkforward). This module never decides a trade. It takes every unit the engine opened and closed and re-books it the way a broker
statement would:
  - an entry is a market order queued on the signal day and FILLED at the next bar's open (the fee is charged at the fill; the engine takes it a day earlier, at the order);
  - the stop is a resting sell order placed after the fill (the engine's own shared stop, recorded each day), each unit's take-profit a resting limit sell;
  - balance = cash after realised profit and fees; equity = balance + open profit at the latest close; margin = position value at the close x the broker's rates;
  - a position still open on the last day stays open (the backtest sells it at that close to put a final number on the account).
Every day the rebuilt account is checked against the engine's own record (equity and initial margin, to the cent); the largest difference is returned and shown.
On top: an INTRADAY margin check the backtest does not make (equity and maintenance margin with every position at the day's low), only to flag days when a real broker could have force-closed."""
import contextlib
import io
import threading

import numpy as np
import pandas as pd

import baseline_defaults as BD
import brokers
import mh_wf_core as core
import turtle_dual_system as td
import walk_forward_turtle as wf

CONTEXT_BARS = 260                  # bars of history shown before the account opens
MAX_BARS = 450_000                  # above this the page gets too heavy for a browser
_LOCK = threading.Lock()            # the skip recorder patches the engine's sizing function for one run at a time


class SimError(Exception):
    pass


@contextlib.contextmanager
def _recording(skips: list):
    """While open, every signal the engine's sizing rule turns down is added to `skips` with the reason (the engine only counts them). The recorder only watches: the engine's sizing function does all the work."""
    noted = []
    with _LOCK:
        real, real_note = td.size_unit, td._EquityState.note_skip

        def note(state, counter, key):          # the engine's own reason (its counters merge consecutive days, so the reason is taken here, not from the counts)
            noted.append(counter)
            return real_note(state, counter, key)

        def watch(equity, entry_price, n_value, stop_n_mult, current_notional, risk_pct=1.0, **kw):
            seen = len(noted)
            out = real(equity, entry_price, n_value, stop_n_mult, current_notional, risk_pct, **kw)
            key = kw.get("skip_key")
            if out is None and key is not None and n_value > 0:
                why = noted[seen:]
                step, room, cap = kw.get("step"), kw.get("margin_room_notional"), kw.get("asset_cap_notional")
                target = equity * risk_pct / 100.0 / (stop_n_mult * n_value)
                units = max(int(np.floor(target / step + 0.5 + 1e-9)), 1) if step else target
                size = units * step if step else units
                rate = td.MARGIN_SPEC.get(key[0], td.DEFAULT_MARGIN_RATES)[0]
                skips.append({"market": key[0], "iloc": key[2], "rounding": "n_rounding_skips" in why, "too_risky": "n_forced_risk_blocked" in why, "margin": "n_margin_blocked" in why,
                              "wanted": target / step if step else target, "contracts": units, "one_risk_pct": 100.0 * (step or 0) * stop_n_mult * n_value / equity if equity > 0 else 0.0,
                              "limit": td.TAKE_MIN_MAX_RISK_PCT, "need": size * entry_price * rate, "free": None if room is None else room * rate,
                              "over_share": cap is not None and current_notional + size * entry_price > cap * (1 + 1e-9),          # the market's allocation share, as margin
                              "share_need": (current_notional + size * entry_price) * rate, "share_room": None if cap is None else cap * rate,
                              "share_pct": None if cap is None or equity <= 0 else 100.0 * cap * rate / equity})
            return out

        td.size_unit, td._EquityState.note_skip = watch, note
        try:
            yield skips
        finally:
            td.size_unit, td._EquityState.note_skip = real, real_note


def _run_with_skips(settings: dict):
    """core.run_backtest with the skipped signals noted."""
    skips = []
    with _recording(skips):
        result = core.run_backtest(settings)
    return result, skips


def trade_walkforward(settings: dict, segments: list, start) -> tuple:
    """The walk-forward's picks traded in ONE account that opens on `start` with the starting money. `segments` are the walk-forward's own (window number, window dates, settings, own pick?): each
    window's settings were picked from the years before its test window only, so nothing looks ahead. With `start` at or before the first test window this is the labs' out-of-sample account.
    Returns (result, skips, periods): result like core.run_backtest's, periods = the settings in force from which day."""
    start = pd.Timestamp(start)
    live = [seg for seg in segments if seg[1]["test_end"] >= start]
    if not live:
        raise SimError(f"The walk-forward's last window ends on {segments[-1][1]['test_end'].date()}, before the day the account opens.")
    periods = [{"window": wi, "from": max(pd.Timestamp(w["test_start"]), start), "test": (w["test_start"], w["test_end"]), "train": (w["train_start"], w["train_end"]), "params": dict(params), "own": own}
               for wi, w, params, own in live]
    wi, w, params, own = live[0]
    live = [(wi, {**w, "test_start": periods[0]["from"]}, params, own)] + list(live[1:])
    if not core.LOCK.acquire(blocking=False):
        raise SimError("A run is still in progress: wait for it to finish (or stop it).")
    skips, saved = [], {}
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            markets = list(settings["markets"])
            prices = core.cut_to_end(core.load_prices(markets, source=settings.get("price_source", BD.PRICE_SOURCE), history_start=settings.get("history_start", BD.HISTORY_START)), settings.get("end"))
            markets = [m for m in markets if m in prices]
            core.configure_engine(settings, markets)
            full_data = {m: prices[m] for m in markets}
            full_ath = {m: df["High"].cummax() for m, df in full_data.items()}
            names = [n for n in core.opt.INDEPENDENT_PARAM_SPACE if n not in ("S1_BREAKOUT_LOOKBACK", "S1_EXIT_LOOKBACK", "S2_BREAKOUT_LOOKBACK", "S2_EXIT_LOOKBACK")]
            names += list(core.opt.GLOBAL_CONDITIONAL_TOGGLES) + [sub_ for subs in core.opt.GLOBAL_CONDITIONAL_TOGGLES.values() for sub_ in subs]
            saved = {"SYSTEMS": td.SYSTEMS, **{n: getattr(td, n) for n in names}}          # put back afterwards, as the walk-forward does
            with _recording(skips):
                account = wf.run_oos_account(full_data, full_ath, live, wf.SIM_WARMUP_YEARS)
    except Exception as exc:
        raise SimError(f"The walk-forward account could not be traded: {type(exc).__name__}: {exc}") from exc
    finally:
        for name, value in saved.items():
            setattr(td, name, value)
        core.restore_engine()
        core.LOCK.release()
    port = account["port"]
    markets = [m for m in markets if m in account["features"]]
    curve = port["equity_curve"].dropna()
    result = {"settings": settings, "port": port, "curve": curve, "stats": td.performance_stats(curve, float(settings["capital"])), "trades": {m: port["trades_by_asset"].get(m, []) for m in markets},
              "feature_dates": {m: account["features"][m].index for m in markets}, "params": dict(periods[0]["params"])}
    try:                                    # the labs' benchmark, on the same markets and days (as core.summarize and core.run_backtest give it)
        bh = core._equal_weight_buy_and_hold(prices, float(settings["capital"]), curve.index)
        result["bh"], result["bh_stats"] = bh, td.performance_stats(bh, float(settings["capital"]))
    except Exception:
        result["bh"], result["bh_stats"] = None, None
    return result, skips, periods


def describe_settings(values: dict, max_units: int = 0) -> str:
    """The settings in force, in words (for the replay's legend and journal)."""
    p = values
    period = int(p.get("mh_sma_period") or 0)
    text = (f"{str(p.get('mh_ma_type', 'ema')).upper()} {period}" if period else "no average filter") + f" · monthly high {p['mh_min_age']:g}-{p['mh_max_age']:g} days old · buffer {p['entry_buffer_n_mult']:g} ATR"
    text += f" · stop {p['stop_n_mult']:g} x ATR({p['n_atr_period']:g}) · take-profit {p['tp_n_mult']:g} x ATR({p['tp_atr_period']:g}) · risk {p['risk_per_trade_pct']:g}%"
    return text + (f" · max {max_units} units a market" if max_units else "")


def _ema(close: pd.Series, period: int, kind: str) -> pd.Series:
    """The entry filter's moving average, as the apps' position charts draw it: on the whole price history, the first `period` bars left out."""
    if period <= 0:
        return pd.Series(np.nan, index=close.index)
    if kind == "sma":
        return close.rolling(period).mean()
    out = close.ewm(span=period, adjust=False).mean()
    out.iloc[:period] = np.nan
    return out


def _decimals(price: float) -> int:
    return 2 if price >= 20 else 3 if price >= 2 else 4


def _num(x, d=2):
    return None if x is None or not np.isfinite(x) else round(float(x), d)


def _qty(q: float) -> float:
    r = round(float(q), 4)
    return int(r) if abs(r - round(r)) < 1e-6 else r


def _check_costs(settings: dict):
    if settings.get("costs") != core.COST_IBKR:
        raise SimError("The broker replay uses the Interactive Brokers futures account (whole contracts, broker margins and fees).")


def build_replay(settings: dict) -> dict:
    """{'data': the JSON-ready replay, 'result': the backtest} for these backtest settings (the dict the apps give core.run_backtest). Raises SimError with a readable reason."""
    _check_costs(settings)
    settings = {**settings, "alloc_search": None}          # a backtest trades the shares as typed
    res, skips = _run_with_skips(settings)
    if "error" in res:
        raise SimError(res["error"])
    return {"data": _ledger(settings, res, skips, None), "result": res}


def build_walkforward_replay(settings: dict, segments: list, start, n_windows: int = None) -> dict:
    """The same for a walk-forward: `segments` = the finished walk-forward's own (core.RUN['result']['oos_segments']), `settings` = what it ran with, `start` = the day the account opens."""
    _check_costs(settings)
    if not segments:
        raise SimError("The walk-forward found no settings to trade (no window with a valid result).")
    res, skips, periods = trade_walkforward(settings, segments, start)
    return {"data": _ledger(settings, res, skips, periods, n_windows or segments[-1][0]), "result": res}


def _ledger(settings: dict, res: dict, skips: list, periods: list, n_windows: int = 0) -> dict:
    """The broker's books for a finished engine run, as the replay's data. periods = None for fixed settings, else the walk-forward's settings by the day they come into force."""
    port = res["port"]
    markets = list(res["trades"])
    history = port["history"]
    if history is None or len(history) < 2:
        raise SimError("Nothing to replay: the period holds fewer than two trading days.")
    dates = history.index
    day_of = {d: i for i, d in enumerate(dates)}
    capital = float(settings["capital"])
    walk = periods is not None
    if not walk:
        periods = [{"window": None, "from": dates[0], "params": res["params"], "own": True}]
    period_from = pd.DatetimeIndex([p["from"] for p in periods])
    period_of = np.clip(period_from.searchsorted(dates, side="right") - 1, 0, None)          # which settings are in force on each day
    sizing = settings.get("contract_size") or BD.CONTRACT_SIZE
    profile, _ = core.broker_profile()
    codes = {m: s["code"] for m, s in brokers.compile_profile(profile, markets, sizing)["engine"]["FEE_SCHEDULE"].items()} if profile else {}
    step = port["size_step"]
    rates = {m: tuple(port["margin_spec"].get(m, port["default_margin_rates"])) for m in markets}
    with contextlib.redirect_stdout(io.StringIO()):
        prices = core.cut_to_end(core.load_prices(markets, source=settings.get("price_source", BD.PRICE_SOURCE), history_start=settings.get("history_start", BD.HISTORY_START)), settings.get("end"))

    close_ff, low_on, open_on = {}, {}, {}
    for m in markets:
        bars = prices[m]
        close_ff[m] = bars["Close"].reindex(bars.index.union(dates)).ffill().reindex(dates).to_numpy(float)
        low_on[m] = bars["Low"].reindex(dates).to_numpy(float)
        open_on[m] = bars["Open"].reindex(dates).to_numpy(float)

    # ---------------------------------------------------------------- every unit as a lot: signal day, fill day, exit
    lots = []
    for m in markets:
        idx = res["feature_dates"][m]
        for t in res["trades"][m]:
            for u in t["unit_details"]:
                i = int(u["entry_iloc"])
                if i + 1 >= len(idx):
                    raise SimError(f"{m}: a unit has no bar to be filled on (the replay needs next-open fills).")
                share = u["shares"] / u["initial_shares"] if u["initial_shares"] else 1.0
                lots.append({"m": m, "sig": day_of[u["entry_date"]], "fill": day_of[idx[i + 1]], "exit": day_of[u["exit_date"]], "reason": u["exit_reason"], "sh": float(u["shares"]),
                             "ep": float(u["entry_price"]), "xp": float(u["exit_price"]), "fee_in": float(u["entry_commission"]) * share, "fee_out": float(u["exit_commission"]),
                             "tp": float(u["entry_price"] + u["tp_n_mult"] * u["tp_n_value"]), "stop_dist": float(u["stop_n_mult"] * u["n_value"]), "risk": float(u["risk_amount"]),
                             "eq_at": float(u["equity_at_entry"])})
    unit_size = {m: float(step.get(m) or 0.0) for m in markets}
    qty = lambda m, shares: _qty(shares / unit_size[m]) if unit_size[m] else _qty(shares)
    label = lambda m: codes.get(m, m) if unit_size[m] else m

    by_sig, by_fill, by_exit = {}, {}, {}
    early = 0
    for k, lot in enumerate(lots):
        open_ended = lot["reason"] == "end_of_data"
        lot["open_ended"] = open_ended
        lot["early"] = not open_ended and lot["exit"] < lot["fill"]          # a margin call sold it before its queued order filled (the engine books it as bought at the next open, sold at that close)
        early += lot["early"]
        by_sig.setdefault(lot["sig"], []).append(k)
        if not lot["early"]:
            by_fill.setdefault(lot["fill"], []).append(k)
        if not open_ended:
            by_exit.setdefault(lot["exit"], []).append(k)
    skip_days = {}
    for s in skips:
        idx = res["feature_dates"][s["market"]]
        skip_days.setdefault(day_of[idx[s["iloc"]]], []).append(s)
    calls = {day_of[c["date"]]: c for c in port["margin_calls"]}

    recorded_stop = {}
    ph = port["positions_history"]
    if ph is not None:
        for d, m, s in zip(ph["date"], ph["asset"], ph["stop"]):
            recorded_stop[(day_of[d], m)] = float(s)

    held, pending = set(), set()
    balance, fees_cum, realized_cum, peak, prev_holding = capital, 0.0, 0.0, capital, 0.0
    gift, gift_days = 0.0, []          # cash the ENGINE adds by resetting a negative CASH balance to $0 after a margin call (an engine bug; a broker never does this). Followed only so every day can still be checked
    acct, pos_days, pend_days, fills, events = [], [], [], [], []
    shown_stop = {}                    # market -> the stop order resting after today's close
    stop_by_bar = {m: {} for m in markets}
    markers = {m: [] for m in markets}
    worst_eq_gap = worst_margin_gap = 0.0
    max_margin_use, warn_days, min_excess = 0.0, 0, None

    def event(i, kind, m, text):
        events.append([i, kind, markets.index(m) if m is not None else -1, text])

    def money(v):
        return ("-" if v < 0 else "") + f"${abs(v):,.2f}"

    def px(m, v):
        return f"{v:,.{_decimals(v)}f}"

    def mark(i, m, kind, shares):
        markers[m].append([i, kind, qty(m, shares)])

    typed = core.allocation_of(settings, markets)
    shares_of, meta_periods = [], []          # per period: {market: share %} (empty without an allocation) and what the replay shows
    for p in periods:
        searched = core.shares_from_params(p["params"], sum(core.allocation_of(settings).values()) or 100.0) if walk and settings.get("alloc_search") else {}
        shares_of.append({m: float(searched.get(m, 0.0)) for m in markets} if searched else typed)
        values = {**settings["values"], **p["params"]}
        period = int(values.get("mh_sma_period") or 0)
        title = f"Walk-forward window {p['window']} of {n_windows}" if walk else "Fixed settings"
        line = describe_settings(values, int(settings.get("max_units") or 0))
        if walk:
            line = (f"picked from {p['train'][0].date()} to {p['train'][1].date()}" if p["own"] else "no pick of its own, the settings of the window before stay") + ": " + line
        meta_periods.append({"title": title, "line": line, "emaLabel": f"{str(values.get('mh_ma_type', 'ema')).upper()} {period}" if period else "",
                             "shares": {str(markets.index(m)): round(v, 4) for m, v in shares_of[-1].items()} or None})

    for i, d in enumerate(dates):
        k_period = int(period_of[i])
        if i == 0 or k_period != int(period_of[i - 1]):
            meta_periods[k_period]["i"] = i
            if walk:
                p, shown = periods[k_period], meta_periods[k_period]
                split = ". Shares of the account: " + ", ".join(f"{m} {v:.3g}%" for m, v in shares_of[k_period].items()) if shares_of[k_period] else ""
                lead = f"THE ACCOUNT OPENS with {money(capital)}. " if i == 0 else "NEW SETTINGS from today. "
                event(i, "window", None, f"{lead}{shown['title']} (test {p['test'][0].date()} to {p['test'][1].date()}), {shown['line']}{split}"
                      + ("" if i == 0 else ". Open positions keep their own stops and take-profits"))
        # ---- the open: queued market orders fill
        filled_now = {}
        for k in by_fill.get(i, []):
            lot = lots[k]
            pending.discard(k)
            held.add(k)
            balance -= lot["fee_in"]
            fees_cum += lot["fee_in"]
            filled_now.setdefault(lot["m"], []).append(k)
        for m, ks in filled_now.items():
            shares = sum(lots[k]["sh"] for k in ks)
            price = sum(lots[k]["sh"] * lots[k]["ep"] for k in ks) / shares
            fee = sum(lots[k]["fee_in"] for k in ks)
            ref = open_on[m][i]
            fills.append([i, markets.index(m), "Buy", qty(m, shares), _num(price, 5), "Market (open)", _num(fee), None])
            mark(i, m, "buy", shares)
            event(i, "buy", m, f"FILLED at the open: BUY {qty(m, shares)} {label(m)} @ {px(m, price)}"
                  + (f" (open {px(m, ref)} plus spread and slippage)" if np.isfinite(ref) else "") + f", fee {money(fee)}")
            for k in ks:
                event(i, "order", m, f"Resting order placed: LIMIT SELL {qty(m, lots[k]['sh'])} @ {px(m, lots[k]['tp'])} (take-profit of this unit)")
        # ---- during the day: stops and take-profits (a unit can be stopped on the very bar it filled)
        sold = {}
        for k in by_exit.get(i, []):
            lot = lots[k]
            if lot["reason"] != "margin_call":
                sold.setdefault((lot["m"], lot["reason"]), []).append(k)
        for (m, reason), ks in sold.items():
            shares = sum(lots[k]["sh"] for k in ks)
            price = sum(lots[k]["sh"] * lots[k]["xp"] for k in ks) / shares
            gross = sum(lots[k]["sh"] * (lots[k]["xp"] - lots[k]["ep"]) for k in ks)
            fee_out = sum(lots[k]["fee_out"] for k in ks)
            net = gross - fee_out - sum(lots[k]["fee_in"] for k in ks)
            for k in ks:
                held.discard(k)
                balance += lots[k]["sh"] * (lots[k]["xp"] - lots[k]["ep"]) - lots[k]["fee_out"]
                fees_cum += lots[k]["fee_out"]
                realized_cum += lots[k]["sh"] * (lots[k]["xp"] - lots[k]["ep"]) - lots[k]["fee_out"] - lots[k]["fee_in"]
            kind = "tp" if reason == "scale_out" else "stop" if reason == "SL" else "exit"
            name = {"tp": "Take-profit (limit)", "stop": "Stop"}.get(kind, reason)
            fills.append([i, markets.index(m), "Sell", qty(m, shares), _num(price, 5), name, _num(fee_out), _num(net)])
            mark(i, m, kind, shares)
            ref = open_on[m][i]
            level = shown_stop.get(m) if kind == "stop" else None
            gap = level is not None and np.isfinite(ref) and ref < level
            event(i, kind, m, f"{'STOP' if kind == 'stop' else 'TAKE-PROFIT'} filled: SELL {qty(m, shares)} {label(m)} @ {px(m, price)}"
                  + (f" (the day opened at {px(m, ref)}, already below the stop {px(m, level)}: filled at the open)" if gap else "")
                  + f". Result {'+' if net >= 0 else ''}{money(net)} after fees")
        # ---- the close: margin calls (the engine checks margin at the close)
        called = {}
        for k in by_exit.get(i, []):
            if lots[k]["reason"] == "margin_call":
                called.setdefault(lots[k]["m"], []).append(k)
        if i in calls:
            c = calls[i]
            event(i, "call", None, f"MARGIN CALL at the close: equity {money(c['equity'])} is below the maintenance margin {money(c['required'])}. The broker sells until the rest is covered")
        for m, ks in called.items():
            shares = sum(lots[k]["sh"] for k in ks)
            price = sum(lots[k]["sh"] * lots[k]["xp"] for k in ks) / shares
            fee_out = sum(lots[k]["fee_out"] for k in ks)
            net = sum(lots[k]["sh"] * (lots[k]["xp"] - lots[k]["ep"]) - lots[k]["fee_out"] - lots[k]["fee_in"] for k in ks)
            for k in ks:
                lot = lots[k]
                gross = lot["sh"] * (lot["xp"] - lot["ep"])
                if lot["early"]:
                    pending.discard(k)
                    balance += gross - lot["fee_out"] - lot["fee_in"]
                    fees_cum += lot["fee_out"] + lot["fee_in"]
                else:
                    held.discard(k)
                    balance += gross - lot["fee_out"]
                    fees_cum += lot["fee_out"]
                realized_cum += gross - lot["fee_out"] - lot["fee_in"]
            fills.append([i, markets.index(m), "Sell", qty(m, shares), _num(price, 5), "Margin call", _num(fee_out), _num(net)])
            mark(i, m, "call", shares)
            note = " (its buy order had not filled yet: the backtest books it as bought at the next open and sold at this close)" if any(lots[k]["early"] for k in ks) else ""
            event(i, "call", m, f"MARGIN CALL sale: SELL {qty(m, shares)} {label(m)} @ {px(m, price)}, result {'+' if net >= 0 else ''}{money(net)}{note}")
        # ---- the close: new signals become queued market orders; skipped signals
        for k in by_sig.get(i, []):
            lot = lots[k]
            if not (lot["early"] and lot["exit"] < i):
                if not (lot["early"] and lot["exit"] == i):
                    pending.add(k)
        queued = {}
        for k in by_sig.get(i, []):
            queued.setdefault(lots[k]["m"], []).append(k)
        for m, ks in queued.items():
            shares = sum(lots[k]["sh"] for k in ks)
            risk = sum(lots[k]["risk"] for k in ks)
            eq = lots[ks[0]]["eq_at"]
            mark(i, m, "signal", shares)
            event(i, "signal", m, f"SIGNAL at the close (a monthly high broke out): market order BUY {qty(m, shares)} {label(m)} queued for the next open. Planned loss at the stop {money(risk)} = {100 * risk / eq:.1f}% of equity")
        for s in skip_days.get(i, []):
            m = s["market"]
            if s["margin"]:
                why = f"not enough free margin: {_qty(s['contracts'])} {label(m)} needs {money(s['need'])} initial margin, {money(max(s['free'] or 0, 0))} is free"
            elif s["too_risky"]:
                why = f"one contract would risk {s['one_risk_pct']:.1f}% of equity, over your {s['limit']:g}% limit"
            elif s["rounding"]:
                why = f"the risk allows only {s['wanted']:.2f} of a contract (under half), and 'at least one contract' is off"
            elif s["over_share"]:
                why = (f"over this market's allocation share: with {_qty(s['contracts'])} more {label(m)} it would need {money(s['share_need'])} initial margin (counted at the price paid), "
                       f"and its share is {s['share_pct']:.3g}% of equity = {money(s['share_room'])}")
            else:
                why = "turned down by one of the engine's limits"
            mark(i, m, "skip", 0)
            event(i, "skip", m, f"SIGNAL SKIPPED, no order sent: {why}")

        # ---- the account after the close
        holding = float(history["cum_holding"].iloc[i])
        balance -= holding - prev_holding
        prev_holding = holding
        if i in calls:
            engine_cash = balance - sum(lots[k]["fee_in"] for k in pending) + gift      # the engine's own cash after its margin sales
            if engine_cash < -0.005:
                added = -engine_cash
                gift += added
                gift_days.append([i, round(added, 2)])
                event(i, "bug", None, f"BACKTEST BUG: after this margin call the engine reset its cash balance to $0, which adds {money(added)} that does not exist (it looks at cash only, not at equity). "
                                      "This replay shows your broker's money; the backtest's later position sizes include the extra")
        rows, open_pnl, im_held, mm_held = {}, 0.0, 0.0, 0.0
        for k in held:
            rows.setdefault(lots[k]["m"], []).append(k)
        pend_by_market = {}
        for k in pending:
            pend_by_market.setdefault(lots[k]["m"], []).append(k)
        im_pending = sum(lots[k]["sh"] * close_ff[lots[k]["m"]][i] * rates[lots[k]["m"]][0] for k in pending)
        pend_fee = sum(lots[k]["fee_in"] for k in pending)
        day_rows = []
        for m in markets:
            # the stop order resting after today's close: while an add is queued the old stop still stands (the new level is set from the fill, tomorrow)
            ks = rows.get(m)
            level = None
            if ks:
                new = recorded_stop.get((i, m))
                level = shown_stop.get(m) if m in pend_by_market else (new if new is not None and np.isfinite(new) else None)
                if level is None and m not in pend_by_market:
                    level = shown_stop.get(m)
            old = shown_stop.get(m)
            if level is not None and (old is None or abs(level - old) > 1e-9):
                event(i, "order", m, f"Resting order {'placed' if old is None else 'moved'}: STOP SELL {qty(m, sum(lots[k]['sh'] for k in ks))} @ {px(m, level)}"
                      + ("" if old is None else f" (was {px(m, old)})"))
            shown_stop[m] = level
            if level is not None and np.isfinite(low_on[m][i]):
                stop_by_bar[m][d] = level
            if not ks:
                continue
            last = close_ff[m][i]
            shares = sum(lots[k]["sh"] for k in ks)
            cost = sum(lots[k]["sh"] * lots[k]["ep"] for k in ks)
            pnl = shares * last - cost
            value = shares * last
            open_pnl += pnl
            im_held += value * rates[m][0]
            mm_held += value * rates[m][1]
            to_stop = None if level is None else shares * max(last - level, 0.0)
            day_rows.append([markets.index(m), qty(m, shares), _num(cost / shares, 5), _num(last, 5), _num(value), _num(pnl), _num(value * rates[m][0]), _num(value * rates[m][1]), _num(level, 5) if level is not None else None,
                             _num(to_stop), [[qty(m, lots[k]["sh"]), _num(lots[k]["ep"], 5), _num(lots[k]["tp"], 5), str(dates[lots[k]["fill"]].date())] for k in sorted(ks, key=lambda k: lots[k]["fill"])]])
        equity = balance + open_pnl

        # ---- checked against the engine's own record
        engine_equity = float(history["equity"].iloc[i])
        worst_eq_gap = max(worst_eq_gap, abs((engine_equity + pend_fee - gift) - equity))
        if port["margin_modelled"]:
            worst_margin_gap = max(worst_margin_gap, abs(float(history["margin_initial"].iloc[i]) - (im_held + im_pending)))

        # ---- the day's worst moment: every position held at some time today at the day's low (units that were stopped out count at their fill)
        eq_low, need_low = equity, 0.0
        for k in held:
            m = lots[k]["m"]
            low = low_on[m][i] if np.isfinite(low_on[m][i]) else close_ff[m][i]
            eq_low -= lots[k]["sh"] * max(close_ff[m][i] - low, 0.0)
            need_low += lots[k]["sh"] * low * rates[m][1]
        for k in by_exit.get(i, []):
            lot = lots[k]
            if lot["early"]:
                continue
            m = lot["m"]
            low = low_on[m][i] if np.isfinite(low_on[m][i]) else lot["xp"]
            worst = lot["xp"] if lot["reason"] == "SL" else min(low, lot["xp"])
            eq_low -= lot["sh"] * (lot["xp"] - worst)
            need_low += lot["sh"] * worst * rates[m][1]
        warn = bool(port["margin_modelled"] and need_low > 0 and eq_low < need_low)
        if warn:
            warn_days += 1
            event(i, "warn", None, f"INTRADAY MARGIN SHORTFALL: at the day's lows equity would be about {money(eq_low)} against {money(need_low)} maintenance margin. A real broker could have force-closed during the day; this replay follows the backtest, which checks at the close")

        peak = max(peak, equity)
        available = equity - im_held - im_pending
        excess = equity - mm_held
        min_excess = excess if min_excess is None else min(min_excess, excess)
        if equity > 0:
            max_margin_use = max(max_margin_use, (im_held + im_pending) / equity)
        acct.append([_num(balance), _num(equity), _num(open_pnl), _num(realized_cum), _num(fees_cum), _num(im_held), _num(mm_held), _num(im_pending), _num(available), _num(excess),
                     _num(100.0 * (equity / peak - 1.0), 3), _num(eq_low), _num(need_low), 1 if warn else 0])
        pos_days.append(day_rows)
        pend_days.append([[markets.index(m), qty(m, sum(lots[k]["sh"] for k in ks)), _num(close_ff[m][i], 5)] for m, ks in sorted(pend_by_market.items())])

    n_open = sum(len(r[10]) for r in pos_days[-1])
    broker_final = float(res["curve"].iloc[-1]) - gift
    event(len(dates) - 1, "end", None, f"End of the data. {n_open} unit(s) still open. Selling them at the last close would leave {money(broker_final)}"
          + (f" (the backtest shows {money(float(res['curve'].iloc[-1]))}, which includes {money(gift)} added by its bug)" if gift else " (the backtest's final figure)"))

    # ---------------------------------------------------------------- the charts
    start = dates[0]
    series, total_bars = [], 0
    params = res["params"]
    in_use = [{**settings["values"], **p["params"]} for p in periods]
    kinds = [(int(v.get("mh_sma_period") or 0), str(v.get("mh_ma_type", "ema")).lower()) for v in in_use]
    for m in markets:
        bars = prices[m]
        first = max(int(bars.index.searchsorted(start)) - CONTEXT_BARS, 0)
        part = bars.iloc[first:].loc[:dates[-1]]
        lines = {k: _ema(bars["Close"].astype(float), *k).iloc[first:].loc[:dates[-1]].to_numpy(float) for k in set(kinds)}
        in_force = np.clip(period_from.searchsorted(part.index, side="right") - 1, 0, None)          # the history before the account opens shows the first settings
        average = [lines[kinds[k]][j] for j, k in enumerate(in_force)]
        total_bars += len(part)
        d = _decimals(float(part["Close"].iloc[-1]))
        series.append({"name": m, "code": codes.get(m, "") if unit_size[m] else "", "unit": "contracts" if unit_size[m] else "shares", "size": unit_size[m] or 1.0, "decimals": d,
                       "initRate": rates[m][0], "maintRate": rates[m][1],
                       "t": [str(x.date()) for x in part.index],
                       "o": [round(float(v), 5) for v in part["Open"]], "h": [round(float(v), 5) for v in part["High"]], "l": [round(float(v), 5) for v in part["Low"]], "c": [round(float(v), 5) for v in part["Close"]],
                       "ema": [None if not np.isfinite(v) else round(float(v), 5) for v in average], "stop": [_num(stop_by_bar[m].get(x), 5) if x in stop_by_bar[m] else None for x in part.index],
                       "markers": [[str(dates[i].date()), kind_, q] for i, kind_, q in markers[m]]})
    if total_bars > MAX_BARS:
        raise SimError(f"{total_bars:,} price bars are too many for the browser: choose fewer markets or a shorter period.")
    stats = res["stats"]
    data = {"meta": {"capital": capital, "start": str(dates[0].date()), "end": str(dates[-1].date()), "contract": sizing, "risk": settings["values"]["risk_per_trade_pct"],
                     "mode": "walkforward" if walk else "fixed", "periods": [p for p in meta_periods if "i" in p], "stopMult": params.get("stop_n_mult"), "tpMult": params.get("tp_n_mult"),
                     "marginCalls": bool(port["margin_modelled"] and settings.get("margin_calls")), "checkEquity": round(worst_eq_gap, 4), "checkMargin": round(worst_margin_gap, 4),
                     "engineFinal": round(float(res["curve"].iloc[-1]), 2), "cagr": stats["CAGR"], "maxdd": stats["Max Drawdown"], "calls": len(port["margin_calls"]), "warnDays": warn_days,
                     "skips": len(skips), "units": len(lots), "maxMarginUse": max_margin_use, "minExcess": min_excess, "soldBeforeFill": early, "gift": round(gift, 2), "giftDays": len(gift_days),
                     "brokerFinal": round(broker_final, 2), "wiped": bool(min(a[1] for a in acct) <= 0)},
            "dates": [str(d.date()) for d in dates], "acct": acct, "pos": pos_days, "pend": pend_days, "fills": fills, "events": events, "markets": series}
    return data
