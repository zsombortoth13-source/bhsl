"""Relative performance of a strategy against its buy & hold benchmark: ONE chart, shown after every run in every app (the lean Monthly-high lab's Backtest, Optimizer and Walk-forward, and the Strategy
Lab's Backtest, Optimizer and Walk-forward). Both curves are rebased to 100 on the first day they both exist; 'relative' is strategy / buy & hold x 100, so above 100 the strategy is ahead of simply
holding the same markets, and a rising line means it is gaining on them. Under it, the strategy's lead over buy & hold in each trailing 12 months (green ahead, red behind).
The numbers (relative_frame, relative_summary) have no Streamlit in them and can be tested on their own; show() draws them.
Second chart, show_assets(): the strategy's cumulative return ON EACH MARKET (one line per market, the whole account dashed, the final value written at the end of each line), from asset_frames(port)
for one full simulation: a backtest, a re-run optimizer trial, or a walk-forward's out-of-sample account."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

GREEN, RED, GREY = "#2ca02c", "#d62728", "#7f7f7f"

# ---------------------------------------------------------------------------------------------------------------------------------- crises marked on the drawdown charts
# Well-known market crises: (first month, last month, short label, full name). The windows are rounded to whole months and follow the S&P 500's peak-to-trough stretch (or the event's own months):
# a guide to the eye, so a drawdown can be set against what the world was doing. They are not part of any test, and not every market in a run fell in each of them.
CRISES = [
    ("1957-07", "1957-10", "1957", "1957 recession sell-off"),
    ("1961-12", "1962-06", "1962", "1962 Kennedy slide"),
    ("1966-02", "1966-10", "1966", "1966 credit crunch"),
    ("1968-11", "1970-05", "1969-70", "1969-70 bear market"),
    ("1973-01", "1974-10", "1973-74", "1973-74 oil shock bear market"),
    ("1980-01", "1980-03", "silver 1980", "1980 silver crash"),
    ("1980-11", "1982-08", "Volcker", "1980-82 Volcker rate shock and recession"),
    ("1987-08", "1987-12", "1987", "1987 Black Monday crash"),
    ("1990-07", "1990-10", "1990", "1990 Gulf War, Japan's bubble bursts"),
    ("1994-02", "1994-12", "bonds 1994", "1994 bond market crash"),
    ("1997-07", "1998-10", "Asia/LTCM", "1997-98 Asian crisis, Russian default, LTCM"),
    ("2000-03", "2002-10", "dot-com", "2000-02 dot-com bust"),
    ("2007-10", "2009-03", "2008", "2007-09 global financial crisis"),
    ("2011-04", "2011-10", "2011", "2011 euro debt crisis, US downgrade"),
    ("2015-08", "2016-02", "2015-16", "2015-16 China devaluation, oil collapse"),
    ("2018-09", "2018-12", "2018", "2018 fourth-quarter sell-off"),
    ("2020-02", "2020-03", "Covid", "2020 Covid crash"),
    ("2022-01", "2022-10", "2022", "2022 inflation and rate hikes"),
    ("2025-02", "2025-04", "2025", "2025 tariff shock"),
]
CRISIS_COLOR, CRISIS_OPACITY, CRISIS_TEXT = "#9aa0a6", 0.12, "#9aa0a6"        # a neutral grey that reads on a dark and a light theme


def crisis_bands(first, last) -> pd.DataFrame:
    """The CRISES that overlap [first, last] as rows (start, end, label, name, period, row), each clipped to the span; `row` (0 / 1) alternates so neighbouring labels sit on two lines."""
    first, last = pd.Timestamp(first), pd.Timestamp(last)
    rows = []
    for a, b, label, name in CRISES:
        start, end = pd.Timestamp(a + "-01"), pd.Timestamp(b + "-01") + pd.offsets.MonthEnd(0)
        if end < first or start > last:
            continue
        rows.append({"start": max(start, first), "end": min(end, last), "label": label, "name": name, "period": f"{start:%b %Y} - {end:%b %Y} (approx.)"})
    frame = pd.DataFrame(rows, columns=["start", "end", "label", "name", "period"])
    frame["row"] = np.arange(len(frame)) % 2
    return frame


def crisis_band_layer(first, last):
    """Faint vertical bands over the known crises inside [first, last] (hover for the name and months), or None when there are none."""
    bands = crisis_bands(first, last)
    if bands.empty:
        return None
    return alt.Chart(bands).mark_rect(color=CRISIS_COLOR, opacity=CRISIS_OPACITY).encode(
        x=alt.X("start:T", title=None), x2="end:T", tooltip=[alt.Tooltip("name:N", title="Crisis"), alt.Tooltip("period:N", title="When")])


def drawdown_chart(under: pd.Series, name: str = "Drawdown %", height: int = 150, crises: bool = True, color: str = RED, opacity: float = 0.5):
    """The drawdown (percent below the running peak, negative numbers, indexed by date) as a filled area. With `crises` the well-known crises are marked subtly: faint grey bands behind the area (hover
    for the name and months) and their short names in a thin strip above the zero line. Without it, or when no crisis falls inside the dates, it is the plain area chart."""
    frame = under.rename(name).rename_axis("date").reset_index()
    first, last = frame["date"].min(), frame["date"].max()
    bands = crisis_bands(first, last) if crises and len(frame) else pd.DataFrame()
    y = alt.Y(f"{name}:Q", title=None)
    if bands.empty:
        return alt.Chart(frame).mark_area(opacity=opacity, color=color).encode(
            x=alt.X("date:T", title=None), y=y, tooltip=["date:T", alt.Tooltip(f"{name}:Q", format=".1f")]).properties(height=height)
    floor = min(float(frame[name].min()) * 1.04, -5.0)
    top = 18.0                                                                   # head room above zero for the labels (they never touch the area)
    step = 50 if floor < -60 else 25 if floor < -30 else 10
    ticks = list(range(0, int(floor) - 1, -step))
    area = alt.Chart(frame).mark_area(opacity=opacity, color=color).encode(
        x=alt.X("date:T", title=None), y=alt.Y(f"{name}:Q", title=None, scale=alt.Scale(domain=[floor, top], nice=False), axis=alt.Axis(values=ticks)),
        tooltip=["date:T", alt.Tooltip(f"{name}:Q", format=".1f")])
    shade = alt.Chart(bands).mark_rect(color=CRISIS_COLOR, opacity=CRISIS_OPACITY).encode(
        x=alt.X("start:T", title=None), x2="end:T", tooltip=[alt.Tooltip("name:N", title="Crisis"), alt.Tooltip("period:N", title="When")])
    late = (bands["start"] - pd.Timestamp(first)) > 0.93 * (pd.Timestamp(last) - pd.Timestamp(first))      # a name that would run off the right edge is written ending at the band's end instead
    bands = bands.assign(at=np.where(bands["row"] == 0, top - 0.5, top - 8.5), late=late.astype(int), tag_at=np.where(late, bands["end"], bands["start"]))
    ys = alt.Y("at:Q", scale=alt.Scale(domain=[floor, top], nice=False))
    names = [alt.Chart(bands).transform_filter(alt.datum.late == flag).mark_text(align=side, baseline="top", dx=shift, fontSize=9, color=CRISIS_TEXT).encode(
        x=alt.X("tag_at:T", title=None), y=ys, text="label:N") for flag, side, shift in ((0, "left", 2), (1, "right", -2))]
    return alt.layer(shade, area, *names).properties(height=height + 30)


def relative_frame(strategy, benchmark):
    """DataFrame indexed by date with 'Strategy' and 'Buy & hold' (both 100 on the first day both exist), 'Relative' (= strategy / buy & hold x 100) and 'Excess 12m' (the strategy's return over
    the trailing 365 days minus buy & hold's, in percentage points; NaN in the first year). None when either curve is missing or too short to compare."""
    if strategy is None or benchmark is None:
        return None
    s = pd.Series(strategy).astype(float).dropna()
    if len(s) < 3:
        return None
    b = pd.Series(benchmark).astype(float).sort_index()
    b = b[~b.index.duplicated(keep="last")].reindex(s.index.union(b.index)).ffill().reindex(s.index)          # buy & hold on the strategy's days (its own gaps carried forward)
    ok = (s > 0) & (b > 0)
    s, b = s[ok], b[ok]
    if len(s) < 3:
        return None
    frame = pd.DataFrame({"Strategy": s / s.iloc[0] * 100.0, "Buy & hold": b / b.iloc[0] * 100.0})
    frame["Relative"] = frame["Strategy"] / frame["Buy & hold"] * 100.0
    back = frame.index - pd.Timedelta(days=365)
    ret = {c: frame[c].to_numpy() / frame[c].asof(back).to_numpy() - 1.0 for c in ("Strategy", "Buy & hold")}
    frame["Excess 12m"] = (ret["Strategy"] - ret["Buy & hold"]) * 100.0
    return frame


def relative_summary(frame) -> dict:
    """{'relative_now': strategy / buy & hold at the end (1.0 = equal), 'edge_per_year': the strategy's compound yearly lead over buy & hold, 'years_ahead': calendar years the strategy beat buy & hold,
    'years': calendar years counted, 'worst_gap': the deepest fall of the relative line from its own best (negative, e.g. -0.45), 'days_ahead_12m': share of days the trailing 12 months were ahead}."""
    rel = frame["Relative"]
    years = max((frame.index[-1] - frame.index[0]).days / 365.25, 1e-9)
    year_end = frame[["Strategy", "Buy & hold"]].resample("YE").last()
    anchor = pd.concat([frame[["Strategy", "Buy & hold"]].iloc[[0]], year_end])
    anchor = anchor[~anchor.index.duplicated(keep="last")]
    yearly = anchor.pct_change().dropna()
    excess = frame["Excess 12m"].dropna()
    return {"relative_now": float(rel.iloc[-1] / 100.0),
            "edge_per_year": float((rel.iloc[-1] / 100.0) ** (1.0 / years) - 1.0),
            "years_ahead": int((yearly["Strategy"] > yearly["Buy & hold"]).sum()), "years": int(len(yearly)),
            "worst_gap": float((rel / rel.cummax() - 1.0).min()),
            "days_ahead_12m": float((excess > 0).mean()) if len(excess) else float("nan")}


# ---------------------------------------------------------------------------------------------------------------------------------- how much each market contributed to the gain
BOOKED = "Booked profit"                           # closed units only (a step when a unit closes; the engine's last-day close of what is still open included)
MTM = "With open positions"                       # closed units plus the open profit of what is still held, day by day
COMPOUNDED = "Compounded on the account"
OTHER = "Holding cost & other (not tied to a market)"
RETURN_U = "Return on the starting capital (%)"
USD_U = "Profit ($)"
COMPOUNDED_U = "Compounded return (%)"


def asset_dollars(trades: list, index, held=None, name=None, lo=None, hi=None) -> pd.Series:
    """What one market's trades added to the SHARED account, cumulative, in dollars, on `index` (the account's dates): the profit of every closed unit from the day it closed (a take-profit counts
    the day it happens, not when the whole trade ends), plus, when `held` (the engine's daily record of open positions) is given, the open profit of what is still held that day. `lo` / `hi` keep only
    units that closed inside a window (the walk-forward's test stretch). Costs that belong to the account as a whole (interest, holding cost) are not in it.
    The engine closes whatever is still open on the very last bar ('end_of_data') and books it as a trade, so the account's last equity already is that close: from that day on the open-position
    record is NOT added (it would count the same profit twice), and the markets' profits add up to the account's gain exactly."""
    realized, forced = {}, None
    for t in trades:
        for part in (t.get("unit_details") or [t]):
            day = part.get("exit_date")
            if day is None or (lo is not None and day < lo) or (hi is not None and day > hi):
                continue
            if part.get("exit_reason") == "end_of_data":
                forced = day if forced is None else min(forced, day)
            realized[day] = realized.get(day, 0.0) + float(part["pnl"])
    out = pd.Series(0.0, index=index)
    if realized:
        booked = pd.Series(realized).sort_index().cumsum()
        booked.index = pd.DatetimeIndex(booked.index)
        out = booked.reindex(index.union(booked.index)).ffill().fillna(0.0).reindex(index)
    if held is not None and len(held) and name is not None:
        rows = held[held["asset"] == name]
        if forced is not None:
            rows = rows[rows["date"] < forced]
        out = out + rows.groupby("date")["unrealized"].sum().reindex(index).fillna(0.0)
    return out


def _daily(dollars: pd.DataFrame) -> pd.DataFrame:
    """Cumulative dollars -> each day's change (the first day's change is its whole value)."""
    daily = dollars.diff()
    daily.iloc[0] = dollars.iloc[0]
    return daily


def _share_of_equity(daily: pd.DataFrame, equity: pd.Series, first=None) -> pd.DataFrame:
    """Each day's dollar change as a share of the account's equity the day before (`first`: the equity before the first day, when known)."""
    return daily.div(equity.shift(1).fillna(equity.iloc[0] if first is None else first), axis=0).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(lower=-1.0)


def _compound(dollars: pd.DataFrame, equity: pd.Series) -> pd.DataFrame:
    """Each market's daily profit as a share of the account's equity the day before, compounded: 'the account as if only this market's trades had counted'. Measured against the starting capital
    a late profit of a grown account would look huge, and against a per-market slice it would be meaningless (position sizes are set against the whole account), so the shares are taken day by day."""
    return (1.0 + _share_of_equity(_daily(dollars), equity)).cumprod() - 1.0


def asset_frames(port: dict):
    """How much each market contributed, from ONE full simulation (a backtest, or a re-run optimizer trial): {'measures': {BOOKED: cumulative profit in $ with only the closed units (a step when a unit
    closes), MTM: the same plus the open profit day by day (only when the engine kept its daily record), each with one column per market that traded plus 'Account' = the account's gain; COMPOUNDED:
    fractions}, 'start': the starting capital, 'dollars': final profit per market, 'other': what no market explains, 'note': text}. None when there is nothing to draw. The markets' profits add up to the
    account's gain."""
    equity = pd.Series(port["equity_curve"]).dropna()
    traded = [m for m, ts in port["trades_by_asset"].items() if ts]
    if len(equity) < 3 or not traded:
        return None
    start = float(port["starting_capital"])
    held = port.get("positions_history")
    booked = pd.DataFrame({m: asset_dollars(port["trades_by_asset"][m], equity.index, None, m) for m in traded})
    measures = {}
    account = equity - start
    measures[BOOKED] = booked.assign(Account=account)
    with_open = booked
    if held is not None and len(held):
        with_open = pd.DataFrame({m: asset_dollars(port["trades_by_asset"][m], equity.index, held, m) for m in traded})
        measures[MTM] = with_open.assign(Account=account)
    measures[COMPOUNDED] = _compound(with_open, equity)
    idle = [m for m, ts in port["trades_by_asset"].items() if not ts]
    return {"measures": measures, "start": start, "dollars": booked.iloc[-1].sort_values(ascending=False), "other": float(account.iloc[-1] - booked.iloc[-1].sum()),
            "note": "Counted after the slippage, spread and commission of each market's own trades" + (f". No trades: {', '.join(idle)}." if idle else ".")}


def _money(v: float) -> str:
    sign = "-" if v < 0 else ""
    v = abs(v)
    for limit, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if v >= limit:
            return f"{sign}${v / limit:,.1f}{suffix}"
    return f"{sign}${v:,.0f}"


def _pct(v: float) -> str:
    """A percentage for a label: 218.7%, 26,390%, 26.4M%."""
    if abs(v) >= 1e6:
        return f"{v / 1e6:,.1f}M%"
    return f"{v:,.0f}%" if abs(v) >= 1e4 else f"{v:,.1f}%"


def asset_table(data: dict, with_compounded: bool = False):
    """(table, notes) for the per-market block: one row per market with its dollar profit, its return on the starting capital and its share of the account's gain (the shares add up to 100%); with
    `with_compounded` (or when there are no dollars, a walk-forward without its stitched curve) also its compounded return, and a note that says plainly when that and the dollars disagree in sign for a
    market (they can: the compounded return counts every year by the size of the account then, the dollars are dominated by the late, large account)."""
    first = next(iter(data["measures"].values()))
    markets = [c for c in first.columns if c != "Account"]
    table = pd.DataFrame({"Market": markets})
    dollars = data.get("dollars")
    compounded = data["measures"].get(COMPOUNDED)
    other = data.get("other") or 0.0
    start, gain = data.get("start"), None
    if dollars is not None:
        account = next((f for k, f in data["measures"].items() if k != COMPOUNDED and "Account" in f.columns), None)
        gain = float(account["Account"].iloc[-1]) if account is not None else float(dollars.sum()) + other
        table["Profit ($)"] = [round(float(dollars.get(m, np.nan))) for m in markets]
        if start:
            table["Return on the starting capital (%)"] = [round(p / start * 100.0, 1) for p in table["Profit ($)"]]
        if gain != 0:
            table["Share of the gain (%)"] = table["Profit ($)"] / gain * 100.0
    show_compounded = compounded is not None and (with_compounded or dollars is None)
    if show_compounded:
        table["Compounded return (%)"] = [round(float(compounded.iloc[-1][m]) * 100.0, 1) for m in markets]
    table = table.sort_values("Profit ($)" if dollars is not None else "Compounded return (%)", ascending=False)
    notes = []
    if gain and abs(other) >= 0.001 * abs(gain):          # what no market's trades explain (the flat-% cost model's holding cost is charged to the account, not to a trade): shown, so the rows add up
        row = {"Market": OTHER, "Profit ($)": round(other)}
        if "Return on the starting capital (%)" in table.columns:
            row["Return on the starting capital (%)"] = round(other / start * 100.0, 1)
        if "Share of the gain (%)" in table.columns:
            row["Share of the gain (%)"] = other / gain * 100.0
        table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
        notes.append(f"{OTHER} ({_money(other)}): the part of the account's gain that no market's trades explain, so that the rows add up to it. With the flat-% cost model it is the holding cost charged to the "
                     "account; with Interactive Brokers costs it is zero.")
    if show_compounded and dollars is not None:
        split = [(m, c, d) for m, c, d in zip(table["Market"], table["Compounded return (%)"], table["Profit ($)"]) if m != OTHER and (c > 0) != (d > 0)]
        if split:
            notes.append("These two measures can disagree: " + "; ".join(f"{m} is {c:+,.0f}% compounded but {_money(d)} in dollars" for m, c, d in split)
                         + ". Compounded weighs every year by the size of the account at the time, so growth earned in the early decades counts fully; dollars are added up as they are, so the late years, "
                         "when the account is far larger, dominate them.")
    return table, notes


def _bars(table: pd.DataFrame):
    """Horizontal bars: each market's profit in dollars, the dollar amount and its share of the gain written at the end of the bar (green gains, red losses, grey for what no market explains)."""
    t = pd.DataFrame({"market": table["Market"], "profit": table["Profit ($)"].astype(float)})
    share = table["Share of the gain (%)"] if "Share of the gain (%)" in table.columns else None
    t["label"] = [f"{_money(p)}" + (f"  ·  {s:.0f}% of the gain" if share is not None else "") for p, s in zip(t["profit"], share if share is not None else t["profit"])]
    t["kind"] = np.where(t["market"] == OTHER, "other", np.where(t["profit"] >= 0, "gain", "loss"))
    t["label_x"] = t["profit"].clip(lower=0.0)
    order = list(t["market"])
    base = alt.Chart(t).encode(y=alt.Y("market:N", sort=order, title=None, axis=alt.Axis(labelLimit=260)))
    bars = base.mark_bar().encode(x=alt.X("profit:Q", title="Profit ($)", axis=alt.Axis(format="$,.2s", labelExpr="replace(datum.label, 'G', 'B')")),
                                  color=alt.Color("kind:N", legend=None, scale=alt.Scale(domain=["gain", "loss", "other"], range=[GREEN, RED, GREY])),
                                  tooltip=["market:N", alt.Tooltip("profit:Q", format="$,.0f"), "label:N"])
    text = base.mark_text(align="left", dx=5, fontSize=12).encode(x="label_x:Q", text="label:N")          # a loss's label sits just right of the zero line, clear of the market names
    return alt.layer(bars, text).properties(height=max(120, 30 * len(t) + 30), padding={"left": 5, "right": 190, "top": 5, "bottom": 5})


def _spread(values, lo: float, hi: float, gap_fraction: float, symlog_constant=None):
    """Heights for the end-of-line labels: as close to each line's end value as possible but never closer than `gap_fraction` of the axis range, so they stay readable instead of printing on top of each
    other (done on the screen scale: linear, or symmetric log when `symlog_constant` is given)."""
    values = np.asarray(values, float)
    if symlog_constant:
        fwd = lambda v: np.sign(v) * np.log10(1.0 + np.abs(v) / symlog_constant)
        inv = lambda t: np.sign(t) * symlog_constant * (10.0 ** np.abs(t) - 1.0)
    else:
        fwd = inv = lambda v: v
    t = fwd(values)
    gap = max(float(fwd(hi) - fwd(lo)), 1e-12) * gap_fraction
    order = np.argsort(t)
    pos = t[order].copy()
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    pos += float(np.mean(t) - np.mean(pos))          # keep the cluster centred on where its lines really end
    out = np.empty_like(pos)
    out[order] = pos
    return inv(out)


def _asset_chart(frame: pd.DataFrame, kind: str, symlog: bool, start=None):
    """The lines. kind: 'pct' (the frame is in dollars, drawn as % of the starting capital `start`), 'usd' (dollars) or 'compounded' (fractions, drawn as %)."""
    factor = {"pct": 100.0 / start if start else 100.0, "usd": 1.0, "compounded": 100.0}[kind]
    weekly = (frame * factor).resample("W").last().dropna(how="all")
    weekly.index.name = "date"
    long = weekly.reset_index().melt("date", var_name="market", value_name="value").dropna()
    markets = [c for c in frame.columns if c != "Account"]
    color = alt.Color("market:N", legend=None, scale=alt.Scale(domain=markets, scheme="category20"))
    if kind == "usd":
        y_axis = alt.Axis(format="$,.2s", labelExpr="replace(datum.label, 'G', 'B')")
        y_title, constant, tip = "Cumulative profit ($)", 100_000, alt.Tooltip("value:Q", format="$,.0f", title="profit")
    else:
        y_axis = alt.Axis(format=",.0f", labelExpr="datum.label + '%'")
        y_title = "Return on the starting capital" if kind == "pct" else "Compounded return from the strategy's trades"
        constant, tip = 100, alt.Tooltip("value:Q", format=",.1f", title="return %")
    y_scale = alt.Scale(type="symlog", constant=constant) if symlog else alt.Scale(type="linear")          # symlog: linear near zero, logarithmic beyond (small early dips are not blown up)
    lines = alt.Chart(long[long["market"] != "Account"]).mark_line().encode(
        x=alt.X("date:T", title=None), y=alt.Y("value:Q", title=y_title, scale=y_scale, axis=y_axis), color=color, tooltip=["date:T", "market:N", tip])
    layers = [lines]
    if "Account" in frame.columns:
        layers.append(alt.Chart(long[long["market"] == "Account"]).mark_line(color=GREY, strokeDash=[5, 4], strokeWidth=2).encode(
            x="date:T", y=alt.Y("value:Q", scale=y_scale), tooltip=["date:T", alt.Tooltip("value:Q", format=",.1f", title="account")]))
    last = (frame.iloc[-1] * factor).dropna().rename("value").rename_axis("market").reset_index()
    last["date"] = frame.index[-1]
    last["label_y"] = _spread(last["value"], float(long["value"].min()), float(long["value"].max()), 0.045, constant if symlog else None)
    last["label"] = [f"{m}  {_money(v) if kind == 'usd' else _pct(v)}" for m, v in zip(last["market"], last["value"])]
    layers.append(alt.Chart(last[last["market"] != "Account"]).mark_text(align="left", dx=6, fontSize=11).encode(x="date:T", y=alt.Y("label_y:Q", scale=y_scale), text="label:N", color=color))
    if "Account" in frame.columns:
        layers.append(alt.Chart(last[last["market"] == "Account"]).mark_text(align="left", dx=6, fontSize=11, color=GREY, fontWeight="bold").encode(x="date:T", y=alt.Y("label_y:Q", scale=y_scale), text="label:N"))
    return alt.layer(*layers).properties(height=360, padding={"left": 5, "right": 200, "top": 10, "bottom": 5})


def show_assets(data, key: str, title: str = "How much each market contributed", csv_name: str = "contribution_by_market.csv"):
    """First the answer: a bar for each market (its profit in dollars and its share of the account's gain). Then how it built up: one line per market, as a return on the starting capital (default),
    as dollars, or compounded; by default only closed units (a clean step when a unit closes), with a checkbox for the open positions too. `data` is asset_frames(port)
    (or None: says so plainly). `key` must be unique on the page."""
    st.markdown(f"**{title}**")
    if not data:
        st.caption("No market traded (or there is no detailed record to build this from), so there is no chart by market.")
        return
    table, notes = asset_table(data)
    if "Profit ($)" in table.columns:
        st.altair_chart(_bars(table), width="stretch")
        st.caption("Each bar is what that market's trades added to the account over the whole run, and its share of the account's total gain. " + data["note"])
    units = ([RETURN_U, USD_U] if data.get("dollars") is not None else []) + ([COMPOUNDED_U] if COMPOUNDED in data["measures"] else [])
    span = float(data["dollars"].abs().max()) / float(data.get("start") or 100_000.0) if data.get("dollars") is not None else 0.0
    long_run = span > 50.0          # a market earned more than 50x the starting capital: over decades of compounding the late years swamp the early ones in dollars or % of the start
    unit = st.radio("Show over time", units, horizontal=True, key=f"{key}_unit", index=units.index(COMPOUNDED_U) if long_run and COMPOUNDED_U in units else 0,
                    help="Return on the starting capital: each market's cumulative profit as a percentage of the starting capital (like a return per asset); the lines add up to the account's return. Profit ($): the same in "
                         "dollars. Compounded return: each day's profit of a market as a share of the account's equity the day before, compounded, which keeps the markets comparable across decades as the account "
                         "grows (the early years count as much as the late ones); those lines do not add up to the account.")
    compounded_view = unit == COMPOUNDED_U
    if compounded_view:
        frame, kind = data["measures"][COMPOUNDED], "compounded"
        st.caption("Each line is the account as if only that market's trades had counted, each day's profit taken as a share of the account's equity that day and compounded; the lines do not add up to the account, "
                   "because the markets compound together.")
    else:
        kind = "pct" if unit == RETURN_U else "usd"
        c0, _ = st.columns([2, 4])
        with_open = MTM in data["measures"] and (BOOKED not in data["measures"] or c0.checkbox("Include open positions", value=False, key=f"{key}_open",
                                                                                                 help="Off: a market's line moves only when one of its units closes (a take-profit, a stop, or the end of the data). On: the open profit of what is still held is "
                                                                                                      "added day by day, which makes the lines swing with every price move."))
        frame = data["measures"][MTM if with_open else BOOKED]
        st.caption("The lines add up to the account's return (dashed)." + ("" if with_open else " They move only when a unit closes; the dashed account line includes open positions."))
    c1, c2, _ = st.columns([1.2, 1.6, 3])
    wide = (not compounded_view) and float(frame.drop(columns="Account", errors="ignore").abs().max().max()) > 50.0 * (data.get("start") or 100_000.0)          # lines spanning 50x the starting capital: the late years would flatten the rest
    symlog = c1.toggle("Symmetric log scale", value=wide, key=f"{key}_log_{units.index(unit)}", help="Spreads the lines out when one market grew far more than the others (over decades of compounding the late years dwarf the early ones), and keeps negative values.")
    if "Account" in frame.columns and not c2.checkbox("Show the whole account (dashed)", value=False, key=f"{key}_acct",
                                                      help="The account's own gain: the sum of the markets' lines. It is above every single market, so it is off to keep the markets readable."):
        frame = frame.drop(columns="Account")
    st.altair_chart(_asset_chart(frame, kind, symlog, data.get("start")), width="stretch")
    if compounded_view and data.get("dollars") is not None:
        table, notes = asset_table(data, with_compounded=True)
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "Profit ($)": st.column_config.NumberColumn(format="localized", help="The profit of this market's trades in dollars, all years added up."),
        "Return on the starting capital (%)": st.column_config.NumberColumn(format="localized", help="The same profit as a percentage of the starting capital (profit divided by the starting capital)."),
        "Share of the gain (%)": st.column_config.NumberColumn(format="%.1f", help="This market's profit as a share of the account's gain (adds up to 100%)."),
        "Compounded return (%)": st.column_config.NumberColumn(format="localized", help="The account as if only this market's trades had counted, each day's profit taken as a share of the account's equity that day. "
                                                                                       "It weighs every year by the size of the account then; the dollars are dominated by the late years.")})
    for note in notes:
        st.caption(note)
    st.download_button("Download the contribution by market (CSV)", frame.round(5).to_csv().encode(), csv_name, "text/csv", key=f"{key}_dl")


def show(strategy, benchmark, key: str, title: str = "Relative performance vs buy & hold", csv_name: str = "relative_performance.csv"):
    """Draws the relative-performance block: four tiles, the relative line (log scale by default: a strategy that compounds far above buy & hold would flatten everything else), and the trailing
    12-month lead. `key` must be unique on the page (it names the widgets). Says so plainly when there is no benchmark to compare with."""
    st.markdown(f"**{title}**")
    frame = relative_frame(strategy, benchmark)
    if frame is None:
        st.caption("There is no buy & hold curve to compare with, so no relative performance chart.")
        return
    info = relative_summary(frame)
    st.caption("Strategy equity divided by equal-weight buy & hold of the same markets, both starting at 100 on the first day they share. Above 100 the strategy is ahead of just holding them; a rising "
               "line means it is gaining on them, a falling line that buy & hold is catching up.")
    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Now vs buy & hold", f"{info['relative_now']:,.2f}x", border=True, help="Strategy's final equity relative to buy & hold's, both rebased to the same start: 2.00x = twice as far.")
    t2.metric("Lead per year", f"{info['edge_per_year'] * 100:+.1f}%", border=True, help="The yearly compound growth of the relative line: the strategy's CAGR against buy & hold's, as a ratio.")
    t3.metric("Calendar years ahead", f"{info['years_ahead']} of {info['years']}", border=True, help="Calendar years (the first and last may be partial) in which the strategy returned more than buy & hold.")
    t4.metric("Worst stretch behind", f"{info['worst_gap'] * 100:.0f}%", border=True,
              help="The deepest fall of the relative line from its own highest point: how far the strategy slid back towards (or below) buy & hold at its worst.")
    log_scale = st.toggle("Log scale", value=True, key=f"{key}_log")
    weekly = frame.resample("W").last().dropna(subset=["Relative"])
    weekly.index.name = "date"
    data = weekly.reset_index()
    line = alt.Chart(data).mark_line(color="#1f77b4").encode(
        x=alt.X("date:T", title=None), y=alt.Y("Relative:Q", title="Strategy / buy & hold (100 = equal)", scale=alt.Scale(type="log" if log_scale else "linear", zero=False)),
        tooltip=["date:T", alt.Tooltip("Relative:Q", format=",.1f", title="Relative"), alt.Tooltip("Strategy:Q", format=",.1f"), alt.Tooltip("Buy & hold:Q", format=",.1f")])
    base = alt.Chart(pd.DataFrame({"y": [100.0]})).mark_rule(color=GREY, strokeDash=[4, 4]).encode(y="y:Q")
    st.altair_chart(alt.layer(line, base).properties(height=300), width="stretch")
    lead = data.dropna(subset=["Excess 12m"]).copy()
    if len(lead):
        lead["Ahead"] = lead["Excess 12m"].clip(lower=0)
        lead["Behind"] = lead["Excess 12m"].clip(upper=0)
        st.caption("The strategy's return over the trailing 12 months minus buy & hold's (percentage points): green when it was ahead, red when behind.")
        tip = ["date:T", alt.Tooltip("Excess 12m:Q", format="+.1f", title="12-month lead, pts")]
        ahead = alt.Chart(lead).mark_area(color=GREEN, opacity=0.55).encode(x=alt.X("date:T", title=None), y=alt.Y("Ahead:Q", title=None), tooltip=tip)
        behind = alt.Chart(lead).mark_area(color=RED, opacity=0.55).encode(x="date:T", y="Behind:Q", tooltip=tip)
        st.altair_chart(alt.layer(ahead, behind).properties(height=150), width="stretch")
        if not np.isnan(info["days_ahead_12m"]):
            st.caption(f"Ahead of buy & hold over the trailing 12 months on {info['days_ahead_12m'] * 100:.0f}% of the days.")
    st.download_button("Download the relative performance (CSV)", frame.round(4).to_csv().encode(), csv_name, "text/csv", key=f"{key}_dl")


# ---------------------------------------------------------------------------------------------------------------------------------- margin, day by day
def margin_daily(port: dict):
    """The margin of the account at every daily close, by market, from a full simulation's daily record: {'initial', 'maintenance', 'value'} = DataFrames (date x market, dollars; 0 while the market is not
    held), 'equity', 'total_initial', 'total_maintenance' = Series, 'rates' = {market: (initial, maintenance)}. A market's requirement is the value of what it holds at that day's close times the broker's
    margin rate (the rates are constant over the whole history: today's table; the exchange changes them from time to time, that history is not in the data). None when no margin was modelled
    in the run or there is no daily record (a run without trades, or a result that kept none)."""
    hist, pos = port.get("history"), port.get("positions_history")
    if hist is None or pos is None or not port.get("margin_modelled"):
        return None
    spec, default = port.get("margin_spec") or {}, tuple(port.get("default_margin_rates") or (1.0, 0.5))
    pos = pos.copy()
    pos["initial"] = pos["notional"] * pos["asset"].map(lambda a: spec.get(a, default)[0])
    pos["maintenance"] = pos["notional"] * pos["asset"].map(lambda a: spec.get(a, default)[1])

    def wide(column):
        return pos.pivot_table(index="date", columns="asset", values=column, aggfunc="sum").reindex(hist.index).fillna(0.0)
    initial, maintenance, value = wide("initial"), wide("maintenance"), wide("notional")
    order = list(initial.sum().sort_values(ascending=False).index)
    return {"initial": initial[order], "maintenance": maintenance[order], "value": value[order], "equity": hist["equity"], "total_initial": hist["margin_initial"],
            "total_maintenance": hist["margin_maintenance"], "rates": {a: tuple(spec.get(a, default)) for a in order}}


def cut_margin(data: dict, lo, hi) -> dict:
    """margin_daily's result restricted to the days from `lo` to `hi` inclusive (dates or Timestamps)."""
    lo, hi = pd.Timestamp(lo), pd.Timestamp(hi)
    return {k: (v.loc[lo:hi] if isinstance(v, (pd.DataFrame, pd.Series)) else v) for k, v in data.items()}


def margin_wide_table(data: dict) -> pd.DataFrame:
    """The day-by-day table that goes in the CSV: equity, the account's totals, then each market's initial and maintenance requirement in dollars."""
    frame = pd.DataFrame({"equity": data["equity"], "initial margin (account)": data["total_initial"], "maintenance margin (account)": data["total_maintenance"]})
    for m in data["initial"].columns:
        frame[f"{m} initial"] = data["initial"][m]
        frame[f"{m} maintenance"] = data["maintenance"][m]
    return frame


def contract_margin_daily(port: dict, closes: dict) -> dict:
    """{market: DataFrame(date -> value of ONE contract, initial margin, maintenance margin in dollars)} for every market with a close series: value = the contract's size (the run's size step; 1 when the
    run traded fractions) x the close, requirement = value x the market's margin rate."""
    spec, default, steps = port.get("margin_spec") or {}, tuple(port.get("default_margin_rates") or (1.0, 0.5)), port.get("size_step") or {}
    out = {}
    for m, close in (closes or {}).items():
        if close is None or len(close) == 0:
            continue
        rates = spec.get(m, default)
        value = close.astype(float) * float(steps.get(m, 1.0))
        out[m] = pd.DataFrame({"value of one contract": value, "initial margin": value * rates[0], "maintenance margin": value * rates[1]})
    return out


MARKET_PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]


def market_colors(markets: list) -> alt.Scale:
    """One distinct colour for each of the first ten markets (the page's own theme repeats a colour after seven, which put two markets of a nine-market stack in the same blue); more markets cycle the palette."""
    return alt.Scale(domain=list(markets), range=[MARKET_PALETTE[i % len(MARKET_PALETTE)] for i in range(len(markets))])


def margin_use(data: dict) -> dict:
    """The account's margin as a share of its equity, from margin_daily()'s (cut) result: {'account': DataFrame(date -> initial, maintenance; % of equity, the largest of each week), 'peak_use' / 'average_use':
    the largest / mean initial margin share at a daily close (%), 'peak_day': the day of the peak}. Days with no equity left are left out."""
    equity = data["equity"].where(data["equity"] > 0)
    initial, maintenance = data["total_initial"] / equity * 100.0, data["total_maintenance"] / equity * 100.0
    account = pd.DataFrame({"initial": initial, "maintenance": maintenance}).resample("W").max().dropna(how="all")
    account.index.name = "date"
    valid = initial.dropna()
    return {"account": account, "peak_use": float(valid.max()) if len(valid) else float("nan"), "average_use": float(valid.mean()) if len(valid) else float("nan"),
            "peak_day": valid.idxmax() if len(valid) else data["equity"].index[0]}


def margin_share_by_market(data: dict, column: str) -> pd.DataFrame:
    """Each market's margin (column = 'initial' or 'maintenance') as a share of the account's equity (%), the mean of each week, markets that were never held left out. Stacked, the columns add up to the
    week's average margin use of the whole account."""
    equity = data["equity"].where(data["equity"] > 0)
    share = data[column].div(equity, axis=0) * 100.0
    weekly = share.resample("W").mean()
    weekly.index.name = "date"
    return weekly.loc[:, weekly.sum() > 0]


def margin_market_summary(data: dict, column: str) -> pd.DataFrame:
    """One row per market that was held: the days held, its margin as a share of equity (%) on average over the days it was held and at its peak, and its share of all the margin held (%)."""
    equity = data["equity"].where(data["equity"] > 0)
    share = data[column].div(equity, axis=0) * 100.0
    total = float(data[column].to_numpy().sum())
    rows = []
    for m in data[column].columns:
        held = data["value"][m] > 0
        if not held.any():
            continue
        rows.append({"Market": m, "Days held": int(held.sum()), "Average, % of equity": float(share[m][held].mean()), "Peak, % of equity": float(share[m].max()),
                     "Share of all margin used, %": float(data[column][m].sum() / total * 100.0) if total > 0 else float("nan")})
    return pd.DataFrame(rows).sort_values("Share of all margin used, %", ascending=False) if rows else pd.DataFrame()


def show_margin(port: dict, closes: dict, key: str, title: str = "Margin, day by day", csv_name: str = "margin_by_market_daily.csv"):
    """What each market needed as initial and maintenance margin on every day of the run (what the account held), the account's totals against its equity, one chosen day in detail, and what ONE contract
    of each market needed on each day. `closes` = {market: Series of closes} for the one-contract part (None leaves it out). `key` must be unique on the page."""
    st.markdown(f"**{title}**")
    data = margin_daily(port)
    if data is None:
        st.caption("No margin was modelled in this run (no broker margin rates, or margin switched off in a mode that does not model it), or the run kept no daily record.")
        return
    first_day, last_day = data["equity"].index[0].date(), data["equity"].index[-1].date()
    picked = st.date_input("Show from - until", value=(first_day, last_day), min_value=first_day, max_value=last_day, key=f"{key}_range",
                           help="Pick the stretch of the run to look at: the charts, the one-day picker, the one-contract chart and the CSV files all cover only these days. Click the first day, then the last.")
    lo, hi = (picked[0], picked[1]) if isinstance(picked, (tuple, list)) and len(picked) == 2 else (first_day, last_day)          # one click so far: show everything
    data = cut_margin(data, lo, hi)
    if not len(data["equity"]):
        st.caption("No day of the run falls in this stretch.")
        return
    idx = data["equity"].index
    st.caption("Every daily close the engine values what each market holds and multiplies it by the broker's margin rate: the initial margin is what opening needs, the maintenance margin is the floor the account's equity "
               "must stay above (below it positions are sold down). The rates are today's table held constant over the whole history; real exchange margins changed over the years and that history is not in the data.")
    use = margin_use(data)
    peak_day = use["peak_day"]
    percent = st.radio("Show the margin as", ["% of equity", "Dollars"], horizontal=True, key=f"{key}_unit",
                       help="% of equity reads the same in every year, however big the account has grown (the account may be worth thousands of times its start, which flattens a chart in dollars). Dollars is the same data in money.") == "% of equity"
    if percent:
        account = use["account"].rename(columns={"initial": "Initial margin", "maintenance": "Maintenance margin"})
        long = account.reset_index().melt("date", var_name="series", value_name="pct")
        top = max(110.0, float(long["pct"].max()) * 1.05) if len(long) else 110.0
        scale = alt.Scale(domain=[0, top], nice=False)
        lines = alt.Chart(long).mark_line().encode(x=alt.X("date:T", title=None), y=alt.Y("pct:Q", title="% of equity (weekly peak)", scale=scale),
                                                   color=alt.Color("series:N", title=None, scale=alt.Scale(domain=["Initial margin", "Maintenance margin"], range=["#1f77b4", "#ff7f0e"]), legend=alt.Legend(orient="bottom")),
                                                   tooltip=["date:T", "series:N", alt.Tooltip("pct:Q", format=".1f", title="% of equity")])
        full = alt.Chart(pd.DataFrame({"pct": [100.0]})).mark_rule(strokeDash=[5, 4], color=GREY).encode(y=alt.Y("pct:Q", scale=scale))
        st.altair_chart(alt.layer(lines, full).properties(height=260), width="stretch")
        st.caption(f"What the open positions needed, as a share of the account's equity. At 100% (dashed line) the maintenance margin equals the equity: positions get sold down. The initial margin is what opening needs, "
                   f"so new positions are only opened while it is below 100%. In this stretch the initial margin averaged {use['average_use']:.0f}% of equity and peaked at {use['peak_use']:.0f}% at a daily close ({peak_day.date()}).")
    else:
        acct = pd.DataFrame({"Equity": data["equity"], "Initial margin": data["total_initial"], "Maintenance margin": data["total_maintenance"]}).resample("W").max()
        acct.index.name = "date"
        long = acct.reset_index().melt("date", var_name="series", value_name="usd")
        st.altair_chart(alt.Chart(long).mark_line().encode(x=alt.X("date:T", title=None), y=alt.Y("usd:Q", title="Dollars (weekly peak)", scale=alt.Scale(type="log", zero=False)),
                                                           color=alt.Color("series:N", title=None, legend=alt.Legend(orient="bottom")), tooltip=["date:T", "series:N", alt.Tooltip("usd:Q", format=",.0f")]).properties(height=240), width="stretch")
        st.caption(f"The account's equity against the margin it needed (log scale, weekly peaks). The most margin used in this stretch: {use['peak_use']:.0f}% of equity at a daily close ({peak_day.date()}).")
    which = st.radio("Margin by market", ["Initial margin held", "Maintenance margin held"], horizontal=True, key=f"{key}_which")
    column = "initial" if which.startswith("Initial") else "maintenance"
    if percent:
        stack = margin_share_by_market(data, column)
        if stack.shape[1]:
            order = list(stack.sum().sort_values(ascending=False).index)
            st.altair_chart(alt.Chart(stack.reset_index().melt("date", var_name="market", value_name="pct")).mark_area().encode(
                x=alt.X("date:T", title=None), y=alt.Y("pct:Q", title="% of equity (weekly avg)", stack=True), color=alt.Color("market:N", title=None, scale=market_colors(order), legend=alt.Legend(orient="bottom")),
                order=alt.Order("market:N", sort="ascending"), tooltip=["date:T", "market:N", alt.Tooltip("pct:Q", format=".1f", title="% of equity")]).properties(height=300), width="stretch")
            st.caption("Each market's share of the account's equity that was tied up as margin; the stacked height is the whole account's margin use (a weekly average, so it sits below the peaks in the chart above).")
    else:
        stack = data[column].resample("W").max()
        stack.index.name = "date"
        stack = stack.loc[:, stack.sum() > 0]
        if stack.shape[1]:
            st.altair_chart(alt.Chart(stack.reset_index().melt("date", var_name="market", value_name="usd")).mark_area().encode(
                x=alt.X("date:T", title=None), y=alt.Y("usd:Q", title="Dollars (weekly peak, stacked)", stack=True), color=alt.Color("market:N", title=None, scale=market_colors(list(stack.columns)), legend=alt.Legend(orient="bottom")),
                tooltip=["date:T", "market:N", alt.Tooltip("usd:Q", format=",.0f")]).properties(height=240), width="stretch")
    summary = margin_market_summary(data, column)
    if len(summary):
        st.markdown("**Which markets used the margin**")
        st.dataframe(summary, hide_index=True, width="stretch", column_config={"Days held": st.column_config.NumberColumn(format="localized"), "Average, % of equity": st.column_config.NumberColumn(format="%.1f"),
                                                                              "Peak, % of equity": st.column_config.NumberColumn(format="%.1f"), "Share of all margin used, %": st.column_config.NumberColumn(format="%.1f")})
        st.caption("Average = the market's margin as a share of equity over the days it was held; peak = its largest share on any one day; share of all margin = its part of every dollar of margin held over the stretch.")
    st.markdown("**One day in detail**")
    day = st.date_input("Day", value=peak_day.date(), min_value=idx[0].date(), max_value=idx[-1].date(), key=f"{key}_day_{lo}_{hi}", help="The default is the day the margin used was the largest share of equity.")
    row = idx[idx.get_indexer([pd.Timestamp(day)], method="nearest")[0]]
    held = [m for m in data["initial"].columns if data["value"].at[row, m] > 0]
    detail = pd.DataFrame([{"Market": m, "Value held ($)": data["value"].at[row, m], "Initial margin ($)": data["initial"].at[row, m], "Maintenance margin ($)": data["maintenance"].at[row, m],
                            "Initial rate (%)": data["rates"][m][0] * 100, "Maintenance rate (%)": data["rates"][m][1] * 100, "Initial margin, % of equity": data["initial"].at[row, m] / data["equity"].at[row] * 100} for m in held])
    equity_day = float(data["equity"].at[row])
    t1, t2, t3 = st.columns(3)
    t1.metric(f"Equity on {row.date()}", f"${equity_day:,.0f}", border=True)
    t2.metric("Free margin (equity - initial)", f"${equity_day - float(data['total_initial'].at[row]):,.0f}", border=True, help="What the account could still put up as initial margin for new positions.")
    t3.metric("Room before a margin call (equity - maintenance)", f"${equity_day - float(data['total_maintenance'].at[row]):,.0f}", border=True, help="A margin call (positions sold down) happens when this reaches zero at a daily close.")
    if len(detail):
        st.dataframe(detail, hide_index=True, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.1f" if "%" in c else "localized") for c in detail.columns if c != "Market"})
    else:
        st.caption("Nothing was held on that day.")
    st.download_button("Download the margin by market, every day (CSV)", margin_wide_table(data).round(2).to_csv().encode(), csv_name, "text/csv", key=f"{key}_dl")
    per_contract = {m: f.loc[pd.Timestamp(lo):pd.Timestamp(hi)] for m, f in contract_margin_daily(port, closes).items()} if closes else {}
    per_contract = {m: f for m, f in per_contract.items() if len(f)}
    if per_contract:
        st.markdown("**One contract of a market, day by day**")
        market = st.selectbox("Market", list(per_contract), key=f"{key}_contract_market",
                              help="What ONE contract of this market (the run's contract size) was worth and needed as margin on each day of the price history, whether or not the strategy held it.")
        frame = per_contract[market][["initial margin", "maintenance margin"]].resample("W").last()
        frame.index.name = "date"
        st.altair_chart(alt.Chart(frame.reset_index().melt("date", var_name="series", value_name="usd")).mark_line().encode(
            x=alt.X("date:T", title=None), y=alt.Y("usd:Q", title="Dollars per contract", scale=alt.Scale(type="log", zero=False)), color=alt.Color("series:N", title=None, legend=alt.Legend(orient="bottom")),
            tooltip=["date:T", "series:N", alt.Tooltip("usd:Q", format=",.0f")]).properties(height=220), width="stretch")
        last = per_contract[market].iloc[-1]
        step = (port.get("size_step") or {}).get(market)
        st.caption(f"Last day ({per_contract[market].index[-1].date()}): one contract" + (f" (size {step:g})" if step else " (size 1)") + f" is worth ${last['value of one contract']:,.0f} and needs ${last['initial margin']:,.0f} initial / ${last['maintenance margin']:,.0f} maintenance.")
        every = pd.concat({m: f[["value of one contract", "initial margin", "maintenance margin"]] for m, f in per_contract.items()}, axis=1)
        every.columns = [f"{m} {c}" for m, c in every.columns]
        st.download_button("Download one contract of every market, every day (CSV)", every.round(2).to_csv().encode(), csv_name.replace(".csv", "_per_contract.csv"), "text/csv", key=f"{key}_dl_contract")


# ---------------------------------------------------------------------------------------------------------------------------------- trades: the clean table and the winners / losers by year
EXIT_LABELS = {"SL": "Stop loss", "scale_out": "Take profit", "end_of_data": "Still open at the end", "exit_channel": "Channel exit", "exposure_trim": "Exposure trim", "margin_call": "Margin call",
               "time_stop": "Time stop", "trailing_stop_low": "Trailing stop", "chandelier_exit": "Chandelier exit", "giveback_stop": "Giveback stop", "regime_scale_out": "Regime take profit"}
TRADE_COLUMNS = ["Market", "Opened", "Closed", "Days", "Units", "Exit", "P&L ($)", "% of account", "R"]


def _flat_trades(trades) -> list:
    """A list of trade dicts from a list, or from {market: [trades]}; open trades without an exit date are left out."""
    items = [t for ts in trades.values() for t in (ts or [])] if isinstance(trades, dict) else list(trades or [])
    return [t for t in items if t.get("exit_date") is not None]


def _account_base(t: dict) -> float:
    """The account's equity when the trade was opened (its first unit's equity at entry; the equity after the trade less its profit when that is missing). NaN when neither is known."""
    units = t.get("unit_details") or []
    eq = units[0].get("equity_at_entry") if units else None
    if eq is None or not np.isfinite(eq) or eq <= 0:
        eq = (t.get("equity_after") or 0.0) - float(t["pnl"])
    return float(eq) if eq is not None and np.isfinite(eq) and eq > 0 else float("nan")


def trade_table(trades_by_market: dict) -> pd.DataFrame:
    """One row per trade (the whole stretch from the first entry to the last exit, all its units), newest exit first: market, opened, closed, days held, units, how it ended, profit in dollars after
    costs, the same as a % of the account's equity when it was opened, and the R multiple (profit / the money risked at entry)."""
    rows = []
    for market, ts in trades_by_market.items():
        for t in _flat_trades(ts):
            if not t.get("entry_dates"):
                continue
            opened, closed = pd.Timestamp(min(t["entry_dates"])), pd.Timestamp(t["exit_date"])
            base, risk = _account_base(t), float(t.get("total_risk_amount") or 0.0)
            reason = str(t.get("exit_reason"))
            rows.append({"Market": market, "System": str(t.get("system") or ""), "Opened": opened.date(), "Closed": closed.date(), "Days": int((closed - opened).days), "Units": int(t["n_units"]),
                         "Exit": EXIT_LABELS.get(reason, reason.replace("_", " ").capitalize()), "P&L ($)": float(round(t["pnl"])),
                         "% of account": float(t["pnl"]) / base * 100.0 if np.isfinite(base) else float("nan"), "R": float(t["pnl"]) / risk if risk > 0 else float("nan")})
    frame = pd.DataFrame(rows, columns=["Market", "System"] + TRADE_COLUMNS[1:])
    if frame["System"].nunique() <= 1:
        frame = frame.drop(columns="System")                                    # a run with one system (the lean app) needs no such column
    return frame.sort_values(["Closed", "Opened"], ascending=False, kind="stable").reset_index(drop=True) if len(frame) else frame


def _averages(frame: pd.DataFrame) -> dict:
    """Mean profit as a % of the account, in R and in dollars of the rows in `frame` (a trade_rows() frame): NaN for a side with no trades."""
    def mean(column):
        values = frame[column].dropna()
        return float(values.mean()) if len(values) else float("nan")
    return {"n": int(len(frame)), "pct": mean("pct"), "r": mean("r"), "usd": mean("pnl")}


def trade_rows(trades) -> pd.DataFrame:
    """The numbers behind the averages: per closed trade its exit year, profit ($), profit as a % of the account when it was opened (pct) and in R (r)."""
    rows = []
    for t in _flat_trades(trades):
        base, risk = _account_base(t), float(t.get("total_risk_amount") or 0.0)
        pnl = float(t["pnl"])
        rows.append({"year": int(pd.Timestamp(t["exit_date"]).year), "pnl": pnl, "pct": pnl / base * 100.0 if np.isfinite(base) else float("nan"), "r": pnl / risk if risk > 0 else float("nan")})
    return pd.DataFrame(rows, columns=["year", "pnl", "pct", "r"])


def trade_summary(trades) -> dict:
    """Over every closed trade: {'trades', 'wins', 'losses', 'win_rate', 'win': averages of the winners, 'loss': averages of the losers (each {'n', 'pct', 'r', 'usd'}), 'ratio'}. A winner made money
    (profit above zero); every other trade is a loser. 'ratio' = the average winner over the average loser in R (the same in every year of the account's growth, unlike dollars); NaN without both."""
    rows = trade_rows(trades)
    win, loss = _averages(rows[rows["pnl"] > 0]), _averages(rows[rows["pnl"] <= 0])
    ratio = win["r"] / abs(loss["r"]) if np.isfinite(win["r"]) and np.isfinite(loss["r"]) and loss["r"] != 0 else float("nan")
    return {"trades": int(len(rows)), "wins": win["n"], "losses": loss["n"], "win_rate": win["n"] / len(rows) if len(rows) else float("nan"), "win": win, "loss": loss, "ratio": ratio}


def trade_year_stats(trades) -> pd.DataFrame:
    """One row per calendar year in which a trade closed (the year of the last exit): 'Trades', 'Win rate %', the average winning and losing trade as a % of the account ('Avg win %', 'Avg loss %') and in
    R ('Avg win R', 'Avg loss R'). Indexed by the year (int)."""
    rows = trade_rows(trades)
    out = []
    for year, g in rows.groupby("year"):
        win, loss = _averages(g[g["pnl"] > 0]), _averages(g[g["pnl"] <= 0])
        out.append({"year": int(year), "Trades": int(len(g)), "Win rate %": win["n"] / len(g) * 100.0, "Avg win %": win["pct"], "Avg loss %": loss["pct"], "Avg win R": win["r"], "Avg loss R": loss["r"]})
    return pd.DataFrame(out, columns=["year", "Trades", "Win rate %", "Avg win %", "Avg loss %", "Avg win R", "Avg loss R"]).set_index("year")


TRADE_YEAR_FORMATS = {"Trades": "%d", "Win rate %": "%.0f", "Avg win %": "%+.2f", "Avg loss %": "%+.2f", "Avg win R": "%+.2f", "Avg loss R": "%+.2f"}


def trade_year_config() -> dict:
    """st.dataframe column_config for the trade_year_stats() columns."""
    return {c: st.column_config.NumberColumn(format=f) for c, f in TRADE_YEAR_FORMATS.items()}


def show_trade_averages(trades):
    """Four tiles: the average winning trade and the average losing trade (as a % of the account when the trade was opened, with the R multiple and the number of trades beneath), the ratio of the two in R,
    and how many trades won. Nothing is drawn without a closed trade. Returns the trade_summary() it drew."""
    s = trade_summary(trades)
    if not s["trades"]:
        return s
    fmt = lambda v, f: "n/a" if not np.isfinite(v) else f % v
    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Average winning trade", fmt(s["win"]["pct"], "%+.2f%%"), delta=f"{fmt(s['win']['r'], '%+.2f')} R · {s['wins']:,} trades", delta_color="off", border=True,
              help=f"The average profit of the trades that made money: as a share of the account when each was opened (so a trade from 1960 and one from 2020 count alike), in R (profit / the money risked), and in dollars: ${s['win']['usd']:,.0f} on average (dollars grow with the account).")
    t2.metric("Average losing trade", fmt(s["loss"]["pct"], "%+.2f%%"), delta=f"{fmt(s['loss']['r'], '%+.2f')} R · {s['losses']:,} trades", delta_color="off", border=True,
              help=f"The average result of the trades that did not make money, the same measures: ${s['loss']['usd']:,.0f} on average in dollars.")
    t3.metric("Winner / loser ratio", fmt(s["ratio"], "%.2f"), border=True, help="The average winning trade divided by the average losing trade, both in R. Above 1: the winners are bigger than the losers; with a win rate below 50% the strategy needs this to be well above 1.")
    t4.metric("Winning trades", f"{s['wins']:,}/{s['trades']:,}", delta=f"{s['win_rate'] * 100:.0f}%", delta_color="off", border=True)
    st.caption("The average winning and losing trade: the % is the profit as a share of the account's equity when the trade was opened (a 1960 trade and a 2020 trade count alike); R is the profit divided by the money risked at entry.")
    return s


def short_money(v: float) -> str:
    """A signed dollar amount short enough to read down a column: +17,970 / -2,351 as they are, +1.65M / -2.4B from a million up (the table still sorts on the exact number)."""
    if not np.isfinite(v):
        return "n/a"
    a = abs(v)
    body = f"{a / 1e9:.2f}B" if a >= 1e9 else (f"{a / 1e6:.2f}M" if a >= 1e6 else f"{a:,.0f}")
    return ("-" if v < 0 else "+") + body


def show_trades(trades_by_market: dict, key: str, csv_name: str, full_frame: pd.DataFrame = None):
    """The trades as a clean table (see trade_table) newest first, with filters for the market, the way the trade ended and the result, a one-line summary of what is shown, green / red profit numbers and a
    CSV download of the shown rows; `full_frame` (the engine's own per-trade table with every column) gets a second download. `key` must be unique on the page."""
    table = trade_table(trades_by_market)
    if not len(table):
        st.caption("No trades.")
        return
    f1, f2, f3 = st.columns([2, 2, 1.4])
    markets = f1.multiselect("Market", sorted(table["Market"].unique()), key=f"{key}_market", placeholder="All markets")
    exits = f2.multiselect("How it ended", sorted(table["Exit"].unique()), key=f"{key}_exit", placeholder="All")
    result = f3.radio("Result", ["All", "Winners", "Losers"], horizontal=True, key=f"{key}_result")
    shown = table
    if markets:
        shown = shown[shown["Market"].isin(markets)]
    if exits:
        shown = shown[shown["Exit"].isin(exits)]
    if result == "Winners":
        shown = shown[shown["P&L ($)"] > 0]
    elif result == "Losers":
        shown = shown[shown["P&L ($)"] <= 0]
    if not len(shown):
        st.caption("No trade matches these filters.")
        return
    wins = int((shown["P&L ($)"] > 0).sum())
    st.caption(f"{len(shown):,} of {len(table):,} trades, newest first · {wins / len(shown) * 100:.0f}% won · P&L ${shown['P&L ($)'].sum():,.0f} after costs (M = million, B = billion; the CSV has the exact numbers). "
               f"'% of account' is the profit as a share of the account's equity when the trade was opened; R is the profit divided by the money risked at entry. A trade counts all its units, from the first entry to the last exit.")
    show = shown.reset_index(drop=True)
    if len(show) * len(show.columns) <= 150_000:                   # colours only while the table is small enough to style (pandas stops past ~260,000 cells)
        colour = lambda v: "" if not np.isfinite(v) or v == 0 else f"color: {GREEN if v > 0 else RED}"
        styler = show.style
        styler = (styler.map if hasattr(styler, "map") else styler.applymap)(colour, subset=["P&L ($)", "% of account", "R"])             # Styler.map needs pandas 2.1; applymap is the same on older ones
        show = styler.format({"P&L ($)": short_money, "% of account": "{:+.2f}", "R": "{:+.2f}"}, na_rep="n/a")
    st.dataframe(show, hide_index=True, width="stretch", height=520)
    d1, d2, _ = st.columns([1.3, 1.6, 3])
    d1.download_button("Download this table (CSV)", shown.to_csv(index=False).encode(), csv_name, "text/csv", key=f"{key}_dl")
    if full_frame is not None and len(full_frame):
        d2.download_button("Download with every column (CSV)", full_frame.to_csv(index=False).encode(), csv_name.replace(".csv", "_all_columns.csv"), "text/csv", key=f"{key}_dl_full")
