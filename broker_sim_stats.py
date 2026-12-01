"""The broker replay's Statistics tab: the labs' result views for the replayed account. Every number comes from the labs' own functions (td.performance_stats, the equal-weight buy & hold,
core.yearly_table and core.return_summary, relative_performance's trade averages and drawdown chart with its crisis marks); only the page layout is written here. Replayed from the first test window,
a walk-forward shows exactly the labs' walk-forward figures (test_broker_sim.py checks it)."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import mh_wf_core as core
import relative_performance as relperf


def fmt_pct(v, digits: int = 1) -> str:
    return f"{v * 100:.{digits}f}%" if v is not None and np.isfinite(v) else "n/a"


def money(v) -> str:
    """Full dollars, shortened from a billion up so a tile never cuts the number off (the tile's help gives it in full)."""
    if v is None or not np.isfinite(v):
        return "n/a"
    sign, a = "-" if v < 0 else "", abs(v)
    if a >= 1e12:
        return f"{sign}${a / 1e12:,.2f}T"
    return f"{sign}${a / 1e9:,.2f}B" if a >= 1e9 else f"{sign}${a:,.0f}"


def stat_tiles(stats: dict, bh_stats: dict):
    def delta(key, fmt):
        if bh_stats is None or not (np.isfinite(stats[key]) and np.isfinite(bh_stats[key])):
            return None
        return fmt(stats[key] - bh_stats[key]) + " vs B&H"
    t1, t2, t3, t4 = st.columns(4)
    t1.metric("CAGR", fmt_pct(stats["CAGR"], 1), delta=delta("CAGR", lambda d: f"{d * 100:+.1f} pts"), border=True)
    t2.metric("Max drawdown", fmt_pct(stats["Max Drawdown"], 1), delta=delta("Max Drawdown", lambda d: f"{d * 100:+.1f} pts"), border=True)
    t3.metric("Sharpe", f"{stats['Sharpe']:.2f}", delta=delta("Sharpe", lambda d: f"{d:+.2f}"), border=True)
    t4.metric("Final equity", money(stats["Final Equity"]), delta=delta("Final Equity", lambda d: ("+" if d >= 0 else "") + money(d)), border=True, help=f"\\${stats['Final Equity']:,.0f}")


def walkforward_tiles(summary: dict):
    u1, u2, u3, u4 = st.columns(4)
    u1.metric("Windows OK", f"{summary.get('windows_ok', 0)}/{summary.get('windows_total', 0)}", border=True, help="Windows that produced an out-of-sample result.")
    u2.metric("Positive windows", f"{summary.get('positive_oos_windows', 0)}/{summary.get('windows_ok', 0)}", border=True, help="Windows with a positive out-of-sample Sharpe.")
    u3.metric("WF efficiency", "n/a" if not np.isfinite(summary.get("wfe_cagr", np.nan)) else f"{summary['wfe_cagr']:.2f}", border=True,
              help="Compounded out-of-sample CAGR divided by the average in-sample CAGR: how much of what the search found survived on unseen data. About 0.5 or more is reasonable; near 0 or below means the search found noise.")
    u4.metric("Sharpe in → out", f"{summary.get('mean_is_sharpe', float('nan')):.2f} → {summary.get('mean_oos_sharpe', float('nan')):.2f}", border=True,
              help="Mean Sharpe in-sample, then out-of-sample. A big drop is the overfitting signature.")


def drawdown(curve: pd.Series):
    under = ((curve / curve.cummax() - 1) * 100).resample("W").min().rename("Drawdown %")
    under.index.name = "date"
    head, mark = st.columns([3, 1], vertical_alignment="center")
    head.caption("Drawdown of the strategy (%)")
    crises = mark.toggle("Mark known crises", value=True, key="s_stats_crises",
                         help="Faint grey bands and short names over well-known market crises (1962, 1973-74, 1987, 2000-02, 2008, 2020 ...), to set a drawdown against what the world was doing. The windows are rounded "
                              "to months; hover a band for its name. A guide to the eye, not part of the test: not every market in the run fell in each one.")
    st.altair_chart(relperf.drawdown_chart(under, crises=crises), width="stretch")


def yearly(curve: pd.Series, bh: pd.Series, trades: dict):
    summary = core.return_summary(curve, "year")
    if not summary:
        st.info("Not enough history for yearly returns.")
        return
    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Best year", fmt_pct(summary["best"], 1), delta=f"{summary['best_at']}", delta_color="off", border=True)
    t2.metric("Worst year", fmt_pct(summary["worst"], 1), delta=f"{summary['worst_at']}", delta_color="off", border=True)
    t3.metric("Positive years", f"{summary['positive']}/{summary['n']}", delta=f"{summary['positive'] / summary['n'] * 100:.0f}%", delta_color="off", border=True)
    t4.metric("Median year", fmt_pct(summary["median"], 1), delta=f"mean {summary['mean'] * 100:.1f}%", delta_color="off", border=True)
    table = core.yearly_table(curve, bh)
    shown = table.copy()
    shown["Year"] = [f"{y}*" if p else str(y) for y, p in zip(shown["year"], shown["partial"])]
    frame = pd.DataFrame({"Year": shown["Year"], "Strategy %": shown["return"] * 100, "Max drawdown in the year %": shown["max_dd"] * 100, "End equity $": [f"{v:,.0f}" for v in shown["end_equity"]]})
    has_bh = bh is not None and table["bh_return"].notna().any()
    if has_bh:
        frame.insert(2, "Equal-weight buy & hold %", table["bh_return"] * 100)
    by_year = pd.DataFrame()
    if trades and relperf.show_trade_averages(trades)["trades"]:
        by_year = relperf.trade_year_stats(trades)
        for column in by_year.columns:                                  # the year's trades next to its return (trades count in the year they closed)
            frame[column] = shown["year"].map(by_year[column]).to_numpy()
        frame["Trades"] = frame["Trades"].fillna(0).astype(int)
    chart = table[["year", "return", "bh_return"]].copy()
    chart["Strategy %"] = chart["return"] * 100
    bars = alt.Chart(chart).mark_bar().encode(x=alt.X("year:O", title=None, axis=alt.Axis(labelAngle=-45)), y=alt.Y("Strategy %:Q", title="Return in the year (%)"),
                                              color=alt.condition(alt.datum["Strategy %"] >= 0, alt.value("#2ca02c"), alt.value("#d62728")),
                                              tooltip=["year:O", alt.Tooltip("Strategy %:Q", format=".1f")])
    layers = bars
    if has_bh:
        chart["Buy & hold %"] = chart["bh_return"] * 100
        layers = bars + alt.Chart(chart).mark_tick(color="#7f7f7f", thickness=3, size=18).encode(x="year:O", y="Buy & hold %:Q", tooltip=["year:O", alt.Tooltip("Buy & hold %:Q", format=".1f")])
    st.altair_chart(layers.properties(height=300), width="stretch")
    st.caption("Bars: the strategy. Grey ticks: equal-weight buy & hold of the same markets." if has_bh else "Bars: the strategy.")
    st.dataframe(frame, hide_index=True, width="stretch", column_config={"Strategy %": st.column_config.NumberColumn(format="%.1f"), "Equal-weight buy & hold %": st.column_config.NumberColumn(format="%.1f"),
                                                                          "Max drawdown in the year %": st.column_config.NumberColumn(format="%.1f"), **relperf.trade_year_config()})
    if len(by_year):
        st.caption("The trade columns count the trades that closed in that year: how many, the share that made money, and the average winning and losing trade as a % of the account when the trade was opened and in R "
                   "(profit divided by the money risked at entry).")
    if table["partial"].any():
        st.caption("* an incomplete year: " + ", ".join(f"{int(r.year)} ({'to ' + r.to.strftime('%d %b') if r.year == table['year'].iloc[-1] else 'from ' + curve.index[0].strftime('%d %b')})" for r in table[table["partial"]].itertuples()))
    st.download_button("Download the yearly returns (CSV)", frame.to_csv(index=False).encode(), "broker_replay_yearly_returns.csv", "text/csv", key="s_stats_csv")


def show(report: dict, meta: dict, walk: dict = None):
    """The whole tab for one replayed account. report = {'curve', 'bh', 'stats', 'bh_stats', 'trades'} of that account; walk = the finished walk-forward (None for fixed settings)."""
    st.caption(f"The replayed account as a whole, {meta['start']} to {meta['end']} (the Replay tab itself shows nothing of the future).")
    stat_tiles(report["stats"], report["bh_stats"])
    walking = meta["mode"] == "walkforward"
    if walking:
        st.caption(f"Out of sample, in one account: it opens with \\${meta['capital']:,.0f} and no positions on {meta['start']}. When a new test window starts only the settings change; cash, open positions and their stops "
                   "carry over, so every trade shown was opened and closed on data the search had not seen.")
        if walk and walk.get("summary"):
            lab = walk.get("lab")
            if lab and str(lab["from"]) < str(meta["start"]):
                st.caption(f"The four tiles below describe the whole walk-forward (every test window from {lab['from']}), which started before this account opened. The labs' account over all of it: "
                           f"{lab['cagr'] * 100:.1f}% a year, worst drawdown {lab['maxdd'] * 100:.1f}%.")
            walkforward_tiles(walk["summary"])
    else:
        st.caption("One backtest with fixed settings, not an out-of-sample test. Windows OK, positive windows, WF efficiency and Sharpe in → out appear when the Test on the left is set to Walk-forward.")
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Margin calls", f"{meta['calls']:,}", border=True)
    b2.metric("Intraday warnings", f"{meta['warnDays']:,}", border=True, help="Days when, with every position at the day's low, equity was below maintenance margin. The backtest checks margin only at the close; a real broker checks all day.")
    b3.metric("Highest margin use", f"{meta['maxMarginUse'] * 100:.0f}%", border=True, help="Initial margin of positions and queued orders as a share of equity, at a daily close.")
    b4.metric("Units opened", f"{meta['units']:,}", delta=f"{meta['skips']:,} signals skipped", delta_color="off", delta_arrow="off", border=True, help="The Journal in the replay gives the reason for each skipped signal.")
    if report["bh"] is not None:
        st.caption("B&H is the labs' benchmark: each market gets an equal part of the money on the first day and waits in cash until it has prices, which makes it look weaker over years when some markets did not exist yet.")
    st.divider()
    drawdown(report["curve"])
    st.divider()
    st.markdown("**Returns by year**")
    yearly(report["curve"], report["bh"], report["trades"])
