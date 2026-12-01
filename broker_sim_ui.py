"""Broker replay: the strategy traded day by day on a simulated Interactive Brokers futures account, shown like a TradingView bar replay. A separate app from the two labs.
    run_broker_sim.bat (or the desktop icon)      or      .venv\\Scripts\\python.exe -m streamlit run broker_sim_ui.py
The trading is the labs' own engine: with fixed settings the same call as their Backtest button, with a walk-forward the same walk-forward as theirs, whose picks are then traded in one account that
opens on the chosen day. broker_sim_core.py re-books it as a broker account and checks every day against the engine."""
import datetime as dt
import json
import os

import pandas as pd
import streamlit as st

import baseline_defaults as BD
import broker_sim_core as sim
import broker_sim_music as music
import broker_sim_stats as stats_view
import mh_wf_core as core
import tv_prices

ROOT = os.path.dirname(os.path.abspath(__file__))
ON_CLOUD = os.path.abspath(__file__).replace("\\", "/").startswith("/mount/src")          # Streamlit Community Cloud: a small server shared by everyone who opens the app (as in the lean app)
core.OUTPUT_DIR = os.path.join(ROOT, "output_broker_sim")          # its own folder, so the replay's walk-forwards do not overwrite the labs' result files
ss = st.session_state
ALL = list(core.ALL_TICKERS)
PLAYER_HEIGHT = 860
FIXED, WALK = "Fixed settings", "Walk-forward"
RANKS = ["sharpe", "sortino", "calmar", "cagr", "total_return"]
METHODS = ["optuna", "random"]

NUMBER_KEYS = {key: f"s_v_{key}" for key, *_ in core.PARAMS}
BROKER_NOTES = """**Like a broker:** buy orders are queued at the close and filled at the next open, with spread, slippage and the per-contract fee charged at the fill; whole contracts; stops rest in the market and fill at the stop, or at the open when the price jumps past it; each unit has its own take-profit; initial margin is checked before a unit is opened, and positions are sold when equity falls below maintenance margin.

**Not like a broker:**
- Margin is checked **at the daily close**. A real broker checks all day: the amber "intraday shortfall" warnings mark the days it could have force-closed. The replay does not model what would happen after such a forced sale.
- Margin rates are **today's** broker table, held for every year. Brokers raise margins in crises.
- Futures expire and must be rolled every few months: **no rolls** or roll costs are modelled.
- Daily bars only: the order of events inside a day is not known. No partial fills, no rejected or late orders, no outages.
- The Micro-DAX is in euros and counted as dollars. Day-trading margins are not used (positions are held overnight).
- The nano fees are placeholders from a larger contract. Idle cash earns no interest.
- **No position limits and no market impact:** after decades of compounding from 1951, the replay can hold millions of contracts, far more than any broker or market would allow.
- A replay from 1951 trades only the markets that existed: at first mostly the S&P 500 (and the Dow and Nikkei); gold starts in the 1970s, the Nasdaq in the 1980s and Bitcoin in 2015.

**Walk-forward:** each window's settings come only from the years before it, so a trader could have had them then. The strategy itself, the markets and the lists of values to search were still chosen knowing the past."""


def baseline_values() -> dict:
    return {"s_markets": [m for m in BD.MARKETS if m in ALL], "s_capital": float(BD.ACCOUNT), "s_contract": BD.CONTRACT_SIZE, "s_margin": BD.MARGIN_CALLS, "s_takemin": BD.TAKE_MIN_ONE,
            "s_takelimit": float(BD.TAKE_MIN_MAX_RISK_PCT), "s_risk": float(BD.RISK_PER_UNIT_PCT), "s_maxunits": int(BD.MAX_UNITS_PER_TREND), "s_alloc_on": False,
            **{NUMBER_KEYS[k]: core.DEFAULTS[k] for k in NUMBER_KEYS}}


def preset_values(markets, capital: float, contract: str, risk: float, max_units: int) -> dict:
    """One of the two setups (the user's, 30 Nov 2026): every market an equal share of 100% of the account, margin calls on, at least one contract with no risk limit on it, the strategy's default
    numbers, replayed from 1 January 1951 to today."""
    markets = BD.ordered(markets, ALL)
    return {**baseline_values(), "s_markets": markets, "s_capital": float(capital), "s_contract": contract, "s_risk": float(risk), "s_maxunits": int(max_units), "s_margin": True, "s_takemin": True,
            "s_takelimit": 0.0, "s_alloc_on": True, "s_alloc_total": 100.0, "s_alloc_split": False, **{f"s_share_{m}": 100.0 / len(markets) for m in markets},
            "s_start": dt.date(1951, 1, 1), "s_end": dt.date.today(), "s_paste": ""}


def presets() -> list:
    """(key, button label, values, what it sets)."""
    nine = [m for m in BD.MARKETS if m in ALL]
    return [("s_preset_big", "If you have enough starting capital", preset_values(nine, 100_000, "micro", 1.0, 0),
             "The nine baseline markets, \\$100,000, 1% risk per unit, 100% of the account split equally between them, no limit on units, margin calls on, at least one contract, micro contracts, replay from 1 January 1951."),
            ("s_preset_10k", "Realistic $10k starting capital", preset_values(["Gold", "Nasdaq", "SP500", "Bitcoin"], 10_000, "nano", 5.0, 2),
             "Gold, Nasdaq, S&P 500 and Bitcoin, \\$10,000, 5% risk per unit, 25% of the account each, at most 2 units a market (the entry and one add), margin calls on, at least one contract, "
             "nano contracts, replay from 1 January 1951.")]


WALK_VALUES = {"s_train": int(BD.TRAIN_YEARS), "s_test": int(BD.TEST_YEARS), "s_trials": int(BD.TRIALS), "s_rank": BD.RANK_METRIC, "s_method": BD.SEARCH_METHOD, "s_anchored": bool(BD.ANCHORED),
               "s_warm": bool(BD.WARM_START), "s_middle": bool(BD.PICK_MIDDLE), "s_topn": int(BD.TOP_N), "s_workers": 2 if ON_CLOUD else 0, "s_seed": int(BD.SEED),
               **{f"s_search_{key}": True for key, *_ in core.PARAMS}, **{f"s_cands_{key}": text for key, _, _, _, text, _ in core.PARAMS},
               "s_alloc_total": 100.0, "s_alloc_split": False, "s_alloc_choices": "0, 1, 2, 3"}


def apply(values: dict):
    ss.update(values)


def music_changed():
    if not ss["s_music"].strip():
        ss["s_music"] = music.DEFAULT_LINK          # an emptied box goes back to the default song
    if not ON_CLOUD:                                # online the file would be one for all visitors: each keeps their link for the visit only
        music.save(ss["s_music"])


def pick_markets(names):
    ss["s_markets"] = list(names)


def main():
    st.set_page_config(page_title="Broker replay", page_icon=":material/candlestick_chart:", layout="wide")
    for key, value in {**baseline_values(), **WALK_VALUES, "s_mode": FIXED, "s_start": dt.date(2024, 1, 2), "s_end": dt.date.today(), "s_paste": ""}.items():
        ss.setdefault(key, value)
    for key in list(ss.keys()):          # keep what was typed in boxes that are hidden right now (walk-forward settings in fixed mode, the shares of unselected markets)
        if str(key) in WALK_VALUES or str(key).startswith("s_share_"):
            ss[key] = ss[key]
    walk_running = core.is_running()
    ss.setdefault("s_music", music.DEFAULT_LINK if ON_CLOUD else music.load())

    # ------------------------------------------------------------------------------------------------------------------------------------ the sidebar: the test and the account
    with st.sidebar:
        # the music player stays the FIRST thing in the sidebar: an element that keeps its place is not rebuilt on a rerun, so the music plays on while the replay is set up and run
        with st.expander(":material/music_note: Music", expanded=True):
            st.text_input("YouTube or Apple Music link", key="s_music", on_change=music_changed, placeholder="Paste a song, album, playlist or video link",
                          help="In YouTube, YouTube Music or Apple Music: Share, then Copy link. "
                               + ("Online your link lasts for this visit only, so other visitors never see it. " if ON_CLOUD else "Your link is remembered for next time. ") + "Empty the box to go back to the default song.")
            if ss["s_music"].strip():
                try:
                    now_playing = music.player(ss["s_music"])
                except ValueError as exc:
                    st.warning(str(exc))
                else:
                    st.iframe(music.autoplay(now_playing, muted=st.query_params.get("mute") == "1"), height=now_playing["height"])          # ?mute=1 opens the app silently (for testing)
                    if now_playing["service"] == "Apple Music":
                        st.caption("Press play in the player (Apple's cannot start by itself). It may give only 30-second previews unless you are signed in to a subscription in it. If it stays blank or only previews, open it in Apple Music: it plays alongside the replay.")
                        st.link_button("Open in Apple Music", now_playing["page"], icon=":material/open_in_new:", width="stretch")
                    else:
                        st.caption("It starts by itself. If your browser holds the sound back, it starts at your first click anywhere in the app. It keeps playing while you set up and run the replay.")
                        st.html(music.START_ON_FIRST_CLICK, unsafe_allow_javascript=True)
        st.radio("Test", [FIXED, WALK], key="s_mode", horizontal=True,
                 help="Fixed settings: one backtest with the numbers below. Walk-forward: the labs' walk-forward picks new settings in every window from the years before it, and the replay trades them in order.")
        walking = ss["s_mode"] == WALK
        st.subheader("Setup")
        for key, label, values, help_text in presets():
            in_use = all(ss.get(name) == value for name, value in values.items())          # highlighted while nothing it sets has been changed
            st.button(label.replace("$", "\\$"), key=key, on_click=apply, args=(values,), width="stretch", help=help_text, type="primary" if in_use else "secondary")
        st.subheader("Markets")
        chosen_now = set(ss["s_markets"])
        for column, (bucket, label, members, help_text) in zip(st.columns(2), BD.market_buckets(ALL, tv_prices.STOCKS)):
            column.button(label, key=f"s_set_{bucket}", on_click=pick_markets, args=(members,), width="stretch", help=help_text, type="primary" if chosen_now == set(members) else "secondary")
        st.multiselect("Markets", ALL, key="s_markets", label_visibility="collapsed")
        st.subheader("Broker account")
        st.number_input("Money you start with ($)", 1_000.0, 1_000_000_000.0, step=1_000.0, key="s_capital", format="%.0f")
        st.selectbox("Contract size", list(core.CONTRACT_SIZES), format_func=core.CONTRACT_SIZES.get, key="s_contract", help="Interactive Brokers futures. A stock trades as shares, paid for in full.")
        st.checkbox("Margin calls", key="s_margin", help="A new unit is refused when the free margin cannot pay its initial margin; at each close the broker sells when equity is below the maintenance margin.")
        st.checkbox("Always open at least one contract", key="s_takemin")
        st.number_input("Risk limit of that one contract (%, 0 = none)", 0.0, 100.0, step=0.5, key="s_takelimit", format="%g", disabled=not ss["s_takemin"])
        st.subheader("Strategy")
        st.number_input("Risk per unit (% of equity)", 0.05, 10.0, step=0.25, key="s_risk", format="%g")
        st.number_input("Max units per market (0 = no limit)", 0, 999, step=1, key="s_maxunits")
        with st.expander("The eight strategy numbers" + (" (used for what is not searched)" if walking else "")):
            for key, label, _, default, _, minimum in core.PARAMS:
                whole = isinstance(default, int)
                st.number_input(label, int(minimum) if whole else float(minimum), None, step=1 if whole else 0.25, key=NUMBER_KEYS[key], format="%d" if whole else "%g")
            st.text_input("Or paste a settings line from a lab", key="s_paste", placeholder='EMA = 200, min age = 20, ...  or  {"mh_sma_period": 200, ...}')
            if ss["s_paste"].strip():
                read, _ = core.parse_settings(ss["s_paste"])
                if read:
                    st.caption("The pasted line replaces: " + ", ".join(f"{k} {v:g}" for k, v in read.items()))
        if walking:
            st.subheader("Walk-forward")
            w1, w2 = st.columns(2)
            w1.number_input("Train years", 1, 20, step=1, key="s_train", help="Each window searches the best settings on this many past years ...")
            w2.number_input("Test years", 1, 10, step=1, key="s_test", help="... and trades them on the next stretch of this many years, which the search never saw.")
            w1.number_input("Trials per window", 5, 2000, step=5, key="s_trials", help="How many settings combinations each window tries. More = slower and a better search.")
            w2.number_input("Random seed", 0, 100000, step=1, key="s_seed", help="Another seed searches in another order and can pick other settings: try a few.")
            with st.expander("More walk-forward settings"):
                st.selectbox("Rank by", RANKS, key="s_rank", help="The number that picks each window's winner. Sortino = like Sharpe but only the downside swings count as risk.")
                st.selectbox("Search method", METHODS, key="s_method", help="Optuna learns from the trials so far (better on the same budget); random is blind.")
                st.checkbox("Expanding train window", key="s_anchored", help="Off: the train window slides. On: it always starts at the earliest data.")
                st.checkbox("Fast simulation start", key="s_warm", help="Simulates only from 3 years before each window instead of from the first bar of the data: much faster.")
                st.checkbox("Pick the middle of the top N", key="s_middle", help="Instead of the single best trial, take the one in the middle of the N best (less likely to be a lucky outlier).")
                st.number_input("N", 3, 100, step=1, key="s_topn", disabled=not ss["s_middle"])
                st.number_input("Worker processes (0 = automatic)", 0, 64, step=1, key="s_workers")
            with st.expander("What the walk-forward searches"):
                st.caption("Ticked: each window picks one of the values listed. Not ticked: held at the strategy number above.")
                for key, label, *_ in core.PARAMS:
                    st.checkbox(label, key=f"s_search_{key}")
                    st.text_input(f"Values to try: {label}", key=f"s_cands_{key}", label_visibility="collapsed", disabled=not ss[f"s_search_{key}"])
        st.subheader("Replay period")
        st.date_input("Account opens on", key="s_start", min_value=dt.date(1951, 1, 1), max_value=dt.date.today(),
                      help="The account starts with your money on this day, with no positions. " + ("It trades the walk-forward's picks from then on; the first test window starts some years after the data does, and the account cannot open before it."
                                                                                                   if walking else "The indicators use all the history before it."))
        st.date_input("Replay until", key="s_end", min_value=dt.date(1951, 1, 2), max_value=dt.date.today(), help="The prices up to and including this day" + (" are used, also by the walk-forward." if walking else "."))

    markets = BD.ordered(ss["s_markets"], ALL)

    st.title("Broker replay")
    tab_replay, tab_stats, tab_alloc = st.tabs([":material/candlestick_chart: Replay", ":material/monitoring: Statistics", ":material/pie_chart: Allocation: each market's share of the account"])


    # ------------------------------------------------------------------------------------------------------------------------------------ the allocation: each market's share of the account
    def _alloc_equal():
        for m in BD.ordered(ss.get("s_markets", []), ALL):
            ss[f"s_share_{m}"] = float(ss["s_alloc_total"]) / max(len(ss.get("s_markets", [])), 1)


    def _alloc_scale():
        names = BD.ordered(ss.get("s_markets", []), ALL)
        total = sum(float(ss.get(f"s_share_{m}", 0.0)) for m in names)
        if total > 0:
            for m in names:
                ss[f"s_share_{m}"] = float(ss.get(f"s_share_{m}", 0.0)) * float(ss["s_alloc_total"]) / total


    @st.cache_data(show_spinner=False)
    def margin_rates_for(names: tuple, sizing: str) -> dict:
        return core.margin_rates(list(names))


    allocation, alloc_errors, alloc_search = None, [], None          # alloc_search: the weights the walk-forward chooses from for every market, or None (the split is not searched)
    with tab_alloc:
        use_alloc = st.checkbox("Give each market its own share of the account (the shares are then the only cap)", key="s_alloc_on",
                                help="Off: only the account's free margin limits what can be bought. On: each market may also use only its share below. A unit that does not fit is skipped, never bought smaller.")
        alloc_total = float(st.number_input("Total to hand out (% of the account)", 10.0, 1000.0, step=10.0, key="s_alloc_total", format="%g", disabled=not use_alloc,
                                            help="100 = the whole account, split between the markets. Below 100 keeps the rest as cash. Above 100 the markets' shares overlap: each one may use its share, but they cannot all use it at once, "
                                                 "so the account's margin check ('Margin calls' on the left) is what stops the account as a whole. With that box off, only the shares limit it."))
        st.caption(f"Out of {alloc_total:g}% of the account decide how much each selected market may use. A share is a MARGIN budget: the margin of everything a market holds (at the price paid, times its broker margin "
                   "rate) may not go above its share of the equity at the moment of each buy or add. The risk per unit still sizes every trade; the share only stops a market from growing past it. A winner that "
                   "has grown beyond its share is NOT sold (nothing is rebalanced). A market set to 0% never trades. Whatever is not handed out stays as cash.")
        if not markets:
            st.info("Select markets in the sidebar: every selected market gets a row here.", icon=":material/info:")
        else:
            for m in markets:
                ss.setdefault(f"s_share_{m}", alloc_total / len(markets))          # a market seen for the first time starts at an equal share of what is selected now
            rates = margin_rates_for(tuple(markets), ss["s_contract"])
            for column, text in zip(st.columns([2.0, 1.6, 1.2, 2.2]), ("Market", "Share of the account (%)", "Margin rate", "Largest position the share allows")):
                column.caption(text)
            for m in markets:
                c0, c1, c2, c3 = st.columns([2.0, 1.6, 1.2, 2.2], vertical_alignment="center")
                c0.write(m)
                c1.number_input(f"Share of {m} (%)", 0.0, 1000.0, step=1.0, format="%.2f", key=f"s_share_{m}", label_visibility="collapsed", disabled=not use_alloc)
                rate = rates.get(m)
                c2.write(f"{rate * 100:.3g}%" if rate else "n/a")
                c3.write(f"{float(ss[f's_share_{m}']) / rate:,.0f}% of equity" if rate else "n/a")
            shares = {m: float(ss[f"s_share_{m}"]) for m in markets}
            total = sum(shares.values())
            st.progress(min(max(total, 0.0) / alloc_total, 1.0), text=f"Handed out: {total:.1f}% of {alloc_total:g}%" + (f" · stays as cash: {max(100.0 - total, 0.0):.1f}%" if alloc_total <= 100 else ""))
            b1, b2, _ = st.columns([1.2, 1.4, 4], vertical_alignment="center")
            b1.button("Equal split", key="s_alloc_equal", on_click=_alloc_equal, disabled=not use_alloc, help="Every selected market gets the total divided by the number of markets.")
            b2.button(f"Scale to {alloc_total:g}%", key="s_alloc_scale", on_click=_alloc_scale, disabled=not use_alloc, help="Multiplies every share by the same number so they add up to exactly the total.")
            if use_alloc:
                alloc_errors = core.allocation_problems(shares, markets, alloc_total)
                for message in alloc_errors:
                    st.error(message)
                if not alloc_errors:
                    idle = [m for m in markets if shares[m] <= 0]
                    if idle:
                        st.warning("0% share, these markets will not trade: " + ", ".join(idle))
                allocation = shares
            st.divider()
            st.markdown("**Search the split** (walk-forward only)")
            search_on = st.checkbox("Let the walk-forward search the split", key="s_alloc_split", disabled=not (use_alloc and walking),
                                    help="Off: every window uses the shares typed above. On: each window also picks a split from its own training years and trades it on the years after. The shares always add up to what the shares above add up to.")
            choices_text = st.text_input("Relative weights to choose from (the same list for every market)", key="s_alloc_choices", disabled=not (use_alloc and walking and search_on),
                                         help="Each market gets one of these numbers as its weight, and the weights are turned into shares: with 0, 1, 2, 3 a market with weight 3 gets three times the share of one with weight 1, and 0 means no trading in that window.")
            if use_alloc and walking and search_on:
                alloc_search, choices_error = core.parse_alloc_choices(choices_text)
                if choices_error:
                    alloc_errors = list(alloc_errors) + [choices_error]
                    st.error(choices_error)
                    alloc_search = None
                else:
                    st.caption(f"{len(markets)} markets, each one more setting fitted to the same years: {len(alloc_search) ** len(markets):,} possible splits. A search like this tends to find splits that were good in the years it saw; "
                               "compare with the same walk-forward at equal shares.")
        if not walking:
            st.caption("The split can be searched when the test on the left is set to Walk-forward.")


    # ------------------------------------------------------------------------------------------------------------------------------------ what to run
    def current_settings() -> tuple:
        """(the settings of the run, notes about the pasted line and problems). For a walk-forward they are what the walk-forward runs with (the day the account opens is not part of them)."""
        values = {key: ss[NUMBER_KEYS[key]] for key in NUMBER_KEYS}
        values["risk_per_trade_pct"] = float(ss["s_risk"])
        max_units, problems = int(ss["s_maxunits"]), []
        if ss["s_paste"].strip():
            found, problems = core.parse_settings(ss["s_paste"])
            max_units = int(found.pop("max_units_per_trend", max_units))
            values.update(found)
        values = {k: (int(v) if isinstance(core.DEFAULTS.get(k), int) else float(v)) for k, v in values.items()}
        settings = {"markets": markets, "capital": float(ss["s_capital"]), "costs": core.COST_IBKR, "contract_size": ss["s_contract"], "margin_calls": bool(ss["s_margin"]),
                    "take_min_one": bool(ss["s_takemin"]), "take_min_max_risk_pct": float(ss["s_takelimit"]), "max_units": max_units, "allocation": allocation, "values": values,
                    "price_source": BD.PRICE_SOURCE, "history_start": BD.HISTORY_START, "end": None if ss["s_end"] >= dt.date.today() else str(ss["s_end"]), "refresh": False}
        if not walking:
            return {**settings, "start": str(ss["s_start"])}, problems
        return {**settings, "kind": "walkforward", "end": str(ss["s_end"]), "train_years": int(ss["s_train"]), "test_years": int(ss["s_test"]), "anchored": bool(ss["s_anchored"]), "trials": int(ss["s_trials"]),
                "rank_metric": ss["s_rank"], "search_method": ss["s_method"], "pick_middle": bool(ss["s_middle"]), "top_n": int(ss["s_topn"]), "warm_start": bool(ss["s_warm"]), "workers": int(ss["s_workers"]),
                "seed": int(ss["s_seed"]), "alloc_search": alloc_search, "searched": {key: bool(ss[f"s_search_{key}"]) for key, *_ in core.PARAMS},
                "candidates": {key: ss[f"s_cands_{key}"] for key, *_ in core.PARAMS}}, problems


    def run_key(settings: dict) -> str:
        return json.dumps(settings, sort_keys=True, default=str)


    setting_errors = []
    if walking:
        now, _ = current_settings()
        setting_errors = core.build_search(now["values"], now["searched"], now["candidates"], core.NO_CAP_PCT)[3]
    with st.sidebar:
        for message in setting_errors:
            st.warning(message)
        if alloc_errors:
            st.warning("Fix the Allocation tab first: " + alloc_errors[0])
        run = st.button("Run walk-forward and replay" if walking else "Run replay", key="s_run", type="primary", icon=":material/play_arrow:", width="stretch",
                        disabled=walk_running or not markets or ss["s_end"] <= ss["s_start"] or bool(setting_errors) or bool(alloc_errors))


    def show_replay(out: dict, key: str, walk_info: dict = None):
        with open(os.path.join(ROOT, "broker_sim_player.html"), encoding="utf-8") as f:
            template = f.read()
        data = out["data"]
        page = template.replace("/*DATA*/null", json.dumps(data, separators=(",", ":"), allow_nan=False).replace("</", "<\\/"))
        contracts = [{"Market": m["name"], "Contract": m["code"] or "shares", "Dollars per point": m["size"], "Initial margin (% of value)": round(100 * m["initRate"], 2),
                      "Maintenance margin (% of value)": round(100 * m["maintRate"], 2)} for m in data["markets"]]
        periods = [{"Settings": p["title"], "In force from": data["dates"][p["i"]], "Details": p["line"],
                    "Shares": ", ".join(f"{data['markets'][int(i)]['name']} {v:.3g}%" for i, v in p["shares"].items()) if p["shares"] else ""} for p in data["meta"]["periods"]]
        if not any(p["Shares"] for p in periods):
            periods = [{k: v for k, v in p.items() if k != "Shares"} for p in periods]
        report = {name: out["result"].get(name) for name in ("curve", "bh", "stats", "bh_stats", "trades")}          # the whole account, for the Statistics tab
        ss["replay"] = {"html": page, "meta": data["meta"], "key": key, "contracts": contracts, "periods": periods, "walk": walk_info, "report": report}


    def replay_walkforward(done: dict, settings: dict):
        """Trades a finished walk-forward's picks from the chosen day and shows it."""
        with st.spinner("Trading the walk-forward's settings from your start day and rebuilding the broker account..."):
            try:
                out = sim.build_walkforward_replay(settings, done["segments"], str(ss["s_start"]), done["n_windows"])
            except sim.SimError as exc:
                ss.pop("replay", None)
                st.error(str(exc))
                return
        show_replay(out, run_key({**settings, "opens": str(ss["s_start"])}), done)


    @st.fragment(run_every=1.0)
    def walk_progress():
        if not core.is_running():
            st.rerun()
        p = core.progress()
        st.progress(min(p["done"] / p["total"], 1.0) if p["total"] else 0.0, text=f"{p['phase']} · {p['elapsed']:.0f}s" + (f" · about {p['eta']:.0f}s left" if p["eta"] else ""))
        if st.button("Stop the walk-forward", key="s_wf_stop", icon=":material/stop:"):
            core.cancel_run()


    with tab_replay:
        if run:
            settings, problems = current_settings()
            for problem in problems:
                st.warning(problem)
            if not walking:
                ss.pop("wf_pending", None)
                with st.spinner("Running the strategy and rebuilding the broker account..."):
                    try:
                        out = sim.build_replay(settings)
                    except sim.SimError as exc:
                        ss.pop("replay", None)
                        st.error(str(exc))
                    else:
                        show_replay(out, run_key(settings))
            elif ss.get("wf_done") and ss["wf_done"]["key"] == run_key(settings):          # the same walk-forward as last time: only the day the account opens (or nothing) changed
                replay_walkforward(ss["wf_done"], settings)
            else:
                ss.pop("replay", None)
                problem = core.start_run(settings)
                if problem:
                    st.warning(problem)
                else:
                    ss["wf_pending"] = {"key": run_key(settings), "settings": settings}
                    st.rerun()

        pending = ss.get("wf_pending")
        if pending:
            if core.is_running():
                st.markdown("**Running the walk-forward.** Each window searches its own settings on the years before it; when all are done, the account is traded from your start day.")
                walk_progress()
                with tab_stats:
                    st.info("The walk-forward is running: the statistics appear when it is done.", icon=":material/hourglass_top:")
                st.stop()
            del ss["wf_pending"]
            result = core.RUN["result"]
            if core.RUN["cancel"].is_set():
                st.info("The walk-forward was stopped. Press Run to start it again.")
            elif result is None or run_key(core.RUN["settings"]) != pending["key"]:
                st.error("The walk-forward failed:")
                st.code(core.RUN["error"] or "no result", language=None)
            else:
                lab = result.get("stats")
                ss["wf_done"] = {"key": pending["key"], "segments": result["oos_segments"], "n_windows": len(result["windows"]), "seconds": (core.RUN["t1"] or 0) - (core.RUN["t0"] or 0),
                                 "lab": None if lab is None else {"from": str(result["curve"].index[0].date()), "cagr": lab["CAGR"], "maxdd": lab["Max Drawdown"]}, "summary": result.get("summary") or {}}
                replay_walkforward(ss["wf_done"], pending["settings"])

        replay = ss.get("replay")
        if not replay:
            st.markdown("Choose the test and the account on the left and press **Run**. You then watch it trade one day at a time, as in TradingView's bar replay: the candles appear day by day, orders are queued, "
                        "filled, stopped or sold at their take-profit, and the broker account next to the chart shows balance, equity, margin in use, free margin and every open position.")
            with tab_stats:
                st.info("Press **Run** on the left: the statistics of the whole run appear here.", icon=":material/info:")
            st.stop()

        meta = replay["meta"]
        shown_now, _ = current_settings()
        if replay["key"] != run_key({**shown_now, "opens": str(ss["s_start"])} if walking else shown_now):
            st.info("The settings have changed: press **Run** to replay them. Below is still the last run.")
        if meta["gift"]:
            st.error(f"This run hits a bug in the backtest engine: on {meta['giftDays']} day(s), after a margin call, it reset a negative **cash** balance to \\$0, adding **\\${meta['gift']:,.0f}** that does not exist. "
                     "The replay shows your broker's money, but the trades after that day were sized by the engine with the extra money, so this run's later trades and its return are not reliable.")
        if max(meta["checkEquity"], meta["checkMargin"]) > 1.0:
            st.warning(f"Check failed: the rebuilt account differs from the engine by up to \\${meta['checkEquity']:,.2f} (equity) / \\${meta['checkMargin']:,.2f} (margin). Do not rely on this replay.")
        if meta["mode"] == "walkforward" and str(meta["start"]) > str(ss["s_start"]) and (dt.date.fromisoformat(meta["start"]) - ss["s_start"]).days > 7:
            st.info(f"The walk-forward's first test window starts on {meta['start']}, so the account opens then.")
        st.iframe(replay["html"], height=PLAYER_HEIGHT)
        if max(meta["checkEquity"], meta["checkMargin"]) <= 1.0:
            st.caption(f":material/verified: Every day of the rebuilt account matches the engine's own record (largest difference: equity \\${meta['checkEquity']:,.2f}, initial margin \\${meta['checkMargin']:,.2f}). "
                       "Keys in the replay: Space play or pause, arrows one day, N next trade, P previous trade.")
        st.caption("How the whole run ends is in the **Statistics** tab above: the replay itself does not show the future.")
        if meta["mode"] == "walkforward":
            with st.expander("The settings the walk-forward picked, window by window"):
                st.dataframe(pd.DataFrame(replay["periods"]), hide_index=True, width="stretch")
        with st.expander("The contracts used"):
            st.dataframe(replay["contracts"], hide_index=True, width="stretch")
            st.caption("A market with no smaller contract in the broker profile is traded in the smallest one it has (the Nikkei is the full NKD at \\$5 a point). The margin share is today's overnight margin as a share of the contract's value.")
        with st.expander("What is like a real broker here, and what is not"):
            st.markdown(BROKER_NOTES)


    with tab_stats:
        stats_view.show(replay["report"], meta, replay.get("walk"))


if __name__ == "__main__":          # Streamlit runs the page as __main__. On Windows each walk-forward helper process also runs this file (as __mp_main__) and must not build the page
    main()
