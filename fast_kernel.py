"""FAST SEARCH KERNEL: a second, much smaller simulator for the CLEAN monthly-high long-only system, written with plain numbers and arrays so Numba can compile it. The optimizer and the walk-forward use it to
score search trials; the full engine (turtle_dual_system.simulate_portfolio) stays the source of every number a person reads (backtests, out-of-sample windows, charts, trades).

It reproduces the engine operation by operation (same order, same float operations), so the equity curve, every closed unit, the margin calls and the trade counts are EXACTLY the engine's -- see
research/fast_kernel/parity_test.py, which compares them case by case. Covered (everything the two apps can set for this strategy):
  - the system: entry on the entry-level array, one more unit on every add-level signal (up to max units open at once), the shared stop re-set under the newest unit (optionally never loosened), each unit's
    own take-profit, fills at the next open or at the same close, the stop filled at the stop (less the stop slippage) or at the open when the bar gapped through it
  - sizing: risk % of the equity (mark-to-market or realized) per unit, the per-market risk multipliers, the Turtles' drawdown scaling, the per-market notional cap, the account's open-risk cap,
    the total-exposure (gross) cap of the leverage setting (nothing is ever sold back to fit a cap)
  - costs per market: slippage and spread, percentage commission or per-contract fee, holding cost; whole contracts (any step, fractional lots; the NEAREST number) with the forced minimum contract and its risk limit; a unit that does not fit a limit or whose margin cannot be funded is not bought (never shrunk)
  - margin: the free-margin check, the equal / plain-% margin slice or the allocation shares (the only cap), the daily maintenance sell-down
  - carry: interest on the account and the positions, dividends, the broker's markup on the borrowed part (the leverage setting)
  - the rotating (or fixed) order in which markets are served each day
Anything else (more than one system, the research overlays: vol target, hit rate, equity MA, shock pause, tail sizing, stress caps, book volatility, entry ranking, extension, ATH / choppiness multipliers,
vol risk, daily loss stop, EMA entry) is refused by supported(): the caller then uses the full engine, so a refused setup behaves exactly as before.
"""
import numpy as np
import pandas as pd

try:
    from numba import njit as _njit
except Exception as _exc:                                           # numba not installed: the kernel is unavailable, every caller falls back to the full engine
    raise ImportError("fast_kernel needs numba") from _exc

import turtle_dual_system as td


def jit(fn):
    """Numba-compile with the on-disk cache; when the cache folder cannot be written (a read-only app folder) compile without it."""
    try:
        return _njit(cache=True)(fn)
    except Exception:
        return _njit(fn)


R_SL, R_TP, R_CHANNEL, R_END, R_MARGIN = 0, 1, 2, 4, 5
REASON_NAMES = {R_SL: "SL", R_TP: "scale_out", R_CHANNEL: "exit_channel", R_END: "end_of_data", R_MARGIN: "margin_call"}
MAXU = 256                       # the most units one market may hold open at once (more: the run is refused, status 2)
NS_PER_DAY = 86_400_000_000_000
# columns of the per-market parameter table
(C_STEP, C_ENTRY, C_EXIT, C_FEEKIND, C_FEEMULT, C_FEEPER, C_COMM, C_HOLD, C_INIT, C_MAINT, C_RMULT, C_SLICE, C_DIV, C_FEEREF) = range(14)
# the float parameters and the integer flags of a run
(P_CAPITAL, P_STOPN, P_TPN, P_RISK, P_EXPO, P_RISKCAP, P_STOPSLIP, P_TAKEMINRISK, P_GROSS, P_DDTH, P_DDF, P_SPREAD) = range(12)
(F_MAXU, F_TAKEMIN, F_MARGIN, F_ROTATE, F_LOG, F_NEXT, F_MTM, F_ALLOC, F_CARRY, F_DD, F_DDPEAK, F_NEVER) = range(12)


@jit
def _unrealized(n_mk, cur_i, u_n, u_ei, u_ep, u_sh, close, off, next_open):
    """Profit of everything open at each market's latest close, summed in the engine's order (markets, then units); a unit that fills at the next open (entry bar == latest bar) has no profit yet."""
    total = 0.0
    for m in range(n_mk):
        i = cur_i[m]
        if i < 0:
            continue
        k = u_n[m]
        if k > 0:
            px = close[off[m] + i]
            for j in range(k):
                if next_open and u_ei[m, j] == i:
                    continue
                total += u_sh[m, j] * (px - u_ep[m, j])
    return total


@jit
def _ur_margin(n_mk, cur_i, u_n, u_ei, u_ep, u_sh, close, off, mp, next_open):
    """(unrealized profit, initial margin, maintenance margin) of everything open, in ONE pass, each summed in the engine's order (markets, then units): the profit skips a unit that fills at the next open,
    the margins count every open unit at the market's latest close (EquityState.unrealized_and_margin())."""
    ur = 0.0
    init = 0.0
    maint = 0.0
    for m in range(n_mk):
        i = cur_i[m]
        if i < 0:
            continue
        k = u_n[m]
        if k > 0:
            px = close[off[m] + i]
            r0 = mp[m, C_INIT]
            r1 = mp[m, C_MAINT]
            for j in range(k):
                shares = u_sh[m, j]
                if not (next_open and u_ei[m, j] == i):
                    ur += shares * (px - u_ep[m, j])
                notional = shares * px
                init += notional * r0
                maint += notional * r1
    return ur, init, maint


@jit
def _equity(st, Fl, n_mk, cur_i, u_n, u_ei, u_ep, u_sh, close, off):
    """EquityState.sizing_equity(): the cash equity plus the open profit (mark to market), or just the cash equity."""
    if Fl[F_MTM] == 1:
        return st[0] + _unrealized(n_mk, cur_i, u_n, u_ei, u_ep, u_sh, close, off, Fl[F_NEXT] == 1)
    return st[0]


@jit
def _dd_scale(st, P, Fl, eq, year):
    """EquityState.drawdown_scale(): the Turtles' account adjustment (1.0 when off, or at / above the reference)."""
    if Fl[F_DD] == 0:
        return 1.0
    if year != st[6]:                                   # _roll_year: a new calendar year starts from the account as the previous day closed
        st[6] = year
        st[4] = st[5]
    ref = st[3] if Fl[F_DDPEAK] == 1 else st[4]
    if ref <= 0 or eq <= 0 or eq >= ref:
        return 1.0
    steps = int((ref - eq) / ref / P[P_DDTH] + 1e-9)
    base = 1.0 - steps * P[P_DDF]
    if not (base > 0.0):
        base = 0.0
    s = base * ref / eq
    if s < 1.0:
        return s
    return 1.0


@jit
def _caps(P, Fl, eq_mtm, n_mk, cur_i, u_n, u_ei, u_ep, u_sh, close, off, mp, m):
    """The extra caps of the sizing, NaN when off: (free-margin room, margin-slice cap, total-exposure room). margin room = what the free margin (equity less the initial margin of everything open) can still
    fund, as position value at this market's initial rate; slice cap = this market's share of the equity, as margin, converted to position value; gross room = the total-exposure cap less what is open."""
    margin_room = np.nan
    asset_cap = np.nan
    gross_room = np.nan
    if Fl[F_MARGIN] == 1:
        _, init_used, _m = _ur_margin(n_mk, cur_i, u_n, u_ei, u_ep, u_sh, close, off, mp, Fl[F_NEXT] == 1)
        margin_room = (eq_mtm - init_used) / mp[m, C_INIT]
    sf = mp[m, C_SLICE]
    if sf == sf:
        asset_cap = eq_mtm * sf / mp[m, C_INIT]
    if P[P_GROSS] == P[P_GROSS]:
        g = 0.0
        for k in range(n_mk):
            i = cur_i[k]
            if i < 0:
                continue
            c = u_n[k]
            if c > 0:
                px = close[off[k] + i]
                for j in range(c):
                    g += u_sh[k, j] * px
        gross_room = P[P_GROSS] / 100.0 * eq_mtm - g
    return margin_room, asset_cap, gross_room


@jit
def _comm(mp, m, shares, notional):
    """td.commission_for(): the per-contract fee (shares / contract size x fee) when the market has one, shrunk with the price below the reference price, else the percentage commission."""
    if mp[m, C_FEEKIND] > 0.5:
        fee = shares / mp[m, C_FEEMULT] * mp[m, C_FEEPER]
        reference = mp[m, C_FEEREF]
        if reference > 0.0 and shares > 0.0:
            price = notional / shares
            if 0.0 < price and price < reference:
                fee = fee * (price / reference)
        return fee
    return notional * mp[m, C_COMM]


@jit
def _round_partial(mp, m, shares, available, up):
    """td._round_partial(): a partial exit is a whole number of contracts too (nearest, or rounded up for a trim), never more than what is open."""
    step = mp[m, C_STEP]
    if step <= 0.0:
        return shares
    if up:
        n = np.ceil(shares / step - 1e-9)
    else:
        n = np.floor(shares / step + 0.5)
    x = n * step
    if available < x:
        return available
    return x


@jit
def _close_unit(st, cnt, ev, evd, log, mp, m, j, u_ep, u_ini, u_risk, u_ec, u_ei, raw, reason, shares_close, bar_i, date_value):
    fill = raw * mp[m, C_EXIT]
    pnl = shares_close * (fill - u_ep[m, j])
    comm = _comm(mp, m, shares_close, shares_close * fill)
    ini = u_ini[m, j]
    entry_share = u_ec[m, j] * shares_close / ini if ini > 0 else 0.0     # this exit's share of the entry commission, for the trade record
    st[0] += pnl - comm
    fraction = shares_close / ini if ini > 0 else 0.0
    st[1] -= u_risk[m, j] * fraction                                       # the open-risk total shrinks by this unit's share of its risk
    if log:
        n = cnt[0]
        if n < ev.shape[0]:
            ev[n, 0] = m
            ev[n, 1] = u_ei[m, j]
            ev[n, 2] = bar_i
            ev[n, 3] = shares_close
            ev[n, 4] = u_ep[m, j]
            ev[n, 5] = fill
            ev[n, 6] = reason
            ev[n, 7] = pnl - comm - entry_share
            evd[n] = date_value                                             # the date the exit is recorded under (the day it happened, which is not the market's own last bar for a margin call)
    cnt[0] += 1


@jit
def _episode(cnt, ep_m, ep_d, m, date_value):
    """A trade (a market's units all closed) ends: remembered with its date, for the trade counts."""
    k = cnt[4]
    if k < ep_m.shape[0]:
        ep_m[k] = m
        ep_d[k] = date_value
    cnt[4] = k + 1


@jit
def _compact(m, u_n, u_ei, u_ep, u_sh, u_ini, u_risk, u_cap, u_tp, u_ec):
    """Drops the units with no shares left, keeping the order of the others."""
    k = 0
    for j in range(u_n[m]):
        if u_sh[m, j] > 1e-9:
            if k != j:
                u_ei[m, k] = u_ei[m, j]
                u_ep[m, k] = u_ep[m, j]
                u_sh[m, k] = u_sh[m, j]
                u_ini[m, k] = u_ini[m, j]
                u_risk[m, k] = u_risk[m, j]
                u_cap[m, k] = u_cap[m, j]
                u_tp[m, k] = u_tp[m, j]
                u_ec[m, k] = u_ec[m, j]
            k += 1
    u_n[m] = k


@jit
def _open_unit(st, cnt, mp, P, Fl, m, i, nb, base, open_, close, n_value, tp_n_value, current_notional, eq_mtm, year, margin_room, asset_cap, gross_room,
               u_n, u_ei, u_ep, u_sh, u_ini, u_risk, u_cap, u_tp, u_ec):
    """engine open_unit() + size_unit() for this configuration. True when a unit was opened."""
    if Fl[F_NEXT] == 1:
        nxt = i + 1
        if nxt >= nb:
            return False
        raw = open_[base + nxt]                         # the signal was seen at this close; the order fills at the next open
        if not np.isfinite(raw):
            return False
    else:
        raw = close[base + i]                           # filled at the very close that produced the signal
    fill = raw * mp[m, C_ENTRY]                         # entry fill: slippage and half the spread on top
    rp = P[P_RISK] * mp[m, C_RMULT]                     # the market's risk multiplier
    rp *= _dd_scale(st, P, Fl, eq_mtm, year)            # the Turtles' drawdown scaling
    stop_n_mult = P[P_STOPN]
    if np.isnan(n_value) or n_value <= 0 or stop_n_mult <= 0:
        return False
    risk_amount = eq_mtm * (rp / 100.0)
    stop_distance = stop_n_mult * n_value
    target_shares = risk_amount / stop_distance
    final_shares = target_shares
    step = mp[m, C_STEP]
    if step > 0.0:                                      # whole contracts: the nearest number (a half goes up); when that is none, optionally one contract anyway
        whole = np.floor(target_shares / step + 0.5 + 1e-9)
        if whole < 1.0:
            if Fl[F_TAKEMIN] == 0:
                return False
            whole = 1.0
        if whole == 1.0 and target_shares < step * (1 - 1e-9) and P[P_TAKEMINRISK] > 0.0 and step * stop_distance > eq_mtm * P[P_TAKEMINRISK] / 100.0:
            return False
        final_shares = whole * step
    final_notional = final_shares * fill
    if final_shares <= 1e-9:
        return False
    # the limits and the free margin never shrink a unit: it is bought whole or not at all
    if Fl[F_ALLOC] == 1 and asset_cap == asset_cap:     # allocation: the market's share is the ONLY cap
        max_total_notional = np.inf
    else:
        max_total_notional = (P[P_EXPO] / 100.0) * eq_mtm
    room_left = max_total_notional - current_notional
    if asset_cap == asset_cap:                          # the margin slice / allocation share: this market's share of the equity, as margin
        slice_left = asset_cap - current_notional
        if slice_left < room_left:
            room_left = slice_left
    if final_notional > room_left * (1 + 1e-9):
        return False
    if P[P_RISKCAP] == P[P_RISKCAP]:                    # the account's open-risk cap is on
        room = (P[P_RISKCAP] / 100.0) * eq_mtm - st[1]
        if final_shares * stop_distance > room * (1 + 1e-9):
            return False
    if gross_room == gross_room and final_notional > gross_room * (1 + 1e-9):      # the total-exposure cap of the leverage setting
        return False
    if margin_room == margin_room and final_notional > margin_room * (1 + 1e-9):   # the free-margin check
        return False
    j = u_n[m]
    if j >= u_ei.shape[1]:
        cnt[1] = 2                                      # more open units than the arrays hold: the run is refused
        return False
    comm = _comm(mp, m, final_shares, final_notional)
    st[0] -= comm
    u_ei[m, j] = i
    u_ep[m, j] = fill
    u_sh[m, j] = final_shares
    u_ini[m, j] = final_shares
    u_risk[m, j] = final_shares * stop_distance
    u_cap[m, j] = final_notional
    u_tp[m, j] = P[P_TPN] * tp_n_value
    u_ec[m, j] = comm
    st[1] += final_shares * stop_distance
    u_n[m] = j + 1
    return True


@jit
def run_clean(n_dates, bar_of_date, date_ns, mdate_ns, year_of_date, carry_days, carry_rates, open_, high, low, close, entry_lvl, add_lvl, atr_sl, atr_tp, off, nbars, mp, P, Fl, ev, evd, ep_m, ep_d):
    n_mk = off.shape[0]
    next_open = Fl[F_NEXT] == 1
    log = Fl[F_LOG] == 1
    eq_curve = np.full(n_dates, np.nan)
    st = np.zeros(8)                                    # [cash equity, sum of the open units' risk, highest initial margin / equity seen, peak equity, year-start equity, last close's equity, year, -]
    st[0] = P[P_CAPITAL]
    st[3] = P[P_CAPITAL]
    st[4] = P[P_CAPITAL]
    st[5] = P[P_CAPITAL]
    st[6] = -1.0
    cnt = np.zeros(5, np.int64)                         # [events counted, status: 0 ok / 2 too many open units, margin calls, 1 when the account was wiped out, trades ended]
    cur_i = np.full(n_mk, -1, np.int64)
    u_n = np.zeros(n_mk, np.int64)
    u_ei = np.zeros((n_mk, MAXU), np.int64)
    u_ep = np.zeros((n_mk, MAXU))
    u_sh = np.zeros((n_mk, MAXU))
    u_ini = np.zeros((n_mk, MAXU))
    u_risk = np.zeros((n_mk, MAXU))
    u_cap = np.zeros((n_mk, MAXU))
    u_tp = np.zeros((n_mk, MAXU))
    u_ec = np.zeros((n_mk, MAXU))
    stop = np.full(n_mk, np.nan)
    max_units = Fl[F_MAXU]
    stop_n_mult = P[P_STOPN]
    for d in range(n_dates):
        if Fl[F_CARRY] == 1 and d > 0:
            # interest on the account and the positions, the dividends, the broker's markup on the borrowed part: for the days since the previous date, on the account as it closed then
            years = carry_days[d - 1] / 365.0
            rate = carry_rates[d]
            eq = _equity(st, Fl, n_mk, cur_i, u_n, u_ei, u_ep, u_sh, close, off)
            amount = eq * rate * years
            market_value = 0.0
            for m in range(n_mk):
                ci = cur_i[m]
                if ci < 0:
                    continue
                k = u_n[m]
                if k > 0:
                    px = close[off[m] + ci]
                    for j in range(k):
                        position = u_sh[m, j] * px
                        market_value += position
                        amount += position * (mp[m, C_DIV] - rate) * years
            if P[P_SPREAD] != 0.0:
                over = market_value - eq
                if not (over > 0.0):
                    over = 0.0
                amount -= over * P[P_SPREAD] / 100.0 * years
            st[0] += amount
        # the holding cost of what each market with a bar today holds, in the engine's market order, before anything trades
        for m in range(n_mk):
            if bar_of_date[d, m] >= 0:
                hp = mp[m, C_HOLD]
                if hp > 0:
                    if cur_i[m] >= 0:
                        days = (date_ns[d] - mdate_ns[off[m] + cur_i[m]]) // NS_PER_DAY
                        if days < 1:
                            days = 1
                        cdays = float(days)
                    else:
                        cdays = 365.0 / 252.0
                    notional = 0.0
                    for j in range(u_n[m]):
                        notional += u_cap[m, j]
                    if notional > 0:
                        st[0] -= notional * (hp / 100.0) * cdays / 365.0
        shift = d % n_mk if Fl[F_ROTATE] == 1 else 0
        year = float(year_of_date[d])
        for kk in range(n_mk):
            m = (shift + kk) % n_mk
            i = bar_of_date[d, m]
            if i < 0:
                continue
            cur_i[m] = i
            base = off[m]
            nb = nbars[m]
            b = base + i
            nu = u_n[m]
            if nu > 0:
                # take-profit: each unit closes completely at its entry + multiplier x ATR when the high reaches it (a gap up fills at the open)
                for j in range(nu):
                    sh = u_sh[m, j]
                    if sh > 1e-9:
                        level = u_ep[m, j] + 1.0 * u_tp[m, j]
                        if high[b] >= level:
                            partial = u_ini[m, j] * 1.0
                            if sh < partial:
                                partial = sh
                            partial = _round_partial(mp, m, partial, sh, False)
                            if partial > 1e-9:
                                raw = level
                                if open_[b] > raw:
                                    raw = open_[b]
                                _close_unit(st, cnt, ev, evd, log, mp, m, j, u_ep, u_ini, u_risk, u_ec, u_ei, raw, R_TP, partial, i, date_ns[d])
                                u_sh[m, j] = sh - partial
                                u_cap[m, j] = u_sh[m, j] * u_ep[m, j]
                _compact(m, u_n, u_ei, u_ep, u_sh, u_ini, u_risk, u_cap, u_tp, u_ec)
                nu = u_n[m]
                if nu == 0:
                    stop[m] = np.nan
                    _episode(cnt, ep_m, ep_d, m, date_ns[d])
                else:
                    n_here = atr_sl[b]
                    cs = stop[m]
                    if low[b] <= cs:
                        # the shared stop: filled at the stop (less the stop slippage), or at the open when the bar opened below it
                        raw = cs * (1.0 - P[P_STOPSLIP] / 100.0)
                        if open_[b] < cs:
                            raw = open_[b]
                        for j in range(nu):
                            _close_unit(st, cnt, ev, evd, log, mp, m, j, u_ep, u_ini, u_risk, u_ec, u_ei, raw, R_SL, u_sh[m, j], i, date_ns[d])
                        u_n[m] = 0
                        stop[m] = np.nan
                        _episode(cnt, ep_m, ep_d, m, date_ns[d])
                    else:
                        a = add_lvl[b]
                        if a == a and close[b] > a and nu < max_units:
                            cur_not = 0.0
                            for j in range(nu):
                                cur_not += u_cap[m, j]
                            eq_mtm = _equity(st, Fl, n_mk, cur_i, u_n, u_ei, u_ep, u_sh, close, off)
                            margin_room, asset_cap, gross_room = _caps(P, Fl, eq_mtm, n_mk, cur_i, u_n, u_ei, u_ep, u_sh, close, off, mp, m)
                            if _open_unit(st, cnt, mp, P, Fl, m, i, nb, base, open_, close, n_here, atr_tp[b], cur_not, eq_mtm, year, margin_room, asset_cap, gross_room,
                                          u_n, u_ei, u_ep, u_sh, u_ini, u_risk, u_cap, u_tp, u_ec):
                                ns = u_ep[m, u_n[m] - 1] - stop_n_mult * n_here
                                if Fl[F_NEVER] == 1 and not (ns > cs):
                                    ns = cs                                         # the stop is never loosened
                                stop[m] = ns
            else:
                n_here = atr_sl[b]
                lvl = entry_lvl[b]
                if lvl == lvl and close[b] > lvl + 0 and n_here == n_here and n_here > 0:
                    eq_mtm = _equity(st, Fl, n_mk, cur_i, u_n, u_ei, u_ep, u_sh, close, off)
                    margin_room, asset_cap, gross_room = _caps(P, Fl, eq_mtm, n_mk, cur_i, u_n, u_ei, u_ep, u_sh, close, off, mp, m)
                    if _open_unit(st, cnt, mp, P, Fl, m, i, nb, base, open_, close, n_here, atr_tp[b], 0.0, eq_mtm, year, margin_room, asset_cap, gross_room,
                                  u_n, u_ei, u_ep, u_sh, u_ini, u_risk, u_cap, u_tp, u_ec):
                        stop[m] = u_ep[m, u_n[m] - 1] - stop_n_mult * n_here
        if Fl[F_MARGIN] == 1:
            # the daily margin check (on closes): when equity is below the maintenance margin of everything open, the unit using the most margin is sold at its close, one after another, until it is covered
            ur, init_req, maint_req = _ur_margin(n_mk, cur_i, u_n, u_ei, u_ep, u_sh, close, off, mp, next_open)
            account = st[0] + ur
            if account > 0:
                use = init_req / account
                if use > st[2]:
                    st[2] = use
            if not (account >= maint_req):
                cnt[2] += 1
                while True:
                    bm = -1
                    bj = -1
                    bval = 0.0
                    for m in range(n_mk):
                        ci = cur_i[m]
                        if ci < 0:
                            continue
                        k = u_n[m]
                        if k > 0:
                            px = close[off[m] + ci]
                            r1 = mp[m, C_MAINT]
                            for j in range(k):
                                used = u_sh[m, j] * px * r1
                                if bm < 0 or used > bval:
                                    bm = m
                                    bj = j
                                    bval = used
                    if bm < 0:
                        break
                    ci = cur_i[bm]
                    _close_unit(st, cnt, ev, evd, log, mp, bm, bj, u_ep, u_ini, u_risk, u_ec, u_ei, close[off[bm] + ci], R_MARGIN, u_sh[bm, bj], ci, date_ns[d])
                    for jj in range(bj, u_n[bm] - 1):             # the unit leaves the list; the others keep their order
                        u_ei[bm, jj] = u_ei[bm, jj + 1]
                        u_ep[bm, jj] = u_ep[bm, jj + 1]
                        u_sh[bm, jj] = u_sh[bm, jj + 1]
                        u_ini[bm, jj] = u_ini[bm, jj + 1]
                        u_risk[bm, jj] = u_risk[bm, jj + 1]
                        u_cap[bm, jj] = u_cap[bm, jj + 1]
                        u_tp[bm, jj] = u_tp[bm, jj + 1]
                        u_ec[bm, jj] = u_ec[bm, jj + 1]
                    u_n[bm] -= 1
                    if u_n[bm] == 0:
                        stop[bm] = np.nan
                        _episode(cnt, ep_m, ep_d, bm, date_ns[d])
                    ur2, _i2, maint_req = _ur_margin(n_mk, cur_i, u_n, u_ei, u_ep, u_sh, close, off, mp, next_open)
                    account = st[0] + ur2
                    if account >= maint_req:
                        break
                if st[0] <= 0:
                    st[0] = 0.0                               # gapped through zero: the account is wiped out
                    cnt[3] = 1
        eq_now = _equity(st, Fl, n_mk, cur_i, u_n, u_ei, u_ep, u_sh, close, off)
        eq_curve[d] = eq_now
        # mark_close: the running peak, and the year-start reference of the drawdown scaling
        if year != st[6]:
            st[6] = year
            st[4] = st[5]
        if eq_now > st[3]:
            st[3] = eq_now
        st[5] = eq_now
    # the data ends: everything still open is closed at each market's last close, in market order
    for m in range(n_mk):
        last = off[m] + nbars[m] - 1
        had = u_n[m] > 0
        for j in range(u_n[m]):
            _close_unit(st, cnt, ev, evd, log, mp, m, j, u_ep, u_ini, u_risk, u_ec, u_ei, close[last], R_END, u_sh[m, j], nbars[m] - 1, mdate_ns[last])
        if had:
            _episode(cnt, ep_m, ep_d, m, mdate_ns[last])
    if n_dates > 0:
        eq_curve[n_dates - 1] = st[0]
    return eq_curve, st, cnt


@jit
def mh_events(c, top, pos, nxt, buf, min_age, max_age):
    """td.monthly_high_events() as a compiled loop: True on every bar that is the FIRST breakout of a monthly high that is usable on that bar (the same comparisons, the scan of each month stops at its first breakout)."""
    n = c.shape[0]
    event = np.zeros(n, np.bool_)
    for g in range(top.shape[0]):
        t0 = nxt[g]
        if t0 >= n or np.isnan(top[g]):
            continue
        th = top[g]
        t = -1
        for i in range(t0, n):
            if c[i] > th + buf[i]:
                t = i
                break
        if t < 0:
            continue
        age = t - pos[g]
        if min_age <= age and age <= max_age:
            event[t] = True
    return event


def _ns(index) -> np.ndarray:
    return index.values.astype("datetime64[ns]").astype(np.int64)


class KernelFeatures:
    """Everything a search trial needs, as plain arrays, cached per window: the price arrays, each market's month table, each ATR / moving-average array once per period. A trial then costs only the
    compiled event scan and a few array operations per market -- no pandas frames. The arrays equal what td.build_features() / wf_fast.FeatureCache give (see research/fast_kernel/parity_test.py)."""

    def __init__(self, raw: dict, sim_start=None):
        self.names = list(raw)
        self.sim_start = pd.Timestamp(sim_start) if sim_start is not None else None
        self.frames = {n: raw[n] for n in self.names}
        for n, df in self.frames.items():
            if not df.index.is_unique or not df.index.is_monotonic_increasing:
                raise ValueError(f"fast kernel: {n}: dates are not unique and sorted")
        self.months = {n: td.monthly_high_months(df.index, df["High"]) for n, df in self.frames.items()}
        self.cut = {n: (int(df.index.searchsorted(self.sim_start)) if self.sim_start is not None else 0) for n, df in self.frames.items()}
        self.px = {n: {k: df[c].to_numpy(dtype=np.float64) for k, c in (("open", "Open"), ("high", "High"), ("low", "Low"), ("close", "Close"))} for n, df in self.frames.items()}
        self._memo = {}
        sliced = [df.index[self.cut[n]:] for n, df in self.frames.items()]
        if not sliced or any(len(ix) == 0 for ix in sliced):
            raise ValueError("fast kernel: a market has no bars from the start date")
        all_dates = sliced[0]
        for ix in sliced[1:]:
            all_dates = all_dates.union(ix)
        self.dates = all_dates
        self.nbars = np.array([len(ix) for ix in sliced], dtype=np.int64)
        self.off = np.concatenate([[0], np.cumsum(self.nbars)[:-1]]).astype(np.int64)
        self.bar_of_date = np.full((len(all_dates), len(sliced)), -1, dtype=np.int64)
        for m, ix in enumerate(sliced):
            self.bar_of_date[all_dates.get_indexer(ix), m] = np.arange(len(ix))
        self.market_dates = sliced
        self.date_ns = _ns(all_dates)
        self.mdate_ns = np.concatenate([_ns(ix) for ix in sliced])
        self.year = np.asarray(all_dates.year, dtype=np.int64)
        self._flat = {k: np.concatenate([self.px[n][k][self.cut[n]:] for n in self.names]) for k in ("open", "high", "low", "close")}

    def _atr(self, name, period):
        key = ("atr", name, int(period))
        if key not in self._memo:
            self._memo[key] = td.compute_atr(self.frames[name], int(period)).to_numpy(dtype=np.float64)
        return self._memo[key]

    def _average(self, name, period, kind):
        key = ("avg", name, int(period), kind)
        if key not in self._memo:
            close = self.frames[name]["Close"]
            if kind == "sma":
                avg = close.rolling(int(period)).mean()
            else:
                avg = close.ewm(span=int(period), adjust=False).mean()
                avg.iloc[:int(period)] = np.nan                    # EMA warm-up, like the EMA entry
            self._memo[key] = avg.to_numpy(dtype=np.float64)
        return self._memo[key]

    def level(self, name, buffer_n_mult, min_age, max_age, ma_period, ma_type, n_period):
        """The monthly-high entry level (and add level: the same array) of one market, on the whole history of the window's data, as td.monthly_high_entry_level() builds it."""
        close = self.px[name]["close"]
        atr = self._atr(name, n_period)
        top, pos, nxt = self.months[name]
        event = mh_events(close, top, pos, nxt, float(buffer_n_mult) * atr, int(min_age), int(max_age))
        level = np.where(event, 0.0, np.inf)
        level = np.where(np.isnan(atr) | (np.arange(len(close)) < int(max_age)), np.nan, level)
        if ma_period and int(ma_period) > 0:
            level = np.where(close > self._average(name, ma_period, str(ma_type).lower()), level, np.nan)
        return level

    def trial(self, sysdef: dict) -> dict:
        """The kernel's input arrays for the settings in `sysdef` (td.SYSTEMS[0] after apply_params, or any dict with the same keys)."""
        mh = td.monthly_high_settings(sysdef["name"], sysdef)
        mha = td.monthly_high_add_settings(sysdef)
        if mh is None or mha != mh:
            raise ValueError("fast kernel: the monthly-high entry and add settings must be the same")
        entry, atr_sl, atr_tp = [], [], []
        for n in self.names:
            c = self.cut[n]
            lv = self.level(n, sysdef["entry_buffer_n_mult"], mh[0], mh[1], mh[2], mh[3], sysdef["n_atr_period"])
            entry.append(lv[c:])
            atr_sl.append(self._atr(n, sysdef["n_atr_period"])[c:])
            atr_tp.append(self._atr(n, sysdef["tp_atr_period"])[c:])
        entry = np.concatenate(entry)
        return {"names": self.names, "dates": self.dates, "n_dates": len(self.dates), "nbars": self.nbars, "off": self.off, "bar_of_date": self.bar_of_date, "open": self._flat["open"],
                "high": self._flat["high"], "low": self._flat["low"], "close": self._flat["close"], "entry": entry, "add": entry, "atr_sl": np.concatenate(atr_sl), "atr_tp": np.concatenate(atr_tp),
                "market_dates": self.market_dates, "date_ns": self.date_ns, "mdate_ns": self.mdate_ns, "year": self.year}


# ------------------------------------------------------------------------------------------------------------------------------------ the Python side
def settings_problem():
    """None when the engine's CURRENT module settings are ones the kernel reproduces, else the reason it cannot (the caller then uses the full engine). It reads the engine's own settings, so it follows
    whatever the app set."""
    if len(td.SYSTEMS) != 1:
        return "more than one system"
    s = td.SYSTEMS[0]
    for key, value in td.MH_CLEAN_SYSTEM_PARAMS.items():
        if s.get(key) != value:
            return f"system setting {key} is not the clean monthly-high value"
    return account_problem()


def account_problem():
    """The account part of settings_problem(): None when the engine's account / sizing / risk settings are ones the kernel reproduces (it does not look at the system, which a search sets trial by trial)."""
    sl = td.ASSET_MARGIN_SLICE
    checks = [("margin slice", (not sl) or sl == "equal" or isinstance(sl, dict) or (isinstance(sl, (int, float)) and not isinstance(sl, bool))),
              ("risk overlays", not (td.VOL_TARGET_PCT or td.HITRATE_WINDOW or td.EQUITY_MA_WINDOW or td.SHOCK_PAUSE_LOSS_PCT)),
              ("tail sizing", not td.GAP_SIZING_K and td.STRESS_TOTAL_CAP_PCT is None and td.STRESS_SINGLE_CAP_PCT is None and td.STRESS_CLUSTER_CAP_PCT is None and td.BOOK_VOL_CAP_PCT is None),
              ("entry ranking", not td.ENTRY_TOP_K), ("risk multipliers", td.ATH_RISK_MULT == 1.0 and td.BELOW_ATH_RISK_MULT == 1.0 and td.CHOP_RISK_MULT == 1.0 and not td.EXTENSION_MA and not td.VOL_RISK_GAMMA
                                                          and not td.ENTRY_EMA_PERIOD),
              ("daily loss stop", not td.DAILY_LOSS_STOP_N_MULT and not td.DAILY_LOSS_STOP_PCT), ("execution timing", td.EXECUTION_TIMING in ("next_open", "same_close")),
              ("market order", td.ASSET_PRIORITY in ("rotate", "fixed"))]
    for label, ok in checks:
        if not ok:
            return f"unsupported setting: {label}"
    return None


def supported(features: dict):
    """None when the kernel can run this exact setup (settings AND the data in `features`), else the reason it cannot."""
    problem = settings_problem()
    if problem is not None:
        return problem
    s = td.SYSTEMS[0]
    for name, df in features.items():
        if not df.index.is_unique or not df.index.is_monotonic_increasing:
            return f"{name}: dates are not unique and sorted"
        if f"exit_low_level_{s['name']}" in df and not df[f"exit_low_level_{s['name']}"].isna().all():
            return f"{name}: a channel exit level is present"
    return None


def market_params(names) -> np.ndarray:
    """One row per market: the contract step, the entry and exit fill factors, the fee kind / contract size / fee, the commission rate, the holding cost, the margin rates, the risk multiplier, the margin
    slice / allocation share and the dividend yield, as the engine reads them (per-market overrides in ASSET_COSTS, the fee schedule, SIZE_STEP, MARGIN_SPEC, ASSET_RISK_MULT, ASSET_MARGIN_SLICE)."""
    mp = np.zeros((len(names), 14))
    mults = td.asset_risk_multipliers(list(names))
    sl = td.ASSET_MARGIN_SLICE
    for k, name in enumerate(names):
        rates = td.MARGIN_SPEC.get(name, td.DEFAULT_MARGIN_RATES)
        mp[k, C_INIT], mp[k, C_MAINT] = float(rates[0]), float(rates[1])
        slippage = td._asset_cost(name, "slippage_pct", td.SLIPPAGE_PCT)
        spread = td._asset_cost(name, "spread_pct", td.SPREAD_PCT)
        mp[k, C_STEP] = float(td.SIZE_STEP.get(name) or 0.0) if td.SIZE_STEP else 0.0
        mp[k, C_ENTRY] = 1 + (slippage + spread / 2) / 100.0
        mp[k, C_EXIT] = 1 - (slippage + spread / 2) / 100.0
        spec = td.FEE_SCHEDULE.get(name) if td.USE_PER_CONTRACT_FEES else None
        if spec is not None:
            mp[k, C_FEEKIND], mp[k, C_FEEMULT], mp[k, C_FEEPER] = 1.0, float(spec["multiplier"]), float(spec["fee_per_contract"])
            mp[k, C_FEEREF] = float(spec.get("reference_price") or 0.0)
        mp[k, C_COMM] = td._asset_cost(name, "commission_pct", td.COMMISSION_PCT) / 100.0
        mp[k, C_HOLD] = td._asset_cost(name, "holding_pct", td.HOLDING_COST_PCT_PER_YEAR)
        mp[k, C_RMULT] = float(mults[name])
        if not sl:
            mp[k, C_SLICE] = np.nan
        elif isinstance(sl, dict):
            mp[k, C_SLICE] = float(sl.get(name, 0.0)) / 100.0
        elif sl == "equal":
            mp[k, C_SLICE] = 1.0 / max(len(names), 1)
        else:
            mp[k, C_SLICE] = float(sl) / 100.0
        mp[k, C_DIV] = float(td.CARRY_DIVIDEND_YIELD.get(name, 0.0)) if td.CARRY_DIVIDEND_YIELD else 0.0
    return mp


def prepare(features: dict) -> dict:
    """The kernel's input arrays from the engine's own feature frames (the same columns the engine reads): one flat array per field, the markets one after another, plus the day -> bar table."""
    name = td.SYSTEMS[0]["name"]
    names = list(features)
    frames = [features[n] for n in names]
    all_dates = frames[0].index
    for df in frames[1:]:
        all_dates = all_dates.union(df.index)
    n_dates = len(all_dates)
    nbars = np.array([len(df) for df in frames], dtype=np.int64)
    off = np.concatenate([[0], np.cumsum(nbars)[:-1]]).astype(np.int64)
    bar_of_date = np.full((n_dates, len(frames)), -1, dtype=np.int64)
    for m, df in enumerate(frames):
        bar_of_date[all_dates.get_indexer(df.index), m] = np.arange(len(df))

    def cat(column):
        return np.concatenate([np.asarray(df[column].to_numpy(), dtype=np.float64) for df in frames])
    return {"names": names, "dates": all_dates, "n_dates": n_dates, "nbars": nbars, "off": off, "bar_of_date": bar_of_date,
            "open": cat("Open"), "high": cat("High"), "low": cat("Low"), "close": cat("Close"), "entry": cat(f"breakout_level_{name}"), "add": cat(f"mh_add_level_{name}"),
            "atr_sl": cat(f"n_{name}"), "atr_tp": cat(f"tp_n_{name}"), "market_dates": [df.index for df in frames],
            "date_ns": _ns(all_dates), "mdate_ns": np.concatenate([_ns(df.index) for df in frames]), "year": np.asarray(all_dates.year, dtype=np.int64)}


_CARRY_MEMO = {}


def _carry_arrays(dates):
    """The annual rate in force on each date and the calendar days since the previous date, as simulate_portfolio() builds them."""
    key = (id(td.CARRY_RATE_SERIES), float(td.CARRY_RATE_FLAT), id(dates), len(dates))
    hit = _CARRY_MEMO.get("k")
    if hit is not None and hit[0] == key:
        return hit[1], hit[2]
    rates = td.carry_rates_for(dates)
    days = np.diff(dates.values).astype("timedelta64[D]").astype(float)
    _CARRY_MEMO["k"] = (key, rates, days, dates, td.CARRY_RATE_SERIES)         # the dates and the series are kept so their ids stay unique while cached
    return rates, days


def simulate(features: dict, log_events: bool = True, prepared: dict = None) -> dict:
    """Runs the kernel on feature frames (the dict simulate_portfolio() takes), or on arrays prepared by KernelFeatures. Returns {'equity': Series, 'status': int, 'episodes': (market index, date ns) of every
    trade that ended, ...}; with log_events also 'events' / 'event_dates' (every closed unit). Raises when the setup is unsupported."""
    reason = settings_problem() if prepared is not None else supported(features)       # arrays prepared by KernelFeatures were checked when they were built
    if reason is not None:
        raise ValueError("fast kernel cannot run this setup: " + reason)
    p = prepared or prepare(features)
    s = td.SYSTEMS[0]
    n_mk = len(p["names"])
    alloc = td.allocation_mode()
    P = np.zeros(12)
    P[P_CAPITAL] = float(td.PORTFOLIO_STARTING_CAPITAL if td.PORTFOLIO_STARTING_CAPITAL is not None else td.STARTING_CAPITAL_PER_ASSET * n_mk)
    P[P_STOPN], P[P_TPN], P[P_RISK] = float(s["stop_n_mult"]), float(s["tp_n_mult"]), float(s["risk_per_trade_pct"])
    P[P_EXPO] = float(td.MAX_TOTAL_EXPOSURE_PCT)
    P[P_RISKCAP] = float(td.MAX_PORTFOLIO_RISK_PCT) if (td.USE_PORTFOLIO_RISK_CAP and not alloc) else np.nan      # an allocation replaces the open-risk cap
    P[P_STOPSLIP], P[P_TAKEMINRISK] = float(td.STOP_SLIPPAGE_PCT), float(td.TAKE_MIN_MAX_RISK_PCT or 0.0)
    P[P_GROSS] = float(td.MAX_GROSS_EXPOSURE_PCT) if td.MAX_GROSS_EXPOSURE_PCT else np.nan
    P[P_DDTH], P[P_DDF] = float(td.DRAWDOWN_SCALING_THRESHOLD), float(td.DRAWDOWN_SCALING_FACTOR)
    P[P_SPREAD] = float(td.CARRY_BORROW_SPREAD_PCT or 0.0)
    Fl = np.zeros(12, np.int64)
    Fl[F_MAXU], Fl[F_TAKEMIN], Fl[F_MARGIN] = int(s["max_units_per_trend"]), int(bool(td.TAKE_MIN_ONE_UNIT)), int(bool(td.USE_MARGIN_CALLS))
    Fl[F_ROTATE], Fl[F_LOG], Fl[F_NEXT] = int(td.ASSET_PRIORITY == "rotate"), int(bool(log_events)), int(td.EXECUTION_TIMING == "next_open")
    Fl[F_MTM], Fl[F_ALLOC], Fl[F_CARRY] = int(bool(td.MARK_TO_MARKET or td.USE_MARGIN_CALLS)), int(alloc), int(td.CARRY_MODE == "futures")
    Fl[F_DD], Fl[F_DDPEAK], Fl[F_NEVER] = int(bool(td.USE_DRAWDOWN_SCALING)), int(td.DRAWDOWN_SCALING_REFERENCE == "peak"), int(bool(td.NEVER_LOOSEN_STOPS))
    rates, days = _carry_arrays(p["dates"]) if Fl[F_CARRY] else (np.zeros(1), np.zeros(1))
    ev = np.zeros((4 * p["n_dates"] + 1000 if log_events else 1, 8))
    evd = np.zeros(ev.shape[0], dtype=np.int64)
    n_ep = int(p["nbars"].sum()) // 2 + n_mk + 10                    # a trade needs at least two bars
    ep_m, ep_d = np.zeros(n_ep, dtype=np.int64), np.zeros(n_ep, dtype=np.int64)
    eq, st, cnt = run_clean(p["n_dates"], p["bar_of_date"], p["date_ns"], p["mdate_ns"], p["year"], days, rates, p["open"], p["high"], p["low"], p["close"], p["entry"], p["add"], p["atr_sl"],
                            p["atr_tp"], p["off"], p["nbars"], market_params(p["names"]), P, Fl, ev, evd, ep_m, ep_d)
    status = int(cnt[1])
    if log_events and cnt[0] > ev.shape[0]:
        status = 3
    if cnt[4] > n_ep:
        status = 4
    out = {"equity": pd.Series(eq, index=p["dates"]), "status": status, "n_events": int(cnt[0]), "final": float(st[0]), "max_margin_use": float(st[2]), "n_margin_calls": int(cnt[2]), "wiped_out": bool(cnt[3]),
           "episodes": (ep_m[:int(cnt[4])], ep_d[:int(cnt[4])]), "names": p["names"]}
    if log_events:
        out["events"] = ev[:min(int(cnt[0]), ev.shape[0])]
        out["event_dates"] = evd[:min(int(cnt[0]), ev.shape[0])]
    return out


def starting_capital(n_markets: int) -> float:
    """The account's starting capital as simulate_portfolio() takes it (the portfolio capital when set, else the per-market capital times the number of markets)."""
    return float(td.PORTFOLIO_STARTING_CAPITAL if td.PORTFOLIO_STARTING_CAPITAL is not None else td.STARTING_CAPITAL_PER_ASSET * n_markets)


def warm_up():
    """Compiles every kernel function now (or loads it from the on-disk cache), with the same argument types a real run uses, so that worker processes started afterwards only load the cache instead of each
    compiling the kernel at the same moment. Safe to call any number of times."""
    n = 6
    c = np.linspace(100.0, 110.0, n)
    mh_events(c, np.array([105.0, np.nan]), np.array([1.0, np.nan]), np.array([2, n], dtype=np.int64), np.zeros(n), 1, 5)
    P = np.zeros(12)
    P[P_CAPITAL], P[P_STOPN], P[P_TPN], P[P_RISK], P[P_EXPO] = 1000.0, 2.0, 4.0, 1.0, 300.0
    P[P_RISKCAP] = P[P_GROSS] = np.nan
    P[P_DDTH], P[P_DDF] = 0.1, 0.2
    Fl = np.zeros(12, np.int64)
    Fl[F_MAXU], Fl[F_NEXT], Fl[F_MTM], Fl[F_ROTATE], Fl[F_MARGIN], Fl[F_LOG] = 5, 1, 1, 1, 1, 1
    mp = np.zeros((1, 14))
    mp[0, C_ENTRY] = mp[0, C_EXIT] = 1.0
    mp[0, C_INIT], mp[0, C_MAINT], mp[0, C_RMULT], mp[0, C_SLICE] = 0.1, 0.05, 1.0, np.nan
    ev = np.zeros((10, 8))
    run_clean(n, np.arange(n, dtype=np.int64).reshape(n, 1), np.arange(n, dtype=np.int64) * NS_PER_DAY, np.arange(n, dtype=np.int64) * NS_PER_DAY, np.full(n, 2020, dtype=np.int64),
              np.zeros(1), np.zeros(1), c, c + 1.0, c - 1.0, c, np.full(n, np.inf), np.full(n, np.inf), np.ones(n), np.ones(n), np.zeros(1, dtype=np.int64), np.array([n], dtype=np.int64), mp, P, Fl,
              ev, np.zeros(10, dtype=np.int64), np.zeros(10, dtype=np.int64), np.zeros(10, dtype=np.int64))
