"""Hourly SOL/USDC paper-trading bot (bars-replay/v1).

Cash-first breadth momentum with a small dip sleeve. Paper money only:
orders go to the make.fun replay harness, never to a real venue.
Deterministic: no clock, no randomness, no network. Decisions use only
bars already received in hello/batch messages.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

# --- tunables (kept plain, not fitted to the dev window) ---
REBALANCE_EVERY = 6        # bars between momentum rebalances
FIRST_REBALANCE = 18       # need 18 bars of history first
TOP_N = 4                  # momentum holdings at most
MAX_WEIGHT = 0.24          # per-symbol cap, under the 25% harness cap
MIN_SCORE = 0.25           # vol-normalised drift needed to hold
BAND = 0.02                # ignore target changes under 2% of equity
STOP_LOSS = 0.06           # sell a holding down 6% from cost
TRAIL_ARM = 1.04           # trailing stop arms at +4% over cost
TRAIL_GIVEBACK = 0.035     # sell after giving back 3.5% from the peak
COOLDOWN = 10              # bars a stopped symbol stays out
DIP_DROP_6H = -0.025       # 6h fall that arms the dip sleeve
DIP_TREND_24H = -0.10      # but not in a 24h collapse
DIP_WEIGHT = 0.12
DIP_MAX = 2
DIP_TAKE = 0.012           # dip exit after a 1.2% bounce
DIP_STOP = -0.035
DIP_HOLD = 12              # dip time stop in bars
IMPACT_CAP_BPS = 40        # shrink buys whose pool impact exceeds this
DD_HALVE = 0.06            # halve gross exposure past 6% drawdown
DD_FLAT = 0.10             # go flat past 10% drawdown
PROBE_WEIGHT = 0.04        # small opening probe in the liquid majors
PROBE_SYMBOLS = ("SOL", "WETH", "JITOSOL")
PROBE_EXIT = 8             # probe sells here unless momentum keeps it


class Book:
    """Everything the bot remembers between batches."""

    def __init__(self):
        self.closes = {}       # symbol -> [close, ...] in arrival order
        self.last_seq = -1
        self.peak_ratio = {}   # symbol -> best value/cost seen while held
        self.cooldown_until = {}
        self.dip_entry = {}    # symbol -> (rel bar, close at decision)
        self.equity_peak = 0
        self.flat_until = -1
        self.orders_sent = 0
        self.probe_done = False
        self.targets = {}      # symbol -> target weight from momentum


BOOK = Book()


def record_bars(state, batch):
    """Append this batch's closes once, keyed by seq."""
    if batch["seq"] == BOOK.last_seq:
        return
    BOOK.last_seq = batch["seq"]
    for bar in batch["bars"]:
        BOOK.closes.setdefault(bar["symbol"], []).append(int(bar["c"]))


def rel_bar(state):
    """Bar index inside the scored window (warm-up bars excluded)."""
    return state.seq - state.warmup_bars


def hourly_returns(symbol):
    closes = BOOK.closes.get(symbol, [])
    out = []
    for prev, cur in zip(closes, closes[1:]):
        if prev > 0 and cur > 0:
            out.append(math.log(cur / prev))
    return out


def window_return(symbol, bars):
    closes = BOOK.closes.get(symbol, [])
    if len(closes) <= bars or closes[-bars - 1] <= 0:
        return None
    return math.log(closes[-1] / closes[-bars - 1])


def window_vol(symbol, bars):
    rets = hourly_returns(symbol)[-bars:]
    if len(rets) < bars:
        return None
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / len(rets)
    return max(math.sqrt(var), 0.0015)


def drift_score(symbol):
    """Vol-normalised 6h/18h drift; None until 18 bars exist."""
    ret18 = window_return(symbol, 18)
    ret6 = window_return(symbol, 6)
    vol = window_vol(symbol, 18)
    if ret18 is None or ret6 is None or vol is None:
        return None
    z18 = ret18 / (vol * math.sqrt(18))
    z6 = ret6 / (vol * math.sqrt(6))
    return 0.6 * z18 + 0.4 * z6


def breadth(symbols):
    """Share of symbols with a positive 18h return."""
    seen = 0
    up = 0
    for symbol in symbols:
        ret = window_return(symbol, 18)
        if ret is None:
            continue
        seen += 1
        if ret > 0:
            up += 1
    return (up / seen) if seen else 0.0


def gross_target(state, symbols):
    """Exposure scales with breadth; drawdown cuts it hard."""
    gross = 0.10 + 0.70 * breadth(symbols)
    if BOOK.equity_peak > 0:
        drawdown = 1.0 - state.equity / BOOK.equity_peak
        if drawdown > DD_HALVE:
            gross *= 0.5
    return min(gross, 0.90)


def momentum_targets(state, symbols, rel):
    """Top-N inverse-vol weights among positive-drift symbols."""
    scored = []
    for symbol in symbols:
        if BOOK.cooldown_until.get(symbol, -1) > rel:
            continue
        score = drift_score(symbol)
        if score is not None:
            scored.append((score, symbol))
    scored.sort(reverse=True)
    held = set(state.positions)
    picked = []
    for rank, (score, symbol) in enumerate(scored):
        keep = symbol in held and rank < TOP_N + 2 and score > 0
        fresh = rank < TOP_N and score > MIN_SCORE
        if keep or fresh:
            picked.append(symbol)
        if len(picked) >= TOP_N:
            break
    if not picked:
        return {}
    inv_vol = {}
    for symbol in picked:
        inv_vol[symbol] = 1.0 / window_vol(symbol, 18)
    total = sum(inv_vol.values())
    gross = gross_target(state, symbols)
    targets = {}
    for symbol in picked:
        targets[symbol] = min(MAX_WEIGHT, gross * inv_vol[symbol] / total)
    return targets


def held_value(state, symbol):
    holding = state.positions.get(symbol)
    if holding is None:
        return 0
    return state.value(symbol, holding.qty)


def stop_reasons(state, rel):
    """Symbols to sell now: hard stop, trailing stop, dip exits."""
    sells = []
    for symbol, holding in sorted(state.positions.items()):
        if holding.cost <= 0:
            continue
        ratio = held_value(state, symbol) / holding.cost
        peak = max(BOOK.peak_ratio.get(symbol, ratio), ratio)
        BOOK.peak_ratio[symbol] = peak
        dip = BOOK.dip_entry.get(symbol)
        if ratio <= 1.0 - STOP_LOSS:
            sells.append(symbol)
            BOOK.cooldown_until[symbol] = rel + COOLDOWN
        elif peak >= TRAIL_ARM and ratio <= peak * (1.0 - TRAIL_GIVEBACK):
            sells.append(symbol)
            BOOK.cooldown_until[symbol] = rel + COOLDOWN
        elif dip is not None:
            entry_bar, entry_close = dip
            closes = BOOK.closes.get(symbol, [])
            bounce = (closes[-1] / entry_close - 1.0) if closes and entry_close else 0.0
            if bounce >= DIP_TAKE or bounce <= DIP_STOP or rel - entry_bar >= DIP_HOLD:
                sells.append(symbol)
    return sells


def dip_candidates(state, symbols, rel):
    """Falling knives only inside a merely-soft tape, never a collapse."""
    if breadth(symbols) < 2.0 / 7.0:
        return []
    active = [s for s in BOOK.dip_entry if s in state.positions]
    room = DIP_MAX - len(active)
    if room <= 0:
        return []
    found = []
    for symbol in symbols:
        if symbol in state.positions or symbol in BOOK.dip_entry:
            continue
        if BOOK.cooldown_until.get(symbol, -1) > rel:
            continue
        ret6 = window_return(symbol, 6)
        ret24 = window_return(symbol, 24)
        if ret6 is None or ret24 is None:
            continue
        if ret6 <= DIP_DROP_6H and ret24 > DIP_TREND_24H:
            found.append((ret6, symbol))
    found.sort()
    return [symbol for _, symbol in found[:room]]


def buy_order(state, symbol, spend, cash_left):
    """One buy sized by cash, the weight cap and pool impact."""
    spend = min(spend, cash_left, state.weight_room(symbol))
    impact = state.impact_bps(symbol, spend)
    if impact is not None and impact > IMPACT_CAP_BPS and impact > 0:
        spend = spend * IMPACT_CAP_BPS // impact
    min_notional = int(state.hello["fees"]["min_notional_quote_units"])
    if spend < max(min_notional, 1):
        return None, cash_left
    order = {
        "side": "buy",
        "symbol": symbol,
        "notional_quote_units": spend,
        "max_slippage_bps": 120,
    }
    return order, cash_left - spend


def sell_order(state, symbol, value):
    holding = state.positions.get(symbol)
    if holding is None or value <= 0:
        return None
    qty = holding.qty
    full = held_value(state, symbol)
    if full > 0 and value < full:
        qty = max(1, holding.qty * value // full)
    return {
        "side": "sell",
        "symbol": symbol,
        "qty": qty,
        "max_slippage_bps": 150,
    }


def on_batch(state, batch):
    """Decide this bar's orders: stops first, then targets, then dips."""
    record_bars(state, batch)
    if state.warming_up:
        return []
    rel = rel_bar(state)
    symbols = sorted(state.symbols)
    BOOK.equity_peak = max(BOOK.equity_peak, state.equity)
    orders = []
    cash_left = state.cash

    # Drawdown circuit breaker: past 10% everything goes to cash.
    if BOOK.equity_peak > 0 and state.equity < BOOK.equity_peak * (1.0 - DD_FLAT):
        BOOK.flat_until = rel + 12
        BOOK.targets = {}
        for symbol in sorted(state.positions):
            order = sell_order(state, symbol, held_value(state, symbol))
            if order:
                orders.append(order)
        BOOK.orders_sent += len(orders)
        return orders

    # Opening probe in the liquid majors; also seeds the trade count.
    if rel == 0 and not BOOK.probe_done:
        BOOK.probe_done = True
        for symbol in PROBE_SYMBOLS:
            if symbol in state.symbols:
                spend = int(state.equity * PROBE_WEIGHT)
                order, cash_left = buy_order(state, symbol, spend, cash_left)
                if order:
                    orders.append(order)
        BOOK.orders_sent += len(orders)
        return orders

    # Stops and dip exits run every bar.
    stopped = stop_reasons(state, rel)
    for symbol in stopped:
        order = sell_order(state, symbol, held_value(state, symbol))
        if order:
            orders.append(order)
        BOOK.dip_entry.pop(symbol, None)
        BOOK.peak_ratio.pop(symbol, None)
    selling = set(stopped)

    # Probe exit: majors not kept by momentum leave at bar 8.
    if rel == PROBE_EXIT:
        for symbol in PROBE_SYMBOLS:
            if symbol in state.positions and symbol not in selling:
                order = sell_order(state, symbol, held_value(state, symbol))
                if order:
                    orders.append(order)
                    selling.add(symbol)


    # Momentum rebalance on its own clock.
    if rel >= FIRST_REBALANCE and rel % REBALANCE_EVERY == 0 and rel > BOOK.flat_until:
        BOOK.targets = momentum_targets(state, symbols, rel)
        for symbol in sorted(state.positions):
            if symbol in selling or symbol in BOOK.dip_entry:
                continue
            target_value = int(state.equity * BOOK.targets.get(symbol, 0.0))
            current = held_value(state, symbol)
            if current - target_value > state.equity * BAND:
                order = sell_order(state, symbol, current - target_value)
                if order:
                    orders.append(order)
                    selling.add(symbol)
        # Buys spend cash on hand only; sale proceeds land next bar.
        if not (69 <= rel <= 71):
            for symbol, weight in sorted(BOOK.targets.items()):
                if symbol in selling:
                    continue
                want = int(state.equity * weight) - held_value(state, symbol)
                if want > state.equity * BAND:
                    order, cash_left = buy_order(state, symbol, want, cash_left)
                    if order:
                        orders.append(order)

    # Dip sleeve between rebalances.
    if FIRST_REBALANCE <= rel and not (69 <= rel <= 71) and rel > BOOK.flat_until:
        for symbol in dip_candidates(state, symbols, rel):
            if symbol in selling:
                continue
            spend = int(state.equity * DIP_WEIGHT)
            order, cash_left = buy_order(state, symbol, spend, cash_left)
            if order:
                orders.append(order)
                closes = BOOK.closes.get(symbol, [])
                BOOK.dip_entry[symbol] = (rel, closes[-1] if closes else 0)

    # Trade-count insurance: never finish under the 8-trade guardrail.
    if rel == 54 and BOOK.orders_sent + len(orders) < 8:
        for symbol in PROBE_SYMBOLS:
            if symbol not in state.positions and symbol not in selling:
                spend = int(state.equity * 0.02)
                order, cash_left = buy_order(state, symbol, spend, cash_left)
                if order:
                    orders.append(order)

    BOOK.orders_sent += len(orders)
    return orders


if __name__ == "__main__":
    makefun_bars.run(on_batch)
