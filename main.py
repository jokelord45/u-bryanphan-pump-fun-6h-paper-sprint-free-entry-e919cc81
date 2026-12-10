"""Paper-trading bot for the pumpfun-replay/v2 arena (10 SOL, 6h forward window).

Strategy: momentum with hard exits.
- Track every curve's price (virtual quote / virtual token reserves) and real
  quote reserves per slot.
- Enter only coins that already pulled real SOL in (real reserves >= 2 SOL, so
  the 1%-of-reserve size cap allows a >= 0.02 SOL order, above the 0.01 SOL
  round-trip guardrail) and whose price is rising over the recent window
  without having already gone vertical.
- Stake scales with reserve depth, capped, so a single rug cannot dent the
  10 SOL bankroll (drawdown guardrail is 50%).
- Exit on take-profit, stop-loss, a trailing stop once in profit, or a time
  stop; never re-enter a coin after exiting it.
Deterministic: no clock, no randomness, sorted iteration everywhere.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bot  # noqa: E402

SOL = makefun_bot.LAMPORTS_PER_SOL
MIN_RESERVE = 2 * SOL            # real quote reserves before a coin is buyable
MAX_RESERVE = 90 * SOL           # past this the easy multiple is gone
STAKE_CAP = SOL // 4             # 0.25 SOL max per coin
STAKE_FLOOR = SOL // 50          # 0.02 SOL min (guardrail round trip is 0.01)
TAKE_PROFIT = 1.9                # sell at +90% vs entry price
STOP_LOSS = 0.62                 # sell at -38%
TRAIL_ARM = 1.35                 # trailing stop arms at +35%
TRAIL_GIVEBACK = 0.78            # ...and fires 22% below the peak
TIME_STOP_SLOTS = 2400           # ~16 min at 2.5 slots/s
MOMENTUM_MIN = 1.06              # price up >= 6% over the lookback
MOMENTUM_MAX = 1.65              # but not already vertical
LOOKBACK_SLOTS = 300             # ~2 min
SLIPPAGE_BPS = 1500

# mint -> list of (slot, price) samples, oldest first, pruned to the lookback
history = {}
# mint -> {"entry_price": float, "peak": float, "slot": int}
open_trades = {}
exited = set()
pending_buys = set()
first_slot = None
entries_made = 0


def price_of(curve):
    if curve is None or curve.virtual_token_reserves <= 0:
        return None
    return curve.virtual_quote_reserves / curve.virtual_token_reserves


def record(state, batch):
    seen = set()
    for e in batch["events"]:
        mint = e["mint"]
        if mint in seen:
            continue
        seen.add(mint)
        p = price_of(state.curves.get(mint))
        if p is None:
            continue
        hist = history.setdefault(mint, [])
        hist.append((state.slot, p))
        cutoff = state.slot - LOOKBACK_SLOTS
        while len(hist) > 2 and hist[0][0] < cutoff:
            hist.pop(0)


def momentum(mint, price):
    hist = history.get(mint) or []
    if len(hist) < 3:
        return None
    base = hist[0][1]
    if base <= 0:
        return None
    # Reject a coin already rolling over: price must sit near its window peak,
    # otherwise we would be buying someone else's exit.
    peak = max(p for _, p in hist)
    if price < peak * 0.92:
        return None
    return price / base


def on_batch(state, batch):
    global first_slot, entries_made
    if first_slot is None:
        first_slot = state.slot
    record(state, batch)
    caps = state.hello["caps"]
    tx = state.tx_fee_lamports()
    free = state.free_cash_lamports()
    orders = []

    # Reconcile pending buys that filled or vanished.
    still_pending = {
        p.order["mint"] for p in state.pending.values() if p.order["side"] == "buy"
    }
    for mint in sorted(pending_buys - still_pending):
        pending_buys.discard(mint)
        if mint not in state.positions:
            exited.add(mint)  # rejected/failed: do not chase it again

    # --- exits first -------------------------------------------------------
    for mint in sorted(state.positions):
        curve = state.curves.get(mint)
        price = price_of(curve)
        if price is None or (curve is not None and curve.complete):
            continue
        trade = open_trades.get(mint)
        if trade is None:
            trade = open_trades[mint] = {
                "entry_price": price, "peak": price, "slot": state.slot,
            }
        trade["peak"] = max(trade["peak"], price)
        ratio = price / trade["entry_price"]
        sell = (
            ratio >= TAKE_PROFIT
            or ratio <= STOP_LOSS
            or (trade["peak"] / trade["entry_price"] >= TRAIL_ARM
                and price <= trade["peak"] * TRAIL_GIVEBACK)
            or state.slot - trade["slot"] >= TIME_STOP_SLOTS
        )
        if sell and len(orders) < caps["max_orders_per_batch"]:
            orders.append({
                "side": "sell", "mint": mint,
                "token_amount": state.positions[mint].token_amount,
                "max_slippage_bps": SLIPPAGE_BPS,
            })
            exited.add(mint)
            open_trades.pop(mint, None)

    # --- entries -----------------------------------------------------------
    slots_free = caps["max_open_positions"] - state.committed_position_count()
    candidates = []
    for mint in sorted(history):
        if mint in exited or mint in state.positions or mint in pending_buys:
            continue
        curve = state.curves.get(mint)
        if curve is None or curve.complete:
            continue
        if not (MIN_RESERVE <= curve.real_quote_reserves <= MAX_RESERVE):
            continue
        price = price_of(curve)
        if price is None:
            continue
        mom = momentum(mint, price)
        # Guardrail needs >= 20 round trips: if the window is quiet and we are
        # behind pace, accept flat-to-slightly-up coins rather than sit out.
        behind_pace = (
            state.slot - first_slot > 15000 and entries_made < 20
        )
        mom_floor = 1.01 if behind_pace else MOMENTUM_MIN
        if mom is None or not (mom_floor <= mom <= MOMENTUM_MAX):
            continue
        candidates.append((mom, mint))
    candidates.sort(reverse=True)

    for mom, mint in candidates:
        if slots_free <= 0 or len(orders) >= caps["max_orders_per_batch"]:
            break
        cap = state.max_buy_lamports(mint)
        amount = min(cap, STAKE_CAP)
        if amount < STAKE_FLOOR or free < amount + tx:
            continue
        orders.append({
            "side": "buy", "mint": mint, "quote_lamports": amount,
            "max_slippage_bps": SLIPPAGE_BPS,
        })
        pending_buys.add(mint)
        entries_made += 1
        price = price_of(state.curves.get(mint))
        if price is not None:
            open_trades[mint] = {
                "entry_price": price, "peak": price, "slot": state.slot,
            }
        free -= amount + tx
        slots_free -= 1
    return orders


if __name__ == "__main__":
    makefun_bot.run(on_batch)
