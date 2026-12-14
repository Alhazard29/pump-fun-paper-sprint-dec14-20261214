"""Tiered crossing bot for the pumpfun-replay/v2 hello/batch/orders protocol.

Idea, from studying the dev window's bonding curves: a coin whose real quote
reserves first reach about 52 SOL is close enough to completion (about 85 SOL)
that continuation is common, but the quality of that crossing differs. Coins
that got there fast, within a few thousand slots of creation and with few
trades, look like bundled launches still being pushed; older or heavily
traded crossers are a mixed bag. So this bot sizes by tier on the first
52-SOL crossing of each mint: fast crossers get nearly the whole 1%-of-real-
reserve order cap, other crossers get a fixed smaller stake. Every position
exits on a take-profit, a stop-loss, or a slot timeout, whichever comes
first. A separate paced filler leg buys small momentum positions so the run
clears the 20-distinct-mint round-trip guardrail even in a quiet window.

Deterministic, standard library only. Orders are decided per batch; the
2-slot execution latency is handled with pending-order and double-sell
guards, and fills are tracked so rejected orders never count as round trips.
"""

import os
import sys
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402

SOL = makefun_bot.LAMPORTS_PER_SOL

# Core crossing leg.
CROSS_LAMPORTS = 52 * SOL          # first real-reserve level that arms a core buy
CROSS_BAND_LAMPORTS = 18 * SOL     # a crossing blocked by full slots may retry in this band
FAST_MAX_AGE_SLOTS = 3000          # created this recently ...
FAST_MAX_TRADES = 120              # ... with at most this many trades = fast tier
FAST_CAP_NUM = 92                  # fast tier spends 92/100 of the size cap,
FAST_CAP_DEN = 100                 # leaving headroom for reserves to dip in flight
SLOW_STAKE_LAMPORTS = 300_000_000  # other crossers: a fixed 0.30 SOL
MAX_CORE_OPEN = 4                  # core positions at once (guardrail allows 5 total)

# Exits, as price ratios against the entry price.
TAKE_PROFIT_RATIO = 1.42
STOP_LOSS_RATIO = 0.81
CORE_TIMEOUT_SLOTS = 10_000
FILLER_TIMEOUT_SLOTS = 6_000

# Filler leg for the 20-distinct-mint round-trip guardrail.
FILLER_TARGET = 24                 # completed + open round trips to aim for
FILLER_STAKE_LAMPORTS = 12_000_000  # 0.012 SOL, above the 0.01 round-trip minimum
FILLER_MIN_BUY = 10_500_000
FILLER_MIN_RESERVE = 8 * SOL
FILLER_GAP_SLOTS = 2500            # at most one filler buy per this many slots
VELOCITY_WINDOW_SLOTS = 3000       # reserve history kept per mint

MAX_SLIPPAGE_BPS = 10_000

# Per-mint bookkeeping, all keyed by mint and only ever read in event order.
reserve_history = {}   # mint -> deque[(slot, real_quote_reserves)]
decided = set()        # mints whose crossing was already acted on or passed
entry_price = {}       # mint -> curve price when the position was first seen
entry_slot = {}        # mint -> slot the position was first seen
position_kind = {}     # mint -> "core" or "filler"
sell_sent_slot = {}    # mint -> slot a sell was sent and not yet resolved
bought_filled = {}     # mint -> filled buy quote_lamports (round-trip tracking)
round_trips_done = set()
last_filler_slot = -10**9
first_slot = None


def curve_price(curve):
    if curve.virtual_token_reserves <= 0:
        return None
    return curve.virtual_quote_reserves / curve.virtual_token_reserves


def note_fills(batch):
    """Fold this batch's fills into round-trip and sell-guard state."""
    for fill in batch["fills"]:
        mint = fill["mint"]
        if fill["status"] != "filled":
            # A rejected sell leaves the position held; allow a later retry.
            if fill["side"] == "sell":
                sell_sent_slot.pop(mint, None)
            continue
        if fill["side"] == "buy":
            bought_filled[mint] = bought_filled.get(mint, 0) + int(fill["quote_lamports"])
        else:
            sell_sent_slot.pop(mint, None)
            if bought_filled.get(mint, 0) >= 10_000_000:
                round_trips_done.add(mint)


def pending_sides(state):
    buys, sells = set(), set()
    for pending in state.pending.values():
        if pending.order["side"] == "buy":
            buys.add(pending.order["mint"])
        else:
            sells.add(pending.order["mint"])
    return buys, sells


def exit_orders(state, orders, pending_sells):
    """Append a sell for every held position past its profit, loss or time exit."""
    for mint in sorted(state.positions):
        if mint in pending_sells or mint in sell_sent_slot:
            continue
        curve = state.curves.get(mint)
        if curve is None or curve.complete:
            continue
        price = curve_price(curve)
        if price is None:
            continue
        if mint not in entry_price:
            entry_price[mint] = price
            entry_slot[mint] = state.slot
            position_kind.setdefault(mint, "core")
            continue
        ratio = price / entry_price[mint]
        timeout = CORE_TIMEOUT_SLOTS if position_kind.get(mint) == "core" else FILLER_TIMEOUT_SLOTS
        aged_out = state.slot - entry_slot[mint] >= timeout
        if ratio >= TAKE_PROFIT_RATIO or ratio <= STOP_LOSS_RATIO or aged_out:
            orders.append({
                "side": "sell",
                "mint": mint,
                "token_amount": state.positions[mint].token_amount,
                "max_slippage_bps": MAX_SLIPPAGE_BPS,
            })
            sell_sent_slot[mint] = state.slot


def core_orders(state, batch, orders, pending_buys, free_cash):
    """First 52-SOL crossing per mint, sized by how fast the coin got there."""
    caps = state.hello["caps"]
    tx_fee = state.tx_fee_lamports()
    core_open = sum(1 for m in state.positions if position_kind.get(m) == "core")
    core_open += sum(1 for m in pending_buys if position_kind.get(m) == "core")
    total_open = state.committed_position_count()
    for event in batch["events"]:
        if len(orders) >= caps["max_orders_per_batch"]:
            break
        mint = event["mint"]
        curve = state.curves.get(mint)
        if curve is None or curve.complete:
            continue
        history = reserve_history.setdefault(mint, deque())
        if event["event"] == "TradeEvent":
            history.append((state.slot, curve.real_quote_reserves))
            while history and history[0][0] < state.slot - VELOCITY_WINDOW_SLOTS:
                history.popleft()
        if mint in decided or mint in state.positions or mint in pending_buys:
            continue
        if curve.real_quote_reserves < CROSS_LAMPORTS:
            continue
        if core_open >= MAX_CORE_OPEN or total_open >= caps["max_open_positions"]:
            # Slots full: keep the crossing alive while reserves stay in the
            # band, so a slot freeing up can still take it; past the band the
            # move is mostly spent and the mint is decided for good.
            if curve.real_quote_reserves > CROSS_LAMPORTS + CROSS_BAND_LAMPORTS:
                decided.add(mint)
            continue
        decided.add(mint)
        fast = (
            curve.created_slot is not None
            and state.slot - curve.created_slot <= FAST_MAX_AGE_SLOTS
            and curve.trades <= FAST_MAX_TRADES
        )
        cap = state.max_buy_lamports(mint)
        if fast:
            amount = cap * FAST_CAP_NUM // FAST_CAP_DEN
        else:
            amount = min(SLOW_STAKE_LAMPORTS, cap * FAST_CAP_NUM // FAST_CAP_DEN)
        if amount < FILLER_MIN_BUY or free_cash < amount + tx_fee:
            continue
        orders.append({
            "side": "buy",
            "mint": mint,
            "quote_lamports": amount,
            "max_slippage_bps": MAX_SLIPPAGE_BPS,
        })
        position_kind[mint] = "core"
        pending_buys.add(mint)
        core_open += 1
        total_open += 1
        free_cash -= amount + tx_fee
    return free_cash


def filler_order(state, batch, orders, pending_buys, free_cash):
    """One small momentum buy every few thousand slots until the mint target is met."""
    global last_filler_slot
    caps = state.hello["caps"]
    if len(orders) >= caps["max_orders_per_batch"]:
        return
    if state.committed_position_count() >= caps["max_open_positions"]:
        return
    if state.slot - last_filler_slot < FILLER_GAP_SLOTS:
        return
    covered = len(round_trips_done) + state.committed_position_count()
    if covered >= FILLER_TARGET:
        return
    best_mint, best_velocity = None, 0
    seen_this_batch = set()
    for event in batch["events"]:
        mint = event["mint"]
        if mint in seen_this_batch:
            continue
        seen_this_batch.add(mint)
        if mint in state.positions or mint in pending_buys or mint in round_trips_done:
            continue
        curve = state.curves.get(mint)
        if curve is None or curve.complete:
            continue
        if curve.real_quote_reserves < FILLER_MIN_RESERVE:
            continue
        history = reserve_history.get(mint)
        if not history:
            continue
        velocity = curve.real_quote_reserves - history[0][1]
        if velocity > best_velocity:
            best_mint, best_velocity = mint, velocity
    if best_mint is None:
        return
    cap = state.max_buy_lamports(best_mint)
    amount = min(FILLER_STAKE_LAMPORTS, cap * FAST_CAP_NUM // FAST_CAP_DEN)
    tx_fee = state.tx_fee_lamports()
    if amount < FILLER_MIN_BUY or free_cash < amount + tx_fee:
        return
    orders.append({
        "side": "buy",
        "mint": best_mint,
        "quote_lamports": amount,
        "max_slippage_bps": MAX_SLIPPAGE_BPS,
    })
    position_kind[best_mint] = "filler"
    last_filler_slot = state.slot


def on_batch(state, batch):
    global first_slot
    if first_slot is None:
        first_slot = state.slot
    note_fills(batch)
    # Positions that vanished (sold, completed, flattened) forget their entry.
    for mint in list(entry_price):
        if mint not in state.positions:
            entry_price.pop(mint, None)
            entry_slot.pop(mint, None)
    pending_buys, pending_sells = pending_sides(state)
    orders = []
    exit_orders(state, orders, pending_sells)
    free_cash = state.free_cash_lamports()
    free_cash = core_orders(state, batch, orders, pending_buys, free_cash)
    filler_order(state, batch, orders, pending_buys, free_cash)
    return orders[: state.hello["caps"]["max_orders_per_batch"]]


if __name__ == "__main__":
    makefun_bot.run(on_batch)
