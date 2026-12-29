"""Post-trade review for the experimental paper portfolio.

This module records evidence and testable hypotheses. It never changes live
strategy parameters or converts a losing trade into a fabricated signal.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone


def _number(value):
    try:
        result = float(value)
        return result if result == result and abs(result) != float("inf") else None
    except (TypeError, ValueError, OverflowError):
        return None


def review_closed_trades(state: dict) -> dict:
    """Attach one deterministic review to every closed trade not reviewed yet."""
    state.setdefault("learning_log", [])
    reviewed_ids = {
        str(item.get("trade_id")) for item in state["learning_log"]
        if isinstance(item, dict) and item.get("trade_id") is not None
    }
    for index, trade in enumerate(state.get("closed_trades", [])):
        if not isinstance(trade, dict):
            continue
        trade_id = str(trade.get("trade_id") or "|".join((
            str(trade.get("ticker", "")), str(trade.get("entry_date", "")),
            str(trade.get("exit_date", "")), str(trade.get("exit_reason", "")),
        )))
        if trade_id in reviewed_ids:
            continue
        pnl = _number(trade.get("pnl_pln"))
        ret = _number(trade.get("return_pct"))
        reason = str(trade.get("exit_reason") or "UNKNOWN").upper()
        setup = str(trade.get("strategy") or trade.get("setup") or "UNKNOWN")
        if pnl is None:
            lesson = "Brak poprawnego wyniku — transakcja wymaga kontroli danych."
            outcome = "UNCLASSIFIED"
        elif pnl < 0:
            outcome = "LOSS"
            if reason == "STOP":
                lesson = "Stop został uruchomiony. Sprawdź jakość wybicia/pullbacku, zmienność i poślizg; sam stop nie dowodzi błędu sygnału."
            elif reason == "SIGNAL_EXIT":
                lesson = "Wyjście sygnałowe zakończyło się stratą. Sprawdź opóźnienie sygnału i zmianę trendu."
            else:
                lesson = "Stratna transakcja. Sprawdź dane wejściowe, reżim rynku i wykonanie; przyczyna pozostaje hipotezą."
        elif pnl > 0:
            outcome = "WIN"
            lesson = "Zyskowna transakcja. Zachowaj warunki wejścia do porównania; pojedynczy zysk nie potwierdza przewagi."
        else:
            outcome = "BREAKEVEN"
            lesson = "Wynik bliski zeru po kosztach. Sprawdź, czy potencjał ruchu pokrywa koszty."
        review = {
            "trade_id": trade_id, "ticker": trade.get("ticker"),
            "market": trade.get("market"), "setup": setup,
            "outcome": outcome, "exit_reason": reason,
            "pnl_pln": round(pnl, 4) if pnl is not None else None,
            "return_pct": round(ret, 4) if ret is not None else None,
            "lesson": lesson, "reviewed_at": datetime.now(timezone.utc).isoformat(),
            "parameter_change": False,
        }
        trade["post_trade_review"] = review
        state["learning_log"].append(review)
        reviewed_ids.add(trade_id)
    state["learning_log"] = state["learning_log"][-1000:]
    return state


def learning_summary(state: dict) -> dict:
    """Return descriptive metrics; suppress setup conclusions below five closes."""
    trades = [t for t in state.get("closed_trades", [])
              if isinstance(t, dict) and _number(t.get("pnl_pln")) is not None]
    groups = defaultdict(list)
    for trade in trades:
        groups[str(trade.get("strategy") or trade.get("setup") or "UNKNOWN")].append(trade)
    by_setup = {}
    for setup, rows in sorted(groups.items()):
        values = [_number(row.get("pnl_pln")) for row in rows]
        wins = [value for value in values if value > 0]
        losses = [value for value in values if value < 0]
        by_setup[setup] = {
            "trades": len(rows),
            "win_rate_pct": round(100 * len(wins) / len(rows), 2),
            "net_pnl_pln": round(sum(values), 2),
            "average_win_pln": round(sum(wins) / len(wins), 2) if wins else None,
            "average_loss_pln": round(sum(losses) / len(losses), 2) if losses else None,
            "assessment": "DESCRIPTIVE_ONLY" if len(rows) < 5 else "ELIGIBLE_FOR_SHADOW_REVIEW",
        }
    pnl_values = [_number(t.get("pnl_pln")) for t in trades]
    return {
        "closed_trades": len(trades),
        "reviewed_trades": len(state.get("learning_log", [])),
        "net_pnl_pln": round(sum(pnl_values), 2),
        "by_setup": by_setup,
        "minimum_sample_for_shadow_review": 5,
        "automatic_parameter_changes": False,
    }
