"""AI vs Me Betting Duel Tracker & Scoreboard (per league)."""

import csv
import datetime
from pathlib import Path
from typing import Dict, List


STARTING_BANKROLL = 10000.0
DUEL_FIELDS = [
    "match_id",
    "date",
    "fixture",
    "home_odds",
    "away_odds",
    "ai_side",
    "ai_odds",
    "ai_stake",
    "ai_tier",
    "user_side",
    "user_odds",
    "user_stake",
    "actual_winner",
    "ai_status",
    "ai_pnl",
    "user_status",
    "user_pnl",
]


def _duel_csv_path(log_dir: Path) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / "ai_vs_me_duels.csv"


def _load_duels(log_dir: Path) -> List[Dict]:
    p = _duel_csv_path(log_dir)
    if not p.exists():
        return []
    with open(p, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _save_duels(log_dir: Path, rows: List[Dict]) -> None:
    p = _duel_csv_path(log_dir)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=DUEL_FIELDS)
        w.writeheader()
        w.writerows(rows)


def record_duel(
    log_dir: Path,
    match_id: str,
    fixture: str,
    home_odds: float,
    away_odds: float,
    ai_advice: Dict,
    user_side: str,  # "HOME", "AWAY", or "SKIP"
    user_stake: float,
) -> bool:
    rows = _load_duels(log_dir)
    for r in rows:
        if r["match_id"] == match_id:
            return False  # Already locked in

    ai_side = ai_advice.get("target_side", "NONE")
    if ai_side not in ("HOME", "AWAY"):
        ai_side = "SKIP"
        ai_odds = 0.0
        ai_stake = 0.0
    else:
        ai_odds = home_odds if ai_side == "HOME" else away_odds
        ai_stake = float(ai_advice.get("recommended_stake", 0.0))

    u_side = user_side.strip().upper()
    if u_side not in ("HOME", "AWAY"):
        u_side = "SKIP"
        u_odds = 0.0
        u_stake = 0.0
    else:
        u_odds = home_odds if u_side == "HOME" else away_odds
        u_stake = max(0.0, float(user_stake))

    rows.append({
        "match_id": match_id,
        "date": datetime.date.today().isoformat(),
        "fixture": fixture,
        "home_odds": f"{home_odds:.2f}",
        "away_odds": f"{away_odds:.2f}",
        "ai_side": ai_side,
        "ai_odds": f"{ai_odds:.2f}",
        "ai_stake": f"{ai_stake:.2f}",
        "ai_tier": ai_advice.get("tier", "SKIP"),
        "user_side": u_side,
        "user_odds": f"{u_odds:.2f}",
        "user_stake": f"{u_stake:.2f}",
        "actual_winner": "",
        "ai_status": "SKIP" if ai_side == "SKIP" else "PENDING",
        "ai_pnl": "0.00",
        "user_status": "SKIP" if u_side == "SKIP" else "PENDING",
        "user_pnl": "0.00",
    })
    _save_duels(log_dir, rows)
    return True


def _grade_side(pick_side: str, odds: float, stake: float, actual_side: str) -> tuple[str, float]:
    if pick_side not in ("HOME", "AWAY") or stake <= 0:
        return "SKIP", 0.0
    won = (pick_side == "HOME" and actual_side == "H") or (pick_side == "AWAY" and actual_side == "A")
    if won:
        return "WON", round(stake * (odds - 1.0), 2)
    return "LOST", round(-stake, 2)


def grade_duels(log_dir: Path, actual_winners: Dict[str, str]) -> int:
    rows = _load_duels(log_dir)
    if not rows:
        return 0
    graded = 0
    for r in rows:
        mid = r["match_id"]
        if mid not in actual_winners:
            continue
        if r["actual_winner"]:
            continue
        actual_side = actual_winners[mid]  # "H" or "A"
        r["actual_winner"] = "HOME" if actual_side == "H" else "AWAY"

        ai_st, ai_pnl = _grade_side(r["ai_side"], float(r["ai_odds"] or 0), float(r["ai_stake"] or 0), actual_side)
        u_st, u_pnl = _grade_side(r["user_side"], float(r["user_odds"] or 0), float(r["user_stake"] or 0), actual_side)
        r["ai_status"] = ai_st
        r["ai_pnl"] = f"{ai_pnl:.2f}"
        r["user_status"] = u_st
        r["user_pnl"] = f"{u_pnl:.2f}"
        graded += 1

    if graded > 0:
        _save_duels(log_dir, rows)
    return graded


def get_scoreboard(log_dir: Path, starting_bankroll: float = STARTING_BANKROLL) -> Dict:
    rows = _load_duels(log_dir)

    def _stats(prefix: str) -> Dict:
        won = sum(1 for r in rows if r[f"{prefix}_status"] == "WON")
        lost = sum(1 for r in rows if r[f"{prefix}_status"] == "LOST")
        skipped = sum(1 for r in rows if r[f"{prefix}_status"] == "SKIP")
        pending = sum(1 for r in rows if r[f"{prefix}_status"] == "PENDING")
        pnl = sum(float(r[f"{prefix}_pnl"] or 0) for r in rows if r[f"{prefix}_status"] in ("WON", "LOST"))
        staked = sum(float(r[f"{prefix}_stake"] or 0) for r in rows if r[f"{prefix}_status"] in ("WON", "LOST"))
        bets = won + lost
        win_pct = round((won / bets) * 100.0, 1) if bets > 0 else 0.0
        roi_pct = round((pnl / staked) * 100.0, 1) if staked > 0 else 0.0
        return {
            "won": won,
            "lost": lost,
            "skipped": skipped,
            "pending": pending,
            "bets": bets,
            "win_pct": win_pct,
            "pnl": round(pnl, 2),
            "roi_pct": roi_pct,
            "bankroll": round(starting_bankroll + pnl, 2),
        }

    ai_s = _stats("ai")
    u_s = _stats("user")
    if ai_s["pnl"] > u_s["pnl"]:
        leader = "AI LEADS"
    elif u_s["pnl"] > ai_s["pnl"]:
        leader = "YOU LEAD"
    else:
        leader = "TIED"

    return {
        "starting_bankroll": starting_bankroll,
        "leader": leader,
        "ai": ai_s,
        "user": u_s,
        "duels": list(reversed(rows[-20:])),
    }
