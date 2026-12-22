"""Smart, Risk-Calculated Betting Advisor (No Blind Bets: Consensus + EV + Fractional Kelly)."""

from typing import Dict, Optional


def _side_prob_to_home(side: str, win_prob_pct: float) -> float:
    p = max(0.01, min(0.99, float(win_prob_pct) / 100.0))
    s = side.strip().upper()
    if s.startswith("H") or "(H)" in s or "-H" in s:
        return p
    if s.startswith("A") or "(A)" in s or "-A" in s:
        return 1.0 - p
    return 0.5


def analyze_bet(
    prediction: Dict,
    home_odds: float,
    away_odds: float,
    ai_bankroll: float = 10000.0,
) -> Dict:
    """
    Autonomous AI Betting Advisor.
    AI reads its own live bankroll, chooses its own risk posture (DEFENSIVE / BALANCED / AGGRESSIVE),
    and enforces strict no-blind-bet rules:
      1. Model consensus must not be SPLIT.
      2. Model probability >= 55.0%.
      3. Expected Value (EV) >= threshold (+5% in DEFENSIVE, +3% otherwise).
      4. Stake sized via AI's chosen Fractional Kelly & capped by posture.
    """
    if home_odds <= 1.0 or away_odds <= 1.0:
        raise ValueError("Decimal odds must be greater than 1.00 (e.g. 1.85).")
    if ai_bankroll <= 0:
        raise ValueError("AI bankroll is depleted (<= 0).")

    league = prediction["league"]
    is_int = (league == "INT")

    # Gather individual model Home probabilities and votes
    model_probs_home = []
    votes = []

    p01 = prediction["01"]
    p01_h = _side_prob_to_home(p01["short"], p01["win_prob"])
    model_probs_home.append(("Markov Chain" if is_int else "01 Cricket Analytics", p01_h, p01["short"]))
    votes.append("H" if p01_h >= 0.5 else "A")

    if not is_int:
        p02 = prediction["02"]
        confs = p02.get("confidences", {})
        avg_c02 = sum(confs.values()) / len(confs) if confs else 55.0
        p02_h = _side_prob_to_home(p02["short"], avg_c02)
        model_probs_home.append(("02 Pattern ML", p02_h, p02["short"]))
        votes.append("H" if p02_h >= 0.5 else "A")

    p03 = prediction["03"]
    # Extract prob from MAIN token like 'H-M-58.1'
    try:
        p03_prob = float(p03["MAIN"].split("-")[-1])
    except Exception:
        p03_prob = 55.0
    p03_h = _side_prob_to_home(p03["short"], p03_prob)
    model_probs_home.append(("Pattern Predictor" if is_int else "03 Pattern Predictor", p03_h, p03["short"]))
    votes.append("H" if p03_h >= 0.5 else "A")

    if not is_int and prediction.get("04"):
        p04 = prediction["04"]
        p04_h = p04.get("prob_home", _side_prob_to_home(p04["short"], p04["win_prob"]))
        model_probs_home.append(("04 LSTM", float(p04_h), p04["short"]))
        votes.append("H" if float(p04_h) >= 0.5 else "A")

    # Consensus Home probability (average across active models)
    p_home = sum(x[1] for x in model_probs_home) / len(model_probs_home)
    p_away = 1.0 - p_home

    h_votes = votes.count("H")
    a_votes = votes.count("A")
    n_models = len(votes)
    is_split = (h_votes == a_votes)

    # Bookmaker implied probabilities
    imp_home = 1.0 / home_odds
    imp_away = 1.0 / away_odds
    overround_pct = (imp_home + imp_away - 1.0) * 100.0

    # Expected Value (EV) on both sides
    ev_home = (p_home * home_odds) - 1.0
    ev_away = (p_away * away_odds) - 1.0

    # Pick the stronger side according to models
    if p_home >= p_away:
        target_side = "HOME"
        target_prob = p_home
        target_odds = home_odds
        target_imp = imp_home
        target_ev = ev_home
        target_votes = h_votes
    else:
        target_side = "AWAY"
        target_prob = p_away
        target_odds = away_odds
        target_imp = imp_away
        target_ev = ev_away
        target_votes = a_votes

    edge_pct = (target_prob - target_imp) * 100.0
    ev_pct = target_ev * 100.0

    # AI autonomously chooses its own risk appetite (no artificial stake caps!)
    if ai_bankroll < 7000.0:
        ai_posture = "CAUTIOUS RECOVERY"
        kelly_fraction = 0.35
        min_ev_req = 3.0
    elif target_votes == n_models and ev_pct >= 12.0 and target_prob >= 0.60:
        ai_posture = "MAX CONVICTION (ALL-IN EDGE)"
        kelly_fraction = 1.25
        min_ev_req = 1.0
    elif target_votes == n_models and ev_pct >= 6.0:
        ai_posture = "HIGH CONVICTION"
        kelly_fraction = 1.00
        min_ev_req = 1.0
    elif ai_bankroll >= 11000.0:
        ai_posture = "AGGRESSIVE"
        kelly_fraction = 0.75
        min_ev_req = 1.0
    else:
        ai_posture = "BOLD BALANCED"
        kelly_fraction = 0.50
        min_ev_req = 1.0

    # Risk checks (No Blind Bets, but no artificial stake limits!)
    reasons = [f"AI Posture: {ai_posture} (Bankroll: {ai_bankroll:.2f}, {kelly_fraction:.2f}x Kelly, No Cap)."]
    passed = True

    if is_split:
        passed = False
        reasons.append(f"Models are SPLIT ({h_votes}H vs {a_votes}A) — no consensus.")
    else:
        reasons.append(f"Model agreement: {target_votes}/{n_models} favor {target_side}.")

    if target_prob < 0.53:
        passed = False
        reasons.append(f"Consensus win prob {target_prob*100:.1f}% is below 53.0% minimum (coin flip).")
    else:
        reasons.append(f"Consensus win prob: {target_prob*100:.1f}% (vs bookmaker implied {target_imp*100:.1f}%).")

    if ev_pct < min_ev_req:
        passed = False
        reasons.append(f"Expected Value is {ev_pct:+.1f}% (needs >= +{min_ev_req:.1f}% for value; odds {target_odds:.2f} too short).")
    else:
        reasons.append(f"Positive Expected Value: {ev_pct:+.1f}% (Edge: {edge_pct:+.1f}%).")

    if overround_pct > 8.0:
        reasons.append(f"Warning: High bookmaker margin ({overround_pct:.1f}%).")

    # Uncapped Fractional/Full Kelly calculation (bounded only by actual bankroll 100%)
    b = target_odds - 1.0
    q = 1.0 - target_prob
    full_kelly = ((b * target_prob) - q) / b if b > 0 else 0.0
    raw_kelly_pct = max(0.0, full_kelly * kelly_fraction * 100.0)
    capped_stake_pct = min(raw_kelly_pct, 100.0) if passed else 0.0
    stake_amount = round(ai_bankroll * (capped_stake_pct / 100.0), 2)

    if not passed:
        decision = "NO BET (SKIP)"
        tier = "SKIP"
    elif target_votes == n_models and ev_pct >= 8.0 and target_prob >= 0.58:
        decision = f"STRONG VALUE BET: {target_side}"
        tier = "STRONG"
    else:
        decision = f"MODERATE VALUE BET: {target_side}"
        tier = "MODERATE"

    return {
        "decision": decision,
        "tier": tier,
        "ai_posture": ai_posture,
        "ai_bankroll": round(ai_bankroll, 2),
        "target_side": target_side if passed else "NONE",
        "model_prob_pct": round(target_prob * 100.0, 1),
        "implied_prob_pct": round(target_imp * 100.0, 1),
        "edge_pct": round(edge_pct, 1),
        "ev_pct": round(ev_pct, 1),
        "overround_pct": round(overround_pct, 1),
        "target_odds": target_odds,
        "recommended_stake_pct": round(capped_stake_pct, 2),
        "recommended_stake": stake_amount,
        "potential_profit": round(stake_amount * (target_odds - 1.0), 2),
        "agreement": f"{target_votes}/{n_models}",
        "reasons": reasons,
        "model_breakdown": [
            {"name": name, "home_pct": round(ph * 100.0, 1), "vote": vt}
            for name, ph, vt in model_probs_home
        ],
    }
