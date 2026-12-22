"""Markov Chain (1st & 2nd order) after-toss predictor."""

from collections import Counter
from typing import Dict, List, Tuple


def predict_markov(
    completed_matches: List,
    toss_winner_side: str,  # "HOME" or "AWAY"
    toss_decision: str,     # "BAT" or "BOWL"
    home_spec,
    away_spec,
) -> Dict:
    """
    1st-order + 2nd-order Markov Chain conditioned on the two valid post-toss outcomes.
    Uses Laplace smoothing (alpha=1.0) so small datasets remain stable.
    """
    valid_codes = {home_spec.wd_code, away_spec.wd_code}
    seq_codes = [m.wd_code for m in completed_matches if m.wd_code in (
        "H-D-TW", "H-C-TL", "A-C-TW", "A-D-TL", "A-D-TW", "A-C-TL", "H-C-TW", "H-D-TL"
    )]
    seq_sides = [
        ("H" if m.spec.match_winner == "HOME" else "A")
        for m in completed_matches
        if m.spec is not None
    ]

    if len(seq_codes) < 2:
        return {
            "prob_home": 0.5,
            "side": "T(H)",
            "tier": "L",
            "token": "T(H)-L-50.0",
            "detail": "Not enough completed matches for Markov Chain.",
        }

    # 1st-order transition on exact wd_code (smoothed)
    prev_code = seq_codes[-1]
    c_home_1 = 0
    c_away_1 = 0
    for i in range(len(seq_codes) - 1):
        if seq_codes[i] == prev_code:
            nxt = seq_codes[i + 1]
            if nxt == home_spec.wd_code:
                c_home_1 += 1
            elif nxt == away_spec.wd_code:
                c_away_1 += 1
    p_home_code = (c_home_1 + 1.0) / (c_home_1 + c_away_1 + 2.0)

    # 1st-order transition on side (H/A)
    prev_side = seq_sides[-1]
    sh_1 = sa_1 = 0
    for i in range(len(seq_sides) - 1):
        if seq_sides[i] == prev_side:
            if seq_sides[i + 1] == "H":
                sh_1 += 1
            else:
                sa_1 += 1
    p_home_side1 = (sh_1 + 1.0) / (sh_1 + sa_1 + 2.0)

    # 2nd-order transition on side (prev2, prev1) -> next
    p_home_side2 = 0.5
    sh_2 = sa_2 = 0
    if len(seq_sides) >= 3:
        prev2 = (seq_sides[-2], seq_sides[-1])
        for i in range(len(seq_sides) - 2):
            if (seq_sides[i], seq_sides[i + 1]) == prev2:
                if seq_sides[i + 2] == "H":
                    sh_2 += 1
                else:
                    sa_2 += 1
        p_home_side2 = (sh_2 + 1.0) / (sh_2 + sa_2 + 2.0)

    # Blend: 40% code-level 1st order + 35% side 1st order + 25% side 2nd order
    prob_home = 0.40 * p_home_code + 0.35 * p_home_side1 + 0.25 * p_home_side2
    win_prob = max(prob_home, 1.0 - prob_home) * 100.0
    side = "H" if prob_home >= 0.5 else "A"
    if abs(win_prob - 50.0) < 0.3:
        side_tok = f"T({side})"
    else:
        side_tok = side
    tier = "H" if win_prob >= 68.0 else ("M" if win_prob >= 55.0 else "L")

    return {
        "prob_home": round(prob_home, 4),
        "win_prob": round(win_prob, 1),
        "side": side_tok,
        "short": "H" if prob_home >= 0.5 else "A",
        "tier": tier,
        "token": f"{side_tok}-{tier}-{win_prob:.1f}",
        "detail": (
            f"Prev={prev_code}({prev_side}) | "
            f"Code1({c_home_1}H/{c_away_1}A) | "
            f"Side1({sh_1}H/{sa_1}A) | "
            f"Side2({sh_2}H/{sa_2}A)"
        ),
    }
