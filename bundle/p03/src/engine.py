"""Pattern analysis, Elo rating, twin-match finder, and prediction engine."""

from typing import Dict, List, Optional, Tuple

from src.models import (
    MatchRecord,
    OutcomeSpec,
    PredictionResult,
    get_possible_outcomes,
)


STARTING_ELO = 1500.0
ELO_K = 24.0


def compute_elo_ratings(matches: List[MatchRecord], teams: Optional[List[str]] = None) -> Dict[str, float]:
    """Compute sequential Elo ratings across all completed matches."""
    ratings: Dict[str, float] = {t: STARTING_ELO for t in (teams or [])}
    for m in matches:
        if not m.is_completed:
            continue
        h, a = m.home_team, m.away_team
        if h not in ratings:
            ratings[h] = STARTING_ELO
        if a not in ratings:
            ratings[a] = STARTING_ELO
        winner = m.winner_team
        if not winner:
            continue
        rh, ra = ratings[h], ratings[a]
        eh = 1.0 / (1.0 + 10.0 ** ((ra - rh) / 400.0))
        ea = 1.0 - eh
        sh = 1.0 if winner == h else 0.0
        sa = 1.0 - sh
        ratings[h] += ELO_K * (sh - eh)
        ratings[a] += ELO_K * (sa - ea)
    return ratings


def _elo_home_win_prob(ratings: Dict[str, float], home: str, away: str) -> float:
    rh = ratings.get(home, STARTING_ELO)
    ra = ratings.get(away, STARTING_ELO)
    return 1.0 / (1.0 + 10.0 ** ((ra - rh) / 400.0))


def _shrunk_rate(wins: int, total: int, prior: float = 0.5, strength: float = 3.0) -> float:
    """Bayesian-smoothed win rate so small samples don't hit 0% or 100% blindly."""
    return (wins + strength * prior) / (total + strength)


def predict_match(
    completed_matches: List[MatchRecord],
    seq_num: int,
    match_id: str,
    slot: str,
    home_team: str,
    away_team: str,
    time_str: str,
    toss_winner_side: str,  # "HOME" or "AWAY"
    toss_decision: str,     # "BAT" or "BOWL"
) -> PredictionResult:
    """
    Analyze historical patterns using the exact multi-layer methodology:
      1. Exact Identical Twins (same fixture + same time/slot + same toss winner & decision)
      2. Venue + Toss Twins (same home-away fixture, any slot, same toss winner & decision)
      3. Head-to-Head overall (both venues)
      4. Slot + Toss Decision distribution (all teams in same slot/time)
      5. Global Toss Decision distribution (all slots)
      6. Team Role Splits (Home in this bat/bowl role, Away in this bat/bowl role)
      7. Elo Rating + Recent Form
    """
    home_spec, away_spec = get_possible_outcomes(toss_winner_side, toss_decision)
    valid_codes = {home_spec.wd_code, away_spec.wd_code}
    fixture = f"{home_team}-{away_team}({time_str})"
    toss_winner_team = home_team if toss_winner_side.upper() == "HOME" else away_team

    all_teams = sorted({m.home_team for m in completed_matches} | {m.away_team for m in completed_matches} | {home_team, away_team})
    elo_ratings = compute_elo_ratings(completed_matches, all_teams)

    # 1. Exact Identical Twins: same home, same away, same time_str (or slot), same toss winner & decision
    exact_twins = [
        m for m in completed_matches
        if m.home_team == home_team
        and m.away_team == away_team
        and (m.time_str == time_str or m.slot == slot)
        and m.wd_code in valid_codes
    ]

    # 2. Venue + Toss Twins (same home-away regardless of slot)
    venue_toss_twins = [
        m for m in completed_matches
        if m.home_team == home_team
        and m.away_team == away_team
        and m.wd_code in valid_codes
    ]

    # 3. All H2H matches between home_team and away_team
    h2h_matches = [
        m for m in completed_matches
        if {m.home_team, m.away_team} == {home_team, away_team}
    ]

    # 4. Slot + Toss Decision matches (same slot or time_str, same toss winner side & decision)
    slot_toss_matches = [
        m for m in completed_matches
        if (m.slot == slot or m.time_str == time_str) and m.wd_code in valid_codes
    ]

    # 5. All matches across all slots with same toss winner side & decision
    all_toss_matches = [
        m for m in completed_matches
        if m.wd_code in valid_codes
    ]

    # 6. Team Role Splits
    # Home team in this exact role (e.g. Home batting first, or Home bowling/chasing)
    bat_first_side = home_spec.bat_first  # "HOME" or "AWAY"
    home_role_matches = [
        m for m in completed_matches
        if m.home_team == home_team
        and m.spec is not None
        and m.spec.bat_first == bat_first_side
    ]
    away_role_matches = [
        m for m in completed_matches
        if m.away_team == away_team
        and m.spec is not None
        and m.spec.bat_first == bat_first_side
    ]

    # Compute probabilities P(Home Wins) from each signal
    signals: Dict[str, Tuple[float, float, str]] = {}

    # Signal A: Exact Identical Twins (weight 0.28 if present)
    if exact_twins:
        hw = sum(1 for m in exact_twins if m.wd_code == home_spec.wd_code)
        p_twin = _shrunk_rate(hw, len(exact_twins), prior=0.5, strength=1.5)
        signals["exact_twins"] = (
            0.28,
            p_twin,
            f"Exact Twins ({len(exact_twins)}): {home_team} {hw}, {away_team} {len(exact_twins)-hw} -> {home_team} {p_twin*100:.1f}%",
        )
    elif venue_toss_twins:
        hw = sum(1 for m in venue_toss_twins if m.wd_code == home_spec.wd_code)
        p_vtwin = _shrunk_rate(hw, len(venue_toss_twins), prior=0.5, strength=2.0)
        signals["exact_twins"] = (
            0.20,
            p_vtwin,
            f"Venue+Toss Twins ({len(venue_toss_twins)}): {home_team} {hw}, {away_team} {len(venue_toss_twins)-hw} -> {home_team} {p_vtwin*100:.1f}%",
        )

    # Signal B: Overall H2H (weight 0.17)
    if h2h_matches:
        hw = sum(1 for m in h2h_matches if m.winner_team == home_team)
        p_h2h = _shrunk_rate(hw, len(h2h_matches), prior=0.5, strength=2.5)
        signals["h2h"] = (
            0.17,
            p_h2h,
            f"H2H ({len(h2h_matches)}): {home_team} {hw}, {away_team} {len(h2h_matches)-hw} -> {home_team} {p_h2h*100:.1f}%",
        )

    # Signal C: Slot + Toss Decision (weight 0.15)
    if slot_toss_matches:
        hw = sum(1 for m in slot_toss_matches if m.wd_code == home_spec.wd_code)
        p_slot = _shrunk_rate(hw, len(slot_toss_matches), prior=0.5, strength=4.0)
        signals["slot_toss"] = (
            0.15,
            p_slot,
            f"Slot {slot} ({time_str}) + Toss ({len(slot_toss_matches)}): {home_spec.wd_code} {hw}, {away_spec.wd_code} {len(slot_toss_matches)-hw} -> {home_team} {p_slot*100:.1f}%",
        )

    # Signal D: Team Role Splits (weight 0.15)
    if home_role_matches or away_role_matches:
        h_wins = sum(1 for m in home_role_matches if m.winner_team == home_team)
        a_wins = sum(1 for m in away_role_matches if m.winner_team == away_team)
        p_h_role = _shrunk_rate(h_wins, len(home_role_matches), prior=0.5, strength=3.0)
        p_a_role = _shrunk_rate(a_wins, len(away_role_matches), prior=0.5, strength=3.0)
        denom = p_h_role + p_a_role
        p_role = (p_h_role / denom) if denom > 0 else 0.5
        signals["role_splits"] = (
            0.15,
            p_role,
            f"Role Splits: {home_team} Home {h_wins}/{len(home_role_matches)}, {away_team} Away {a_wins}/{len(away_role_matches)} -> {home_team} {p_role*100:.1f}%",
        )

    # Signal E: Elo Rating (weight 0.20)
    p_elo = _elo_home_win_prob(elo_ratings, home_team, away_team)
    signals["elo"] = (
        0.20,
        p_elo,
        f"Elo: {home_team} {elo_ratings[home_team]:.1f} vs {away_team} {elo_ratings[away_team]:.1f} -> {home_team} {p_elo*100:.1f}%",
    )

    # Signal F: Recent 5-match Form (weight 0.05)
    h_recent = [m for m in completed_matches if home_team in (m.home_team, m.away_team)][-5:]
    a_recent = [m for m in completed_matches if away_team in (m.home_team, m.away_team)][-5:]
    if h_recent and a_recent:
        hw5 = sum(1 for m in h_recent if m.winner_team == home_team)
        aw5 = sum(1 for m in a_recent if m.winner_team == away_team)
        p_h5 = _shrunk_rate(hw5, len(h_recent), prior=0.5, strength=2.0)
        p_a5 = _shrunk_rate(aw5, len(a_recent), prior=0.5, strength=2.0)
        p_form = p_h5 / (p_h5 + p_a5)
        signals["recent_form"] = (
            0.05,
            p_form,
            f"Last 5 Form: {home_team} {hw5}/{len(h_recent)}, {away_team} {aw5}/{len(a_recent)} -> {home_team} {p_form*100:.1f}%",
        )

    total_w = sum(w for w, _, _ in signals.values())
    prob_home = sum(w * p for w, p, _ in signals.values()) / total_w if total_w > 0 else 0.5

    if prob_home >= 0.5:
        primary_spec = home_spec
        alternate_spec = away_spec
        primary_prob = prob_home
    else:
        primary_spec = away_spec
        alternate_spec = home_spec
        primary_prob = 1.0 - prob_home

    if primary_prob >= 0.63:
        confidence = "HIGH"
    elif primary_prob >= 0.55:
        confidence = "MEDIUM"
    else:
        confidence = "LOW"

    def _fmt_patterns(spec: OutcomeSpec) -> str:
        return (
            f"{seq_num:02d} {match_id}\t"
            f"{spec.col2}\t{spec.col3}\t{spec.col4}\t{spec.col5}\t{spec.col6}\t"
            f"{slot}\t{fixture}"
        )

    def _fmt_wd(spec: OutcomeSpec) -> str:
        return f"{seq_num:02d} {match_id}\t{fixture}\t{spec.wd_code}"

    # Build human-readable rationale bullets
    rationale: List[str] = []
    if exact_twins:
        pw = sum(1 for m in exact_twins if m.wd_code == primary_spec.wd_code)
        twins_str = ", ".join(f"#{m.seq_num} ({m.score} -> {m.wd_code})" for m in exact_twins[-4:])
        rationale.append(
            f"Exact Identical Twins ({pw}/{len(exact_twins)} match {primary_spec.wd_code}): {twins_str}"
        )
    elif venue_toss_twins:
        pw = sum(1 for m in venue_toss_twins if m.wd_code == primary_spec.wd_code)
        rationale.append(
            f"Venue + Toss Twins across slots: {pw}/{len(venue_toss_twins)} produced {primary_spec.wd_code}."
        )
    else:
        rationale.append("No exact identical twin in this fixture + toss setup; relying on slot, role & Elo.")

    if slot_toss_matches:
        pw = sum(1 for m in slot_toss_matches if m.wd_code == primary_spec.wd_code)
        pct = pw / len(slot_toss_matches) * 100.0
        rationale.append(
            f"Slot {slot} ({time_str}) Toss Trend: {primary_spec.wd_code} occurred in {pw}/{len(slot_toss_matches)} matches ({pct:.1f}%)."
        )

    if h2h_matches:
        pw_team = home_team if primary_spec.match_winner == "HOME" else away_team
        pw_h2h = sum(1 for m in h2h_matches if m.winner_team == pw_team)
        rationale.append(
            f"Head-to-Head Overall: {pw_team} has won {pw_h2h} of {len(h2h_matches)} meetings ({pw_h2h/len(h2h_matches)*100:.1f}%)."
        )

    h_w = sum(1 for m in home_role_matches if m.winner_team == home_team)
    a_w = sum(1 for m in away_role_matches if m.winner_team == away_team)
    role_desc = "Batting 1st" if bat_first_side == "HOME" else "Bowling/Chasing"
    away_role_desc = "Bowling/Chasing" if bat_first_side == "HOME" else "Batting 1st"
    rationale.append(
        f"Role Splits: {home_team} Home ({role_desc}) {h_w}/{len(home_role_matches)} | "
        f"{away_team} Away ({away_role_desc}) {a_w}/{len(away_role_matches)}."
    )
    rationale.append(
        f"Elo Ratings: {home_team} ({elo_ratings[home_team]:.1f}) vs {away_team} ({elo_ratings[away_team]:.1f})."
    )

    signal_breakdown = {k: (p, desc) for k, (_, p, desc) in signals.items()}

    return PredictionResult(
        seq_num=seq_num,
        match_id=match_id,
        slot=slot,
        fixture=fixture,
        home_team=home_team,
        away_team=away_team,
        time_str=time_str,
        toss_winner_team=toss_winner_team,
        toss_winner_side=toss_winner_side.upper(),
        toss_decision=toss_decision.upper(),
        primary_spec=primary_spec,
        alternate_spec=alternate_spec,
        primary_win_prob=primary_prob,
        confidence=confidence,
        primary_patterns_line=_fmt_patterns(primary_spec),
        primary_wd_line=_fmt_wd(primary_spec),
        alternate_patterns_line=_fmt_patterns(alternate_spec),
        alternate_wd_line=_fmt_wd(alternate_spec),
        exact_twins=exact_twins,
        venue_toss_twins=venue_toss_twins,
        h2h_matches=h2h_matches,
        slot_toss_matches=slot_toss_matches,
        all_toss_matches=all_toss_matches,
        home_role_matches=home_role_matches,
        away_role_matches=away_role_matches,
        elo_ratings=elo_ratings,
        rationale_bullets=rationale,
        signal_breakdown=signal_breakdown,
    )
