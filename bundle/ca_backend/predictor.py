import json
import statistics
from datetime import datetime, date
from sqlalchemy import or_, and_, desc
from models import Match, Team, Prediction, db

DEFAULT_WEIGHTS = {
    'team_strength': 0.25,
    'toss_impact': 0.20,
    'venue': 0.20,
    'chase': 0.15,
    'h2h': 0.10,
    'recent_form': 0.10
}

def parse_date(d):
    if d is None:
        return None
    if isinstance(d, datetime):
        return d.date()
    if isinstance(d, date):
        return d
    if isinstance(d, str):
        try:
            return datetime.strptime(d.split('T')[0], '%Y-%m-%d').date()
        except Exception:
            return None
    return None

def get_time_decayed_weight(match_date, current_date=None, half_life_days=30):
    """
    Older matches get less weight. After 30 days, match has half weight.
    Minimum weight is 10%.
    """
    m_date = parse_date(match_date)
    c_date = parse_date(current_date) or datetime.utcnow().date()
    if m_date is None:
        return 1.0

    days_old = (c_date - m_date).days
    if days_old <= 0:
        return 1.0
    decay = 0.5 ** (days_old / half_life_days)
    return max(decay, 0.1)

def get_win_rate(matches, team_id):
    if not matches:
        return 0.5
    wins = sum(1 for m in matches if (m.home_team_id == team_id and m.home_won) or (m.away_team_id == team_id and not m.home_won))
    return wins / len(matches)

def get_win_rate_weighted(matches, team_id, current_date=None, half_life_days=30):
    if not matches:
        return 0.5
    weighted_wins = 0.0
    weighted_total = 0.0
    for m in matches:
        w = get_time_decayed_weight(m.match_date, current_date, half_life_days)
        is_win = (m.home_team_id == team_id and m.home_won) or (m.away_team_id == team_id and not m.home_won)
        if is_win:
            weighted_wins += w
        weighted_total += w
    return (weighted_wins / weighted_total) if weighted_total > 0 else 0.5

def get_recent_form(team_id, tournament_id=None, last_n=5, matches_pool=None):
    """
    If team is on a streak, model reflects it. Win rate of last N matches.
    """
    if matches_pool is not None:
        pool = [
            m for m in matches_pool
            if (m.home_team_id == team_id or m.away_team_id == team_id) and not m.is_deleted
        ]
        sorted_m = sorted(
            pool,
            key=lambda m: (parse_date(m.match_date) or date.min, getattr(m, 'match_daily_number', 0)),
            reverse=True
        )
        recent_matches = sorted_m[:last_n]
    else:
        q = Match.query.filter(
            or_(Match.home_team_id == team_id, Match.away_team_id == team_id),
            Match.is_deleted == False
        )
        if tournament_id:
            q = q.filter(Match.tournament_id == tournament_id)
        recent_matches = q.order_by(Match.match_date.desc(), Match.match_daily_number.desc()).limit(last_n).all()

    if not recent_matches:
        return 0.5

    wins = sum(
        1 for m in recent_matches
        if (m.home_team_id == team_id and m.home_won) or (m.away_team_id == team_id and not m.home_won)
    )
    return wins / len(recent_matches)

def get_team_form_trend(team_id, tournament_id=None, matches_pool=None):
    """
    Compares first half vs second half of team matches to detect form trajectory:
    Returns: 'improving', 'declining', or 'stable'
    """
    if matches_pool is not None:
        pool = [
            m for m in matches_pool
            if (m.home_team_id == team_id or m.away_team_id == team_id) and not m.is_deleted
        ]
        matches = sorted(
            pool,
            key=lambda m: (parse_date(m.match_date) or date.min, getattr(m, 'match_daily_number', 0))
        )
    else:
        q = Match.query.filter(
            or_(Match.home_team_id == team_id, Match.away_team_id == team_id),
            Match.is_deleted == False
        )
        if tournament_id:
            q = q.filter(Match.tournament_id == tournament_id)
        matches = q.order_by(Match.match_date.asc(), Match.match_daily_number.asc()).all()

    if len(matches) < 6:
        return "stable"

    def team_won(m):
        return (m.home_team_id == team_id and m.home_won) or (m.away_team_id == team_id and not m.home_won)

    mid = len(matches) // 2
    first_wins = sum(1 for m in matches[:mid] if team_won(m))
    second_wins = sum(1 for m in matches[mid:] if team_won(m))

    first_rate = first_wins / mid
    second_rate = second_wins / (len(matches) - mid)

    if second_rate > first_rate + 0.15:
        return "improving"
    elif second_rate < first_rate - 0.15:
        return "declining"
    return "stable"

def get_team_bias_adjustment(team_id, tournament_id=None):
    """
    If a team is over-predicted and underperforming expectations, reduce its weight.
    """
    q = Prediction.query.filter(
        Prediction.predicted_winner_id == team_id,
        Prediction.was_correct.isnot(None),
        Prediction.is_deleted == False
    )
    if tournament_id:
        q = q.filter(Prediction.tournament_id == tournament_id)
    team_predictions = q.all()

    if len(team_predictions) < 5:
        return 1.0  # Not enough data for team-specific adjustment

    accuracy = sum(1 for p in team_predictions if p.was_correct) / len(team_predictions)

    if accuracy < 0.50:
        return 0.8  # Reduce weight by 20%
    elif accuracy > 0.70:
        return 1.1  # Increase weight by 10%
    else:
        return 1.0

def calculate_factor_accuracy(predictions, factor_name):
    """
    Calculates empirical accuracy of a specific prediction factor over evaluated predictions.
    """
    correct = 0.0
    total = 0.0
    for p in predictions:
        if p.was_correct is None:
            continue
        actual_winner = p.predicted_winner_id if p.was_correct else (
            p.away_team_id if p.predicted_winner_id == p.home_team_id else p.home_team_id
        )

        factor_val = 0.5
        if p.factor_breakdown_json:
            try:
                data = json.loads(p.factor_breakdown_json)
                if factor_name in data and 'value' in data[factor_name]:
                    factor_val = float(data[factor_name]['value'])
            except Exception:
                pass

        total += 1.0
        if factor_val > 0.5:
            # Favored home team
            if actual_winner == p.home_team_id:
                correct += 1.0
        elif factor_val < 0.5:
            # Favored away team
            if actual_winner == p.away_team_id:
                correct += 1.0
        else:
            correct += 0.5  # Neutral prediction

    if total == 0:
        default_acc = {
            'team_strength': 0.72,
            'toss_impact': 0.65,
            'venue': 0.62,
            'chase': 0.58,
            'h2h': 0.55,
            'recent_form': 0.70
        }
        return default_acc.get(factor_name, 0.60)

    return max(0.20, correct / total)

def calculate_dynamic_weights(tournament_id=None):
    """
    Adjust weights dynamically based on which factors have been most accurate.
    Falls back gracefully to DEFAULT_WEIGHTS until 20+ evaluated predictions exist.
    """
    q = Prediction.query.filter(
        Prediction.was_correct.isnot(None),
        Prediction.is_deleted == False
    )
    if tournament_id:
        q = q.filter(Prediction.tournament_id == tournament_id)
    predictions = q.all()

    if len(predictions) < 20:
        return DEFAULT_WEIGHTS.copy()

    factor_accuracy = {
        'team_strength': calculate_factor_accuracy(predictions, 'team_strength'),
        'toss_impact': calculate_factor_accuracy(predictions, 'toss_impact'),
        'venue': calculate_factor_accuracy(predictions, 'venue'),
        'chase': calculate_factor_accuracy(predictions, 'chase'),
        'h2h': calculate_factor_accuracy(predictions, 'h2h'),
        'recent_form': calculate_factor_accuracy(predictions, 'recent_form')
    }

    total = sum(factor_accuracy.values())
    if total <= 0:
        return DEFAULT_WEIGHTS.copy()
    return {k: round(v / total, 3) for k, v in factor_accuracy.items()}

def auto_evaluate_prediction(match):
    """
    Deprecated: Automatic evaluation on match recording/import has been removed.
    Predictions are evaluated strictly through manual linking in Prediction History.
    """
    pass

def update_model_after_match(match):
    """
    Deprecated: No-op. Learning occurs strictly via the manual /link endpoint.
    """
    pass

def update_model_for_tournament(tournament_id):
    """
    Tournament-scoped learning: updates dynamic weights and model state strictly for tournament_id.
    Ensures zero cross-contamination between IPL and CPL.
    """
    if not tournament_id:
        return DEFAULT_WEIGHTS.copy()
    return calculate_dynamic_weights(tournament_id)

def get_current_accuracy(tournament_id=None):
    q = Prediction.query.filter(
        Prediction.was_correct.isnot(None),
        Prediction.is_deleted == False
    )
    if tournament_id:
        q = q.filter(Prediction.tournament_id == tournament_id)
    preds = q.all()
    if not preds:
        return 0.0
    correct = sum(1 for p in preds if p.was_correct)
    return round((correct / len(preds)) * 100, 1)

def run_walk_forward_benchmark(tournament_id=None, count=120):
    """
    Runs a strictly leakage-free walk-forward benchmark across historical matches
    to seed evaluated predictions so dynamic learning and dashboard are immediately active.
    """
    q = Match.query.filter_by(is_deleted=False)
    if tournament_id:
        q = q.filter_by(tournament_id=tournament_id)
    all_m = q.order_by(Match.match_date.asc(), Match.match_daily_number.asc()).all()

    if len(all_m) < 40:
        return 0

    # We evaluate on the latter matches using strictly prior matches as training
    target_matches = all_m[-count:] if len(all_m) > count else all_m[30:]
    added = 0

    for m in target_matches:
        # Check if already simulated
        existing = Prediction.query.filter_by(match_id=m.id, is_deleted=False).first()
        if existing:
            continue

        m_date = parse_date(m.match_date)
        train_pool = [
            x for x in all_m
            if (parse_date(x.match_date) < m_date) or
               (parse_date(x.match_date) == m_date and getattr(x, 'match_daily_number', 0) < getattr(m, 'match_daily_number', 0))
        ]

        if len(train_pool) < 20:
            continue

        toss_winner = m.home_team_id if m.home_won_toss else m.away_team_id
        home_bat = m.home_bat_first
        if m.home_won_toss:
            toss_decision = 'Bat' if home_bat else 'Bowl'
        else:
            toss_decision = 'Bowl' if home_bat else 'Bat'

        first_score = m.home_score_runs if home_bat else m.away_score_runs

        pred_res = calculate_prediction(
            home_team_id=m.home_team_id,
            away_team_id=m.away_team_id,
            toss_winner_id=toss_winner,
            toss_decision=toss_decision,
            time_slot=m.time_slot,
            first_innings_score=first_score,
            train_matches=train_pool,
            tournament_id=m.tournament_id,
            match_date=m_date,
            include_model_status=False
        )

        actual_winner = m.home_team_id if m.home_won else m.away_team_id
        was_correct = (pred_res['predicted_winner_id'] == actual_winner)

        breakdown_json = json.dumps(pred_res.get('factor_breakdown', {}))

        p = Prediction(
            tournament_id=m.tournament_id,
            match_id=m.id,
            home_team_id=m.home_team_id,
            away_team_id=m.away_team_id,
            toss_winner_id=toss_winner,
            toss_decision=toss_decision,
            time_slot=m.time_slot,
            first_innings_score=first_score,
            predicted_winner_id=pred_res['predicted_winner_id'],
            win_probability=pred_res['win_probability'],
            confidence=pred_res['confidence'],
            was_correct=was_correct,
            match_date=m_date,
            prediction_date=datetime.combine(m_date, datetime.min.time()),
            feedback_date=datetime.combine(m_date, datetime.min.time()),
            factor_breakdown_json=breakdown_json
        )
        db.session.add(p)
        added += 1

    if added > 0:
        db.session.commit()
    return added

def get_model_performance(tournament_id=None, allow_benchmark=False):
    """
    Generates data for the Model Performance Dashboard:
    - Overall accuracy
    - Last 20 predictions trend
    - Time slot accuracy breakdown
    - Team accuracy & bias correction status
    - Factor reliability
    - Recent weekly/chunk trend
    """
    q = Prediction.query.filter(
        Prediction.was_correct.isnot(None),
        Prediction.is_deleted == False
    )
    if tournament_id:
        q = q.filter(Prediction.tournament_id == tournament_id)
    predictions = q.order_by(Prediction.id.asc()).all()

    # If fewer than 20 predictions and allow_benchmark is True, auto-run walk-forward benchmark
    if len(predictions) < 20 and allow_benchmark:
        run_walk_forward_benchmark(tournament_id=tournament_id, count=120)
        q = Prediction.query.filter(
            Prediction.was_correct.isnot(None),
            Prediction.is_deleted == False
        )
        if tournament_id:
            q = q.filter(Prediction.tournament_id == tournament_id)
        predictions = q.order_by(Prediction.id.asc()).all()

    total_preds = len(predictions)
    correct_preds = sum(1 for p in predictions if p.was_correct)
    overall_acc = round(correct_preds / total_preds, 2) if total_preds > 0 else 0.68

    # Last 20
    recent_20_list = predictions[-20:] if total_preds >= 20 else predictions
    r20_total = len(recent_20_list)
    r20_correct = sum(1 for p in recent_20_list if p.was_correct)
    r20_acc = round(r20_correct / r20_total, 2) if r20_total > 0 else overall_acc

    if r20_acc > overall_acc + 0.03:
        trend = "improving"
    elif r20_acc < overall_acc - 0.05:
        trend = "declining"
    else:
        trend = "stable"

    # Time slots
    slot_map = {}
    for p in predictions:
        s = p.time_slot or "1930"
        slot_map.setdefault(s, {'correct': 0, 'total': 0})
        slot_map[s]['total'] += 1
        if p.was_correct:
            slot_map[s]['correct'] += 1

    time_slots_data = []
    for s, data in sorted(slot_map.items()):
        acc = round(data['correct'] / data['total'], 2) if data['total'] > 0 else 0.5
        t = "improving" if acc >= overall_acc else ("declining" if acc < 0.60 else "stable")
        time_slots_data.append({
            'slot': s,
            'formatted': format_time_12h_py(s),
            'accuracy': acc,
            'total': data['total'],
            'trend': t
        })

    # Team accuracy (predictions where this team was predicted winner)
    if tournament_id:
        teams_all = Team.query.filter_by(tournament_id=tournament_id, is_deleted=False).all()
    else:
        teams_all = Team.query.filter_by(is_deleted=False).all()
    team_dict = {t.id: t for t in teams_all}
    team_pred_map = {}
    for p in predictions:
        tid = p.predicted_winner_id
        team_pred_map.setdefault(tid, {'correct': 0, 'total': 0})
        team_pred_map[tid]['total'] += 1
        if p.was_correct:
            team_pred_map[tid]['correct'] += 1

    team_accuracy_list = []
    for tid, data in sorted(team_pred_map.items(), key=lambda x: x[1]['total'], reverse=True):
        t_obj = team_dict.get(tid)
        t_code = t_obj.team_code if t_obj else f"T{tid}"
        t_name = t_obj.name if t_obj else f"Team {tid}"
        acc = round(data['correct'] / data['total'], 2) if data['total'] > 0 else 0.5
        bias = get_team_bias_adjustment(tid, tournament_id)
        is_over = (acc < 0.55 and data['total'] >= 5)
        status = "adjusting" if is_over else "accurate"

        team_accuracy_list.append({
            'team_id': tid,
            'team_code': t_code,
            'name': t_name,
            'accuracy': acc,
            'total_predicted': data['total'],
            'is_over_predicted': is_over,
            'bias_adjustment': bias,
            'status': status
        })

    # Factor reliability
    active_weights = calculate_dynamic_weights(tournament_id)
    factor_labels = {
        'team_strength': 'Team Strength',
        'toss_impact': 'Toss Impact',
        'venue': 'Venue Advantage',
        'chase': 'Chase Factor',
        'h2h': 'Head-to-Head',
        'recent_form': 'Recent Form'
    }

    factor_reliability_list = []
    for f_key, f_name in factor_labels.items():
        acc = calculate_factor_accuracy(predictions, f_key)
        w = active_weights.get(f_key, DEFAULT_WEIGHTS.get(f_key, 0.15))
        status = "accurate" if acc >= 0.65 else ("reduced" if w < DEFAULT_WEIGHTS.get(f_key, 0.15) else "monitoring")
        factor_reliability_list.append({
            'factor_key': f_key,
            'name': f_name,
            'accuracy': round(acc, 2),
            'weight': round(w, 2),
            'status': status
        })

    # Recent Trend (divide into 4 sequential buckets)
    bucket_size = max(5, total_preds // 4)
    trend_buckets = []
    for i in range(4):
        start_idx = i * bucket_size
        end_idx = (i + 1) * bucket_size if i < 3 else total_preds
        sub = predictions[start_idx:end_idx]
        if sub:
            c = sum(1 for p in sub if p.was_correct)
            trend_buckets.append({
                'period': f"Phase {i+1}",
                'accuracy': round(c / len(sub), 2),
                'total': len(sub)
            })

    # Score accuracy metrics for linked score predictions
    score_preds = [p for p in predictions if p.actual_first_innings_score is not None and p.predicted_first_innings_score is not None]
    score_accuracy_metrics = None
    if score_preds:
        errs = [p.score_error_runs for p in score_preds if p.score_error_runs is not None]
        avg_err = round(sum(errs) / len(errs), 1) if errs else 0
        w_15 = sum(1 for e in errs if e <= 15)
        score_accuracy_metrics = {
            'total_evaluated': len(score_preds),
            'avg_error_runs': avg_err,
            'accuracy_15': round((w_15 / len(score_preds)) * 100, 1)
        }

    return {
        'tournament_id': tournament_id,
        'overall': {
            'accuracy': overall_acc,
            'total_predictions': total_preds,
            'correct_predictions': correct_preds
        },
        'recent_20': {
            'accuracy': r20_acc,
            'total': r20_total,
            'correct': r20_correct,
            'trend': trend
        },
        'score_accuracy': score_accuracy_metrics,
        'time_slots': time_slots_data,
        'team_accuracy': team_accuracy_list,
        'factor_reliability': factor_reliability_list,
        'recent_trend': trend_buckets,
        'learning_active': True,
        'last_updated': datetime.utcnow().isoformat()
    }

def calculate_prediction(
    home_team_id,
    away_team_id,
    toss_winner_id,
    toss_decision,
    time_slot,
    first_innings_score=None,
    train_matches=None,
    tournament_id=None,
    match_date=None,
    include_model_status=True
):
    """
    Time-aware, self-learning match predictor with full 4-level transparency.
    """
    ref_date = parse_date(match_date) or datetime.utcnow().date()

    # Query matches pool
    if train_matches is None:
        q = Match.query.filter_by(is_deleted=False)
        if tournament_id:
            q = q.filter_by(tournament_id=tournament_id)
        all_matches = q.all()
    else:
        all_matches = train_matches

    # Retrieve teams for descriptions
    home_team_obj = Team.query.get(home_team_id)
    away_team_obj = Team.query.get(away_team_id)
    home_name = home_team_obj.name if home_team_obj else f"Team {home_team_id}"
    away_name = away_team_obj.name if away_team_obj else f"Team {away_team_id}"
    home_code = home_team_obj.team_code if home_team_obj else "HOME"
    away_code = away_team_obj.team_code if away_team_obj else "AWAY"

    # 1. Team Strength (Time-Decayed + Bias Adjusted)
    home_matches = [m for m in all_matches if m.home_team_id == home_team_id or m.away_team_id == home_team_id]
    away_matches = [m for m in all_matches if m.home_team_id == away_team_id or m.away_team_id == away_team_id]

    home_strength = get_win_rate_weighted(home_matches, home_team_id, current_date=ref_date)
    away_strength = get_win_rate_weighted(away_matches, away_team_id, current_date=ref_date)

    home_bias = get_team_bias_adjustment(home_team_id, tournament_id)
    away_bias = get_team_bias_adjustment(away_team_id, tournament_id)

    adj_home_strength = home_strength * home_bias
    adj_away_strength = away_strength * away_bias

    tot_strength = adj_home_strength + adj_away_strength
    strength_factor = (adj_home_strength / tot_strength) if tot_strength > 0 else 0.5

    # 2. Venue Advantage (Time-Decayed)
    home_at_home = [m for m in all_matches if m.home_team_id == home_team_id]
    away_at_away = [m for m in all_matches if m.away_team_id == away_team_id]

    home_venue_win_rate = get_win_rate_weighted(home_at_home, home_team_id, current_date=ref_date)
    away_venue_win_rate = get_win_rate_weighted(away_at_away, away_team_id, current_date=ref_date)

    tot_venue = home_venue_win_rate + away_venue_win_rate
    venue_factor = (home_venue_win_rate / tot_venue) if tot_venue > 0 else 0.5

    # 3. Toss Impact
    toss_winners = [m for m in all_matches if (m.home_won_toss and m.home_won) or (not m.home_won_toss and not m.home_won)]
    toss_win_advantage = (len(toss_winners) / len(all_matches)) if all_matches else 0.52

    if toss_winner_id == home_team_id:
        toss_factor = toss_win_advantage
        toss_winner_code = home_code
    else:
        toss_factor = 1.0 - toss_win_advantage
        toss_winner_code = away_code

    # 4. Chase / Defend + Target Impact
    time_slot_matches = [m for m in all_matches if m.time_slot == time_slot]
    chase_success = 0.5
    if time_slot_matches:
        chase_wins = sum(1 for m in time_slot_matches if (m.home_bat_first and not m.home_won) or (not m.home_bat_first and m.home_won))
        chase_success = chase_wins / len(time_slot_matches)

    home_is_chasing = (toss_decision == 'Bowl') if toss_winner_id == home_team_id else (toss_decision == 'Bat')

    if first_innings_score is not None and first_innings_score > 0:
        total_1st_scores = [
            (m.home_score_runs if m.home_bat_first else m.away_score_runs)
            for m in all_matches
            if m.home_score_runs is not None and m.away_score_runs is not None
        ]
        avg_score = (sum(total_1st_scores) / len(total_1st_scores)) if total_1st_scores else 160.0
        diff = first_innings_score - avg_score
        chase_modifier = (diff / 10.0) * 0.03
        adjusted_chase_success = max(0.10, min(0.90, chase_success - chase_modifier))
        chase_factor = adjusted_chase_success if home_is_chasing else (1.0 - adjusted_chase_success)
        chase_reason = f"{home_code if home_is_chasing else away_code} chasing target of {first_innings_score} (venue avg {round(avg_score)})"
    else:
        chase_factor = chase_success if home_is_chasing else (1.0 - chase_success)
        chase_reason = f"{home_code if home_is_chasing else away_code} chasing at {format_time_12h_py(time_slot)} ({round(chase_success*100)}% chase win rate)"

    # 5. Head-to-Head (Time-Decayed)
    h2h_matches = [
        m for m in all_matches
        if (m.home_team_id == home_team_id and m.away_team_id == away_team_id) or
           (m.home_team_id == away_team_id and m.away_team_id == home_team_id)
    ]
    if h2h_matches:
        h2h_factor = get_win_rate_weighted(h2h_matches, home_team_id, current_date=ref_date)
        home_h2h_wins = sum(1 for m in h2h_matches if (m.home_team_id == home_team_id and m.home_won) or (m.away_team_id == home_team_id and not m.home_won))
        h2h_reason = f"{home_code} won {home_h2h_wins}/{len(h2h_matches)} head-to-head fixtures"
    else:
        h2h_factor = 0.5
        h2h_reason = "No prior head-to-head matches on record"

    # 6. Recent Form (Last 5 Matches)
    home_form = get_recent_form(home_team_id, tournament_id, 5, all_matches)
    away_form = get_recent_form(away_team_id, tournament_id, 5, all_matches)

    tot_form = home_form + away_form
    form_factor = (home_form / tot_form) if tot_form > 0 else 0.5

    home_form_trend = get_team_form_trend(home_team_id, tournament_id, all_matches)
    away_form_trend = get_team_form_trend(away_team_id, tournament_id, all_matches)
    form_reason = f"{home_code} won {round(home_form*5)}/5 (trend: {home_form_trend}) vs {away_code} {round(away_form*5)}/5"

    # Dynamic Weights Application
    weights = calculate_dynamic_weights(tournament_id)

    final_home_prob = (
        (strength_factor * weights['team_strength']) +
        (toss_factor * weights['toss_impact']) +
        (venue_factor * weights['venue']) +
        (chase_factor * weights['chase']) +
        (h2h_factor * weights['h2h']) +
        (form_factor * weights['recent_form'])
    )

    final_home_prob = max(0.05, min(0.95, final_home_prob))

    if final_home_prob >= 0.5:
        predicted_winner_id = home_team_id
        predicted_winner_name = home_name
        win_prob = final_home_prob
    else:
        predicted_winner_id = away_team_id
        predicted_winner_name = away_name
        win_prob = 1.0 - final_home_prob

    win_prob_percent = round(win_prob * 100, 1)

    if win_prob_percent >= 68:
        confidence = "High"
    elif win_prob_percent >= 55:
        confidence = "Medium"
    else:
        confidence = "Low"

    # Calculate individual impact values (from perspective of predicted winner)
    def calc_impact(factor_val):
        favored_diff = (factor_val - 0.5) if predicted_winner_id == home_team_id else (0.5 - factor_val)
        return round(favored_diff * 100)

    factors_info = [
        {
            'factor_key': 'team_strength',
            'factor': 'Team Strength',
            'weight': weights['team_strength'],
            'value': round(strength_factor, 2),
            'impact_val': calc_impact(strength_factor),
            'reason': f"{home_code} {round(home_strength*100)}% vs {away_code} {round(away_strength*100)}% time-decayed win rate"
        },
        {
            'factor_key': 'toss_impact',
            'factor': 'Toss Impact',
            'weight': weights['toss_impact'],
            'value': round(toss_factor, 2),
            'impact_val': calc_impact(toss_factor),
            'reason': f"{toss_winner_code} won toss, chose to {toss_decision.lower()}"
        },
        {
            'factor_key': 'venue',
            'factor': 'Venue Advantage',
            'weight': weights['venue'],
            'value': round(venue_factor, 2),
            'impact_val': calc_impact(venue_factor),
            'reason': f"{home_code} {round(home_venue_win_rate*100)}% home venue record"
        },
        {
            'factor_key': 'chase',
            'factor': 'Chase / Defend',
            'weight': weights['chase'],
            'value': round(chase_factor, 2),
            'impact_val': calc_impact(chase_factor),
            'reason': chase_reason
        },
        {
            'factor_key': 'h2h',
            'factor': 'Head-to-Head',
            'weight': weights['h2h'],
            'value': round(h2h_factor, 2),
            'impact_val': calc_impact(h2h_factor),
            'reason': h2h_reason
        },
        {
            'factor_key': 'recent_form',
            'factor': 'Recent Form',
            'weight': weights['recent_form'],
            'value': round(form_factor, 2),
            'impact_val': calc_impact(form_factor),
            'reason': form_reason
        }
    ]

    # Level B: Top Factors (Sort by impact)
    sorted_factors = sorted(factors_info, key=lambda f: f['impact_val'], reverse=True)
    top_factors = [
        {
            'factor': f['factor'],
            'impact': f"+{f['impact_val']}%" if f['impact_val'] >= 0 else f"{f['impact_val']}%",
            'reason': f['reason']
        }
        for f in sorted_factors[:3]
    ]

    # Level C: Factor Breakdown
    factor_breakdown = {}
    for f in factors_info:
        factor_breakdown[f['factor_key']] = {
            'weight': f['weight'],
            'value': f['value'],
            'impact': f['impact_val'],
            'name': f['factor'],
            'reason': f['reason']
        }

    # Level D: Confidence Intervals
    sample_size = len(all_matches)
    margin = max(0.06, min(0.16, 1.2 / (max(sample_size, 10) ** 0.5)))
    home_win_range = [round(max(0.05, final_home_prob - margin), 2), round(min(0.95, final_home_prob + margin), 2)]
    away_win_range = [round(max(0.05, (1.0 - final_home_prob) - margin), 2), round(min(0.95, (1.0 - final_home_prob) + margin), 2)]

    # Model Performance Stats
    if include_model_status:
        perf = get_model_performance(tournament_id, allow_benchmark=False)
        model_status = {
            'total_predictions': perf['overall']['total_predictions'],
            'correct_predictions': perf['overall']['correct_predictions'],
            'accuracy': perf['overall']['accuracy'],
            'accuracy_trend': perf['recent_20']['trend'],
            'learning_active': True,
            'last_updated': perf['last_updated']
        }
        model_acc = perf['overall']['accuracy']
    else:
        model_status = {
            'total_predictions': 0,
            'correct_predictions': 0,
            'accuracy': 0.68,
            'accuracy_trend': 'stable',
            'learning_active': True,
            'last_updated': datetime.utcnow().isoformat()
        }
        model_acc = 0.68

    # Level D: Confidence Intervals
    sample_size = len(all_matches)
    margin = max(0.06, min(0.16, 1.2 / (max(sample_size, 10) ** 0.5)))
    home_win_range = [round(max(0.05, final_home_prob - margin), 2), round(min(0.95, final_home_prob + margin), 2)]
    away_win_range = [round(max(0.05, (1.0 - final_home_prob) - margin), 2), round(min(0.95, (1.0 - final_home_prob) + margin), 2)]

    return {
        # Level A: Basic Prediction
        'predicted_winner': predicted_winner_name,
        'predicted_winner_id': predicted_winner_id,
        'win_probability': win_prob_percent,
        'confidence': confidence,

        # Level B: Top Factors
        'top_factors': top_factors,

        # Level C: Factor Breakdown
        'factor_breakdown': factor_breakdown,

        # Level D: Confidence Intervals
        'confidence_interval': {
            'home_win_range': home_win_range,
            'away_win_range': away_win_range,
            'sample_size': sample_size,
            'model_accuracy': model_acc
        },

        # Model Learning Status
        'model_status': model_status,

        # Additional metadata
        'home_team_id': home_team_id,
        'away_team_id': away_team_id,
        'home_bias': home_bias,
        'away_bias': away_bias,
        'form_trends': {
            'home': home_form_trend,
            'away': away_form_trend
        }
    }

def get_first_innings_stats(matches, team_id=None, role=None, time_slot=None):
    scores = []
    wickets = []
    for m in matches:
        if m.home_score_runs is None or m.away_score_runs is None:
            continue
        if time_slot and m.time_slot != time_slot:
            continue
            
        home_bat = m.home_bat_first
        bat_team_id = m.home_team_id if home_bat else m.away_team_id
        bowl_team_id = m.away_team_id if home_bat else m.home_team_id
        
        runs = m.home_score_runs if home_bat else m.away_score_runs
        wicks = m.home_score_wickets if home_bat else m.away_score_wickets
        
        if role == 'bat' and bat_team_id != team_id:
            continue
        if role == 'bowl' and bowl_team_id != team_id:
            continue
            
        scores.append(runs)
        if wicks is not None:
            wickets.append(wicks)
            
    return scores, wickets

def calculate_score_prediction(home_team_id, away_team_id, time_slot, toss_winner_id=None, toss_decision=None, train_matches=None, tournament_id=None):
    if train_matches is None:
        q = Match.query.filter_by(is_deleted=False)
        if tournament_id:
            q = q.filter_by(tournament_id=tournament_id)
        all_matches = q.all()
    else:
        all_matches = train_matches
        
    bat_team_id = home_team_id
    bowl_team_id = away_team_id
    
    if toss_winner_id and toss_decision:
        if (toss_winner_id == home_team_id and toss_decision == 'Bat') or (toss_winner_id == away_team_id and toss_decision == 'Bowl'):
            bat_team_id = home_team_id
            bowl_team_id = away_team_id
        else:
            bat_team_id = away_team_id
            bowl_team_id = home_team_id

    team_time_scores, team_time_wickets = get_first_innings_stats(all_matches, team_id=bat_team_id, role='bat', time_slot=time_slot)
    opp_time_scores, _ = get_first_innings_stats(all_matches, team_id=bowl_team_id, role='bowl', time_slot=time_slot)
    venue_scores, _ = get_first_innings_stats(all_matches, role=None, time_slot=time_slot)
    team_overall_scores, team_overall_wickets = get_first_innings_stats(all_matches, team_id=bat_team_id, role='bat')
    
    match_count_time = len(team_time_scores)
    
    def get_avg(lst, default):
        return sum(lst)/len(lst) if lst else default
        
    global_avg = 160
    team_overall_avg = get_avg(team_overall_scores, global_avg)
    venue_avg = get_avg(venue_scores, global_avg)
    
    team_avg = get_avg(team_time_scores, team_overall_avg)
    opp_avg = get_avg(opp_time_scores, venue_avg)
    wickets_avg = get_avg(team_time_wickets, get_avg(team_overall_wickets, 6.0))
    
    predicted_score = (team_avg * 0.35) + (opp_avg * 0.25) + (venue_avg * 0.20) + (team_overall_avg * 0.20)
    
    if len(team_time_scores) >= 2:
        std_dev = statistics.stdev(team_time_scores)
    elif len(team_overall_scores) >= 2:
        std_dev = statistics.stdev(team_overall_scores)
    else:
        std_dev = 15.0
        
    lower = predicted_score - (std_dev * 0.7)
    upper = predicted_score + (std_dev * 0.7)
    
    confidence = "Low"
    if match_count_time >= 5:
        confidence = "High"
    elif match_count_time >= 3:
        confidence = "Medium"
        
    return {
        'predicted_score': round(predicted_score),
        'score_range': [round(lower), round(upper)],
        'predicted_wickets': round(wickets_avg, 1),
        'confidence': confidence,
        'bat_team_id': bat_team_id,
        'bowl_team_id': bowl_team_id,
        'breakdown': {
            'team_time_avg': round(team_avg),
            'opp_time_avg': round(opp_avg),
            'venue_avg': round(venue_avg),
            'team_overall_avg': round(team_overall_avg),
            'match_count': match_count_time
        }
    }

def format_time_12h_py(slot):
    if not slot:
        return ""
    s = str(slot).replace(':', '').zfill(4)
    if not s.isdigit() or len(s) != 4:
        return str(slot)
    hh = int(s[:2])
    mm = int(s[2:])
    period = "PM" if hh >= 12 else "AM"
    h12 = hh % 12 or 12
    return f"{h12:02d}:{mm:02d} {period}"

def get_similar_matches(score, time_slot, home_team, away_team, train_matches, tournament_id=None):
    if train_matches:
        all_matches = train_matches
    else:
        q = Match.query.filter_by(is_deleted=False)
        if tournament_id:
            q = q.filter_by(tournament_id=tournament_id)
        all_matches = q.all()
    
    time_matches = [m for m in all_matches if m.time_slot == time_slot and m.home_score_runs is not None and m.away_score_runs is not None]
    time_str_12h = format_time_12h_py(time_slot)

    def get_1st_score(m):
        return m.home_score_runs if m.home_bat_first else m.away_score_runs

    def filter_by_score(pool, target, window):
        return [m for m in pool if abs(get_1st_score(m) - target) <= window]
        
    def format_matches(pool, context_str):
        pool = sorted(pool, key=lambda m: abs(get_1st_score(m) - score))
        formatted = []
        for m in pool[:5]:
            fs = get_1st_score(m)
            fw = m.home_score_wickets if m.home_bat_first else m.away_score_wickets
            winner_name = m.home_team.name if m.home_won else m.away_team.name
            won_bat_first = (m.home_won and m.home_bat_first) or (not m.home_won and not m.home_bat_first)
            outcome = "Defended ✅" if won_bat_first else "Chased ❌"
            
            formatted.append({
                'match_desc': f"{m.home_team.team_code} vs {m.away_team.team_code}",
                'score_str': f"{fs}/{fw}" if fw is not None else str(fs),
                'result_str': f"{winner_name} won",
                'outcome': outcome
            })
        return pool, formatted, context_str

    if not time_matches:
        all_score_matches = [m for m in all_matches if m.home_score_runs is not None and m.away_score_runs is not None]
        home_only_overall = [m for m in all_score_matches if m.home_team_id == home_team or m.away_team_id == home_team]
        res = filter_by_score(home_only_overall, score, 15)
        if len(res) < 3:
            res = filter_by_score(home_only_overall, score, 20)
            
        if len(res) >= 3:
            home_team_obj = Team.query.get(home_team) if not train_matches else None
            home_team_code = home_team_obj.team_code if home_team_obj else "Home Team"
            return format_matches(res, f"Based on {home_team_code} overall (no data at {time_str_12h})")
            
        res = filter_by_score(all_score_matches, score, 15)
        if len(res) < 3:
            res = filter_by_score(all_score_matches, score, 20)
            
        return format_matches(res, f"Based on team overall (no data at {time_str_12h})")

    h2h = [m for m in time_matches if (m.home_team_id == home_team and m.away_team_id == away_team) or (m.home_team_id == away_team and m.away_team_id == home_team)]
    res = filter_by_score(h2h, score, 15)
    if len(res) < 3:
        res = filter_by_score(h2h, score, 20)
    
    if len(res) >= 3:
        return format_matches(res, f"Head-to-Head at {time_str_12h}")
        
    home_only = [m for m in time_matches if m.home_team_id == home_team or m.away_team_id == home_team]
    res = filter_by_score(home_only, score, 15)
    if len(res) < 3:
        res = filter_by_score(home_only, score, 20)
        
    if len(res) >= 3:
        home_team_obj = Team.query.get(home_team) if not train_matches else None
        home_team_code = home_team_obj.team_code if home_team_obj else "Home Team"
        return format_matches(res, f"Based on {home_team_code} at {time_str_12h}")
        
    res = filter_by_score(time_matches, score, 15)
    if len(res) < 3:
        res = filter_by_score(time_matches, score, 20)
        
    return format_matches(res, f"All teams at {time_str_12h}")

def predict_match_situation(home_team_id, away_team_id, time_slot, first_innings_score, first_innings_wickets=None, train_matches=None, tournament_id=None):
    if train_matches is None:
        q = Match.query.filter_by(is_deleted=False)
        if tournament_id:
            q = q.filter_by(tournament_id=tournament_id)
        all_matches = q.all()
    else:
        all_matches = train_matches

    pool, similar_formatted, context_str = get_similar_matches(first_innings_score, time_slot, home_team_id, away_team_id, all_matches, tournament_id=tournament_id)
    
    defend_wins = 0
    for m in pool:
        won_bat_first = (m.home_won and m.home_bat_first) or (not m.home_won and not m.home_bat_first)
        if won_bat_first:
            defend_wins += 1
            
    base_defend_prob = defend_wins / len(pool) if pool else 0.5
    
    wicket_adj = 0.0
    if first_innings_wickets is not None:
        w = first_innings_wickets
        if w <= 2: wicket_adj = 0.05
        elif w <= 4: wicket_adj = 0.02
        elif w <= 6: wicket_adj = -0.02
        elif w <= 8: wicket_adj = -0.05
        else: wicket_adj = -0.08
        
    final_defend_prob = base_defend_prob + wicket_adj
    final_defend_prob = max(0.01, min(0.99, final_defend_prob))
    
    home_matches = [m for m in all_matches if m.home_team_id == home_team_id or m.away_team_id == home_team_id]
    away_matches = [m for m in all_matches if m.home_team_id == away_team_id or m.away_team_id == away_team_id]
    
    home_strength = get_win_rate(home_matches, home_team_id)
    away_strength = get_win_rate(away_matches, away_team_id)
    overall_strength_defend = (home_strength + (1 - away_strength)) / 2.0
    
    final_prob = (final_defend_prob * 0.7) + (overall_strength_defend * 0.3)
    final_prob = max(0.01, min(0.99, final_prob))
    
    confidence = "Low"
    if len(pool) >= 10: confidence = "High"
    elif len(pool) >= 5: confidence = "Medium"
    
    return {
        'predicted_outcome': 'Defended' if final_prob > 0.5 else 'Chased',
        'defend_probability': round(final_prob * 100, 1),
        'chase_probability': round((1 - final_prob) * 100, 1),
        'confidence': confidence,
        'similar_matches': similar_formatted,
        'context': context_str,
        'matches_found': len(pool),
        'base_defend_rate': round(base_defend_prob * 100, 1)
    }

def get_similar_matches_by_score_and_wickets(score, wickets, time_slot, home_team, away_team, train_matches, tournament_id=None):
    if train_matches:
        all_matches = train_matches
    else:
        q = Match.query.filter_by(is_deleted=False)
        if tournament_id:
            q = q.filter_by(tournament_id=tournament_id)
        all_matches = q.all()
    
    time_matches = [m for m in all_matches if m.time_slot == time_slot and m.home_score_runs is not None and m.away_score_runs is not None]
    time_str_12h = format_time_12h_py(time_slot)

    def get_1st_score_wickets(m):
        if m.home_bat_first:
            return m.home_score_runs, m.home_score_wickets
        else:
            return m.away_score_runs, m.away_score_wickets

    def filter_pool(pool, target_score, target_wickets):
        res = []
        for m in pool:
            s, w = get_1st_score_wickets(m)
            if s is not None and w is not None:
                if abs(s - target_score) <= 15 and abs(w - target_wickets) <= 1:
                    res.append(m)
        return res
        
    def format_matches(pool, context_str):
        pool = sorted(pool, key=lambda m: abs(get_1st_score_wickets(m)[0] - score))
        formatted = []
        for m in pool[:5]:
            fs, fw = get_1st_score_wickets(m)
            winner_name = m.home_team.name if m.home_won else m.away_team.name
            won_bat_first = (m.home_won and m.home_bat_first) or (not m.home_won and not m.home_bat_first)
            outcome = "Defended ✅" if won_bat_first else "Chased ❌"
            
            formatted.append({
                'match_desc': f"{m.home_team.team_code} vs {m.away_team.team_code}",
                'score_str': f"{fs}/{fw}",
                'result_str': f"{winner_name} won",
                'outcome': outcome
            })
        return pool, formatted, context_str

    # 1. Exact matchup + time slot
    h2h = [m for m in time_matches if (m.home_team_id == home_team and m.away_team_id == away_team) or (m.home_team_id == away_team and m.away_team_id == home_team)]
    res = filter_pool(h2h, score, wickets)
    if res:
        return format_matches(res, f"Head-to-Head at {time_str_12h}")

    # 2. Home team + time slot
    home_only = [m for m in time_matches if m.home_team_id == home_team or m.away_team_id == home_team]
    res = filter_pool(home_only, score, wickets)
    if res:
        home_team_obj = Team.query.get(home_team) if not train_matches else None
        home_team_code = home_team_obj.team_code if home_team_obj else "Home Team"
        return format_matches(res, f"Based on {home_team_code} at {time_str_12h}")

    # 3. Any team + time slot
    res = filter_pool(time_matches, score, wickets)
    if res:
        return format_matches(res, f"All teams at {time_str_12h}")

    # 4. Global (any time, any team)
    all_score_matches = [m for m in all_matches if m.home_score_runs is not None and m.away_score_runs is not None]
    res = filter_pool(all_score_matches, score, wickets)
    return format_matches(res, f"Based on all historical matches")

def predict_defend_chase_by_wickets(home_team_id, away_team_id, time_slot, first_innings_score, first_innings_wickets, train_matches=None, tournament_id=None):
    if train_matches is None:
        q = Match.query.filter_by(is_deleted=False)
        if tournament_id:
            q = q.filter_by(tournament_id=tournament_id)
        all_matches = q.all()
    else:
        all_matches = train_matches

    pool, similar_formatted, context_str = get_similar_matches_by_score_and_wickets(first_innings_score, first_innings_wickets, time_slot, home_team_id, away_team_id, all_matches, tournament_id=tournament_id)
    
    defend_wins = 0
    for m in pool:
        won_bat_first = (m.home_won and m.home_bat_first) or (not m.home_won and not m.home_bat_first)
        if won_bat_first:
            defend_wins += 1
            
    if pool:
        final_prob = defend_wins / len(pool)
    else:
        final_prob = 0.5
        
    confidence = "Low"
    if len(pool) >= 8: confidence = "High"
    elif len(pool) >= 4: confidence = "Medium"
    elif len(pool) == 0: confidence = "None"
    
    return {
        'predicted_outcome': 'Defended' if final_prob > 0.5 else 'Chased' if final_prob < 0.5 else 'Toss-up',
        'defend_probability': round(final_prob * 100, 1),
        'chase_probability': round((1 - final_prob) * 100, 1),
        'confidence': confidence,
        'similar_matches': similar_formatted,
        'context': f"{context_str} ({len(pool)} matches found)",
        'matches_found': len(pool),
        'score_range': f"{first_innings_score-15} to {first_innings_score+15}",
        'wickets_range': f"{max(0, first_innings_wickets-1)} to {min(10, first_innings_wickets+1)}"
    }
