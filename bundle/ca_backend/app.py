import os
import csv
import re
from datetime import datetime
from io import StringIO
from flask import Flask, request, jsonify, make_response
from flask_cors import CORS

from config import Config
from sqlalchemy import or_, and_
from models import db, Tournament, Team, Match, Prediction
from schemas import ma, TournamentSchema, TeamSchema, MatchSchema, PredictionSchema

def create_app():
    app = Flask(__name__)
    app.config.from_object(Config)

    CORS(app)
    db.init_app(app)
    ma.init_app(app)

    with app.app_context():
        # Auto-create tables on first run
        db.create_all()

        # Schemas
        team_schema = TeamSchema()
        teams_schema = TeamSchema(many=True)
        tournament_schema = TournamentSchema()
        tournaments_schema = TournamentSchema(many=True)
        match_schema = MatchSchema()
        matches_schema = MatchSchema(many=True)
        prediction_schema = PredictionSchema()
        predictions_schema = PredictionSchema(many=True)

        # ==========================================
        # DEBUG ENDPOINT
        # ==========================================
        @app.route('/api/debug/db-info', methods=['GET'])
        def debug_db_info():
            import sqlite3
            from config import DATABASE_PATH
            exists = os.path.exists(DATABASE_PATH)
            
            count = 0
            if exists:
                try:
                    conn = sqlite3.connect(DATABASE_PATH)
                    cursor = conn.cursor()
                    cursor.execute("SELECT COUNT(*) FROM matches WHERE is_deleted = 0")
                    count = cursor.fetchone()[0]
                    conn.close()
                except Exception as e:
                    count = f"Error: {e}"
            
            return jsonify({
                'db_path': os.path.abspath(DATABASE_PATH),
                'exists': exists,
                'match_count': count,
                'env_CRICKET_DB_PATH': os.environ.get('CRICKET_DB_PATH')
            })

        # ==========================================
        # TEAMS ENDPOINTS
        # ==========================================
        @app.route('/api/teams', methods=['GET'])
        def get_teams():
            query = Team.query.filter_by(is_deleted=False)
            tournament_id = request.args.get('tournament_id', type=int)
            if tournament_id:
                query = query.filter_by(tournament_id=tournament_id)
            teams = query.all()
            return jsonify(teams_schema.dump(teams))

        @app.route('/api/teams', methods=['POST'])
        def add_team():
            data = request.json
            new_team = Team(
                tournament_id=data.get('tournament_id'),
                team_code=data['team_code'],
                name=data['name'],
                home_venue=data.get('home_venue')
            )
            db.session.add(new_team)
            db.session.commit()
            return jsonify(team_schema.dump(new_team)), 201

        @app.route('/api/teams/<int:team_id>', methods=['GET'])
        def get_team(team_id):
            team = Team.query.get_or_404(team_id)
            if team.is_deleted:
                return jsonify({'message': 'Team deleted'}), 404
            return jsonify(team_schema.dump(team))

        # ==========================================
        # TOURNAMENTS ENDPOINTS
        # ==========================================
        @app.route('/api/tournaments', methods=['GET'])
        def get_tournaments():
            tournaments = Tournament.query.filter_by(is_deleted=False).all()
            return jsonify(tournaments_schema.dump(tournaments))

        @app.route('/api/tournaments', methods=['POST'])
        def add_tournament():
            data = request.json
            new_tournament = Tournament(
                name=data['name'],
                year=data['year']
            )
            db.session.add(new_tournament)
            db.session.commit()
            return jsonify(tournament_schema.dump(new_tournament)), 201

        @app.route('/api/tournaments/<int:id>', methods=['GET'])
        def get_tournament(id):
            t = Tournament.query.get_or_404(id)
            if t.is_deleted:
                return jsonify({'message': 'Deleted'}), 404
            return jsonify(tournament_schema.dump(t))

        # ==========================================
        # MATCHES ENDPOINTS
        # ==========================================
        @app.route('/api/matches', methods=['GET'])
        def get_matches():
            query = Match.query.filter_by(is_deleted=False)
            
            # Filters
            tournament_id = request.args.get('tournament_id')
            if tournament_id:
                query = query.filter_by(tournament_id=tournament_id)
                
            time_slot = request.args.get('time_slot')
            if time_slot:
                query = query.filter_by(time_slot=time_slot)
                
            team_id = request.args.get('team_id')
            if team_id:
                query = query.filter((Match.home_team_id == team_id) | (Match.away_team_id == team_id))

            matches = query.order_by(Match.match_date.desc(), Match.match_daily_number.desc()).all()
            return jsonify(matches_schema.dump(matches))

        @app.route('/api/matches', methods=['POST'])
        def add_match():
            data = request.json
            
            if 'win_margin' in data and data['win_margin'] is not None:
                if 'win_margin_type' not in data or data['win_margin_type'] not in ['runs', 'wickets']:
                    return jsonify({'message': 'win_margin_type must be runs or wickets if win_margin is provided'}), 400
            
            match_date = datetime.strptime(data['match_date'], '%Y-%m-%d').date() if isinstance(data['match_date'], str) else data['match_date']
            tournament_id = data.get('tournament_id', 1) or 1

            # Check if match already exists
            existing = Match.query.filter_by(
                match_date=match_date,
                match_daily_number=int(data['match_daily_number']),
                home_team_id=int(data['home_team_id']),
                away_team_id=int(data['away_team_id']),
                tournament_id=int(tournament_id),
                is_deleted=False
            ).first()

            if existing:
                home_code = existing.home_team.team_code if existing.home_team else str(existing.home_team_id)
                away_code = existing.away_team.team_code if existing.away_team else str(existing.away_team_id)
                return jsonify({
                    'error': 'Duplicate match',
                    'message': f'Match {match_date} #{data["match_daily_number"]} between {home_code} and {away_code} already exists',
                    'existing_match_id': existing.id,
                    'date': str(match_date),
                    'match_daily_number': existing.match_daily_number,
                    'home_team': home_code,
                    'away_team': away_code
                }), 409  # HTTP 409 Conflict
            
            new_match = Match(
                tournament_id=tournament_id,
                match_date=match_date,
                match_daily_number=data['match_daily_number'],
                time_slot=data['time_slot'],
                home_team_id=data['home_team_id'],
                away_team_id=data['away_team_id'],
                home_won=data['home_won'],
                home_bat_first=data['home_bat_first'],
                home_won_toss=data['home_won_toss'],
                win_margin=data.get('win_margin'),
                win_margin_type=data.get('win_margin_type'),
                home_score_runs=data.get('home_score_runs'),
                home_score_wickets=data.get('home_score_wickets'),
                home_score_overs=data.get('home_score_overs'),
                away_score_runs=data.get('away_score_runs'),
                away_score_wickets=data.get('away_score_wickets'),
                away_score_overs=data.get('away_score_overs')
            )
            db.session.add(new_match)
            db.session.commit()
            # Fetch again to get the SQLite generated columns
            db.session.refresh(new_match)

            return jsonify(match_schema.dump(new_match)), 201

        @app.route('/api/matches/check-duplicate', methods=['POST'])
        def check_duplicate():
            """Check if a match already exists before creating."""
            data = request.json or {}
            if not data.get('match_date') or not data.get('match_daily_number') or not data.get('home_team_id') or not data.get('away_team_id'):
                return jsonify({'exists': False, 'message': 'Incomplete data for duplicate check'})

            try:
                match_date = datetime.strptime(data['match_date'], '%Y-%m-%d').date() if isinstance(data['match_date'], str) else data['match_date']
            except Exception:
                return jsonify({'exists': False, 'message': 'Invalid date format'})

            tournament_id = data.get('tournament_id', 1) or 1

            existing = Match.query.filter_by(
                match_date=match_date,
                match_daily_number=int(data['match_daily_number']),
                home_team_id=int(data['home_team_id']),
                away_team_id=int(data['away_team_id']),
                tournament_id=int(tournament_id),
                is_deleted=False
            ).first()

            if existing:
                home_code = existing.home_team.team_code if existing.home_team else str(existing.home_team_id)
                away_code = existing.away_team.team_code if existing.away_team else str(existing.away_team_id)
                return jsonify({
                    'exists': True,
                    'duplicate_type': 'exact',
                    'error': 'Duplicate match',
                    'message': f'A match on {match_date} (#{existing.match_daily_number}) between {home_code} and {away_code} already exists',
                    'existing_match_id': existing.id,
                    'date': str(match_date),
                    'match_daily_number': existing.match_daily_number,
                    'home_team': home_code,
                    'away_team': away_code
                })

            # Secondary duplicate check by score
            if (data.get('home_score_runs') is not None and data.get('home_score_runs') != '' and
                data.get('away_score_runs') is not None and data.get('away_score_runs') != ''):
                try:
                    score_filters = {
                        'home_score_runs': int(data['home_score_runs']),
                        'away_score_runs': int(data['away_score_runs']),
                        'tournament_id': int(tournament_id),
                        'is_deleted': False
                    }
                    if data.get('home_score_wickets') is not None and data.get('home_score_wickets') != '':
                        score_filters['home_score_wickets'] = int(data['home_score_wickets'])
                    if data.get('away_score_wickets') is not None and data.get('away_score_wickets') != '':
                        score_filters['away_score_wickets'] = int(data['away_score_wickets'])

                    score_duplicate = Match.query.filter_by(**score_filters).first()
                    if score_duplicate:
                        s_home = score_duplicate.home_team.team_code if score_duplicate.home_team else str(score_duplicate.home_team_id)
                        s_away = score_duplicate.away_team.team_code if score_duplicate.away_team else str(score_duplicate.away_team_id)
                        return jsonify({
                            'exists': False,
                            'score_warning': True,
                            'duplicate_type': 'score',
                            'message': f'Existing match (ID #{score_duplicate.id}: {s_home} vs {s_away} on {score_duplicate.match_date}) has this exact scoreline.',
                            'existing_match_id': score_duplicate.id,
                            'date': str(score_duplicate.match_date),
                            'home_team': s_home,
                            'away_team': s_away
                        })
                except Exception:
                    pass

            return jsonify({'exists': False})

        @app.route('/api/matches/<int:id>', methods=['GET'])
        def get_match(id):
            m = Match.query.get_or_404(id)
            if m.is_deleted:
                return jsonify({'message': 'Deleted'}), 404
            return jsonify(match_schema.dump(m))

        @app.route('/api/matches/<int:id>', methods=['PUT'])
        def update_match(id):
            m = Match.query.get_or_404(id)
            data = request.json
            
            if 'match_date' in data:
                m.match_date = datetime.strptime(data['match_date'], '%Y-%m-%d').date()
            if 'match_daily_number' in data: m.match_daily_number = data['match_daily_number']
            if 'time_slot' in data: m.time_slot = data['time_slot']
            if 'home_team_id' in data: m.home_team_id = data['home_team_id']
            if 'away_team_id' in data: m.away_team_id = data['away_team_id']
            if 'home_won' in data: m.home_won = data['home_won']
            if 'home_bat_first' in data: m.home_bat_first = data['home_bat_first']
            if 'home_won_toss' in data: m.home_won_toss = data['home_won_toss']
            if 'tournament_id' in data: m.tournament_id = data['tournament_id']
            if 'win_margin' in data: m.win_margin = data['win_margin']
            if 'win_margin_type' in data: m.win_margin_type = data['win_margin_type']
            if 'home_score_runs' in data: m.home_score_runs = data['home_score_runs']
            if 'home_score_wickets' in data: m.home_score_wickets = data['home_score_wickets']
            if 'home_score_overs' in data: m.home_score_overs = data['home_score_overs']
            if 'away_score_runs' in data: m.away_score_runs = data['away_score_runs']
            if 'away_score_wickets' in data: m.away_score_wickets = data['away_score_wickets']
            if 'away_score_overs' in data: m.away_score_overs = data['away_score_overs']

            db.session.commit()
            db.session.refresh(m)
            return jsonify(match_schema.dump(m))

        @app.route('/api/matches/<int:id>', methods=['DELETE'])
        def delete_match(id):
            m = Match.query.get_or_404(id)
            m.is_deleted = True
            db.session.commit()
            return jsonify({'message': 'Match deleted successfully'})

        # ==========================================
        # STATISTICS ENDPOINTS
        # ==========================================
        @app.route('/api/stats/team/<int:team_id>', methods=['GET'])
        def get_team_stats(team_id):
            query = Match.query.filter(
                (Match.home_team_id == team_id) | (Match.away_team_id == team_id),
                Match.is_deleted == False
            )
            tournament_id = request.args.get('tournament_id', type=int)
            if tournament_id:
                query = query.filter(Match.tournament_id == tournament_id)
            matches = query.all()

            stats = {
                'total_matches': len(matches),
                'wins': 0, 'losses': 0,
                'home_wins': 0, 'home_losses': 0,
                'away_wins': 0, 'away_losses': 0,
                'defend_wins': 0, 'defend_matches': 0,
                'chase_wins': 0, 'chase_matches': 0,
                'toss_wins': 0, 'toss_win_match_wins': 0,
                'toss_losses': 0, 'toss_loss_match_wins': 0,
                'time_slots': {},
                'avg_win_margin_runs': 0, 'avg_win_margin_wickets': 0,
                'close_games': 0, 'dominant_wins': 0,
                'total_runs_wins': 0, 'total_wickets_wins': 0,
                'total_runs_scored_home': 0, 'home_innings': 0,
                'total_runs_scored_away': 0, 'away_innings': 0,
                'total_wickets_lost': 0, 'total_innings': 0,
                'highest_team_total': None,
                'lowest_team_total': None
            }

            for m in matches:
                is_home = (m.home_team_id == team_id)
                won = (m.home_won if is_home else not m.home_won)
                won_toss = (m.home_won_toss if is_home else not m.home_won_toss)
                batted_first = (m.home_bat_first if is_home else not m.home_bat_first)

                if won:
                    stats['wins'] += 1
                    if is_home: stats['home_wins'] += 1
                    else: stats['away_wins'] += 1
                    
                    if m.win_margin_type == 'runs' and m.win_margin:
                        stats['total_runs_wins'] += 1
                        stats['avg_win_margin_runs'] += m.win_margin
                        if m.win_margin > 50: stats['dominant_wins'] += 1
                    elif m.win_margin_type == 'wickets' and m.win_margin:
                        stats['total_wickets_wins'] += 1
                        stats['avg_win_margin_wickets'] += m.win_margin
                        if m.win_margin > 8: stats['dominant_wins'] += 1
                else:
                    stats['losses'] += 1
                    if is_home: stats['home_losses'] += 1
                    else: stats['away_losses'] += 1

                if m.win_margin:
                    if m.win_margin_type == 'runs' and m.win_margin < 10:
                        stats['close_games'] += 1
                    elif m.win_margin_type == 'wickets' and m.win_margin < 3:
                        stats['close_games'] += 1

                if batted_first:
                    stats['defend_matches'] += 1
                    if won: stats['defend_wins'] += 1
                else:
                    stats['chase_matches'] += 1
                    if won: stats['chase_wins'] += 1

                if won_toss:
                    stats['toss_wins'] += 1
                    if won: stats['toss_win_match_wins'] += 1
                else:
                    stats['toss_losses'] += 1
                    if won: stats['toss_loss_match_wins'] += 1

                ts = m.time_slot
                if ts not in stats['time_slots']:
                    stats['time_slots'][ts] = {'matches': 0, 'wins': 0}
                stats['time_slots'][ts]['matches'] += 1
                if won: stats['time_slots'][ts]['wins'] += 1

                runs_scored = m.home_score_runs if is_home else m.away_score_runs
                wickets_lost = m.home_score_wickets if is_home else m.away_score_wickets

                if runs_scored is not None:
                    if is_home:
                        stats['total_runs_scored_home'] += runs_scored
                        stats['home_innings'] += 1
                    else:
                        stats['total_runs_scored_away'] += runs_scored
                        stats['away_innings'] += 1
                        
                    stats['total_wickets_lost'] += wickets_lost if wickets_lost is not None else 0
                    stats['total_innings'] += 1
                    
                    if stats['highest_team_total'] is None or runs_scored > stats['highest_team_total']:
                        stats['highest_team_total'] = runs_scored
                    if stats['lowest_team_total'] is None or runs_scored < stats['lowest_team_total']:
                        stats['lowest_team_total'] = runs_scored

            # Calculate percentages safely
            def perc(part, total):
                return round((part / total * 100), 2) if total > 0 else 0

            stats['win_percent_defending'] = perc(stats['defend_wins'], stats['defend_matches'])
            stats['win_percent_chasing'] = perc(stats['chase_wins'], stats['chase_matches'])
            stats['win_percent_toss_win'] = perc(stats['toss_win_match_wins'], stats['toss_wins'])
            stats['win_percent_toss_loss'] = perc(stats['toss_loss_match_wins'], stats['toss_losses'])

            if stats['total_runs_wins'] > 0:
                stats['avg_win_margin_runs'] = round(stats['avg_win_margin_runs'] / stats['total_runs_wins'], 2)
            if stats['total_wickets_wins'] > 0:
                stats['avg_win_margin_wickets'] = round(stats['avg_win_margin_wickets'] / stats['total_wickets_wins'], 2)

            stats['avg_home_runs_scored'] = round(stats['total_runs_scored_home'] / stats['home_innings'], 2) if stats['home_innings'] > 0 else 0
            stats['avg_away_runs_scored'] = round(stats['total_runs_scored_away'] / stats['away_innings'], 2) if stats['away_innings'] > 0 else 0
            stats['avg_wickets_lost'] = round(stats['total_wickets_lost'] / stats['total_innings'], 2) if stats['total_innings'] > 0 else 0

            return jsonify(stats)

        @app.route('/api/stats/head-to-head', methods=['GET'])
        def get_h2h_stats():
            t1_id = request.args.get('team1_id', type=int)
            t2_id = request.args.get('team2_id', type=int)
            if not t1_id or not t2_id:
                return jsonify({'error': 'team1_id and team2_id required'}), 400

            query = Match.query.filter(
                ((Match.home_team_id == t1_id) & (Match.away_team_id == t2_id)) |
                ((Match.home_team_id == t2_id) & (Match.away_team_id == t1_id)),
                Match.is_deleted == False
            )
            tournament_id = request.args.get('tournament_id', type=int)
            if tournament_id:
                query = query.filter(Match.tournament_id == tournament_id)
            matches = query.all()

            stats = {
                'total_matches': len(matches),
                'team1_wins': 0,
                'team2_wins': 0,
                'team1_home_wins': 0,
                'team2_home_wins': 0,
            }

            for m in matches:
                if m.home_team_id == t1_id:
                    if m.home_won:
                        stats['team1_wins'] += 1
                        stats['team1_home_wins'] += 1
                    else:
                        stats['team2_wins'] += 1
                else:
                    if m.home_won:
                        stats['team2_wins'] += 1
                        stats['team2_home_wins'] += 1
                    else:
                        stats['team1_wins'] += 1

            return jsonify({
                'matches': matches_schema.dump(matches),
                'stats': stats
            })

        @app.route('/api/stats/overview', methods=['GET'])
        def get_overview():
            tournament_id = request.args.get('tournament_id', type=int)
            teams_query = Team.query.filter_by(is_deleted=False)
            matches_query = Match.query.filter_by(is_deleted=False)
            if tournament_id:
                teams_query = teams_query.filter_by(tournament_id=tournament_id)
                matches_query = matches_query.filter_by(tournament_id=tournament_id)
            teams = teams_query.all()
            matches = matches_query.all()
            
            # This is a simple overview; can be optimized with DB group_by queries
            overview = {
                'total_matches': len(matches),
                'toss_wins_match_wins': sum(1 for m in matches if m.home_won_toss == m.home_won),
                'defend_wins': sum(1 for m in matches if m.home_bat_first == m.home_won),
                'time_slots': {},
                'overall_avg_margin': 0,
                'most_common_margin_type': None,
                'largest_margin_runs': 0,
                'largest_margin_wickets': 0,
                'highest_score_tournament': None,
                'lowest_score_tournament': None,
                'average_runs_per_match': 0,
                'total_match_runs': 0,
                'matches_with_scores': 0
            }
            
            runs_count = 0
            wickets_count = 0
            total_margin_sum = 0
            matches_with_margin = 0
            
            for m in matches:
                ts = m.time_slot
                if ts not in overview['time_slots']:
                    overview['time_slots'][ts] = 0
                overview['time_slots'][ts] += 1
                
                if m.win_margin and m.win_margin_type:
                    matches_with_margin += 1
                    total_margin_sum += m.win_margin
                    
                    if m.win_margin_type == 'runs':
                        runs_count += 1
                        if m.win_margin > overview['largest_margin_runs']:
                            overview['largest_margin_runs'] = m.win_margin
                    elif m.win_margin_type == 'wickets':
                        wickets_count += 1
                        if m.win_margin > overview['largest_margin_wickets']:
                            overview['largest_margin_wickets'] = m.win_margin

                if m.home_score_runs is not None and m.away_score_runs is not None:
                    match_runs = m.home_score_runs + m.away_score_runs
                    overview['total_match_runs'] += match_runs
                    overview['matches_with_scores'] += 1
                    
                    max_score = max(m.home_score_runs, m.away_score_runs)
                    min_score = min(m.home_score_runs, m.away_score_runs)
                    
                    if overview['highest_score_tournament'] is None or max_score > overview['highest_score_tournament']:
                        overview['highest_score_tournament'] = max_score
                    if overview['lowest_score_tournament'] is None or min_score < overview['lowest_score_tournament']:
                        overview['lowest_score_tournament'] = min_score

            if matches_with_margin > 0:
                overview['overall_avg_margin'] = round(total_margin_sum / matches_with_margin, 2)
                if runs_count > wickets_count:
                    overview['most_common_margin_type'] = 'runs'
                elif wickets_count > runs_count:
                    overview['most_common_margin_type'] = 'wickets'
                else:
                    overview['most_common_margin_type'] = 'tie'
                
            if overview['matches_with_scores'] > 0:
                overview['average_runs_per_match'] = round(overview['total_match_runs'] / overview['matches_with_scores'], 2)
                
            return jsonify(overview)

        # ==========================================
        # PREDICTION ENDPOINTS
        # ==========================================
        @app.route('/api/predictions', methods=['GET'])
        def get_predictions():
            query = Prediction.query.filter_by(is_deleted=False)
            tournament_id = request.args.get('tournament_id', type=int)
            if tournament_id:
                query = query.filter_by(tournament_id=tournament_id)
            pred_type = request.args.get('prediction_type')
            if pred_type and pred_type != 'all':
                query = query.filter_by(prediction_type=pred_type)
            status = request.args.get('status')
            if status == 'pending':
                query = query.filter(Prediction.match_id == None, Prediction.was_correct == None)
            elif status == 'linked':
                query = query.filter(or_(Prediction.match_id != None, Prediction.was_correct != None))

            preds = query.order_by(Prediction.created_at.desc(), Prediction.id.desc()).all()
            return jsonify(predictions_schema.dump(preds))

        @app.route('/api/predict', methods=['POST'])
        def predict_match():
            data = request.json or {}
            home_team_id = int(data['home_team_id'])
            away_team_id = int(data['away_team_id'])
            toss_winner_id = int(data['toss_winner_id']) if data.get('toss_winner_id') else home_team_id
            toss_decision = data.get('toss_decision', 'Bat')
            time_slot = str(data.get('time_slot', '1930'))
            first_innings_score = int(data['first_innings_score']) if data.get('first_innings_score') else None
            tournament_id = int(data['tournament_id']) if data.get('tournament_id') else None
            match_date = data.get('match_date')

            from predictor import calculate_prediction, parse_date
            import json

            res = calculate_prediction(
                home_team_id=home_team_id,
                away_team_id=away_team_id,
                toss_winner_id=toss_winner_id,
                toss_decision=toss_decision,
                time_slot=time_slot,
                first_innings_score=first_innings_score,
                tournament_id=tournament_id,
                match_date=match_date
            )
            
            p_date = parse_date(match_date) or datetime.utcnow().date()
            breakdown_json = json.dumps(res.get('factor_breakdown', {}))

            new_pred = Prediction(
                tournament_id=tournament_id,
                home_team_id=home_team_id,
                away_team_id=away_team_id,
                prediction_type='winner',
                toss_winner_id=toss_winner_id,
                toss_decision=toss_decision,
                time_slot=time_slot,
                first_innings_score=first_innings_score,
                predicted_winner_id=res['predicted_winner_id'],
                win_probability=res['win_probability'],
                confidence=res['confidence'],
                prediction_date=datetime.utcnow(),
                match_date=p_date,
                factor_breakdown_json=breakdown_json
            )
            db.session.add(new_pred)
            db.session.commit()
            
            # Full transparency response
            out = dict(res)
            out['id'] = new_pred.id
            out['prediction_id'] = new_pred.id
            out['match_id'] = new_pred.match_id
            out['was_correct'] = new_pred.was_correct
            out['created_at'] = new_pred.created_at.isoformat() if new_pred.created_at else datetime.utcnow().isoformat()
            pred_team = Team.query.get(res['predicted_winner_id'])
            out['predicted_winner'] = {
                'id': pred_team.id if pred_team else res['predicted_winner_id'],
                'name': pred_team.name if pred_team else res['predicted_winner'],
                'team_code': pred_team.team_code if pred_team else ''
            }
            out['predicted_winner_name'] = res['predicted_winner']

            return jsonify(out), 201

        @app.route('/api/predictions/<int:prediction_id>/link', methods=['POST'])
        def link_prediction(prediction_id):
            """
            Manually link a prediction to an actual match record.
            Evaluates accuracy and triggers tournament-specific learning.
            """
            data = request.json or {}
            match_id = data.get('match_id')
            if not match_id:
                return jsonify({'error': 'match_id is required'}), 400

            prediction = Prediction.query.get_or_404(prediction_id)
            match = Match.query.get_or_404(match_id)

            # Verify tournament matches if both set
            if prediction.tournament_id and match.tournament_id and prediction.tournament_id != match.tournament_id:
                return jsonify({'error': 'Tournament mismatch'}), 400

            prediction.match_id = match.id
            if not prediction.tournament_id and match.tournament_id:
                prediction.tournament_id = match.tournament_id

            # 1. Winner Accuracy
            if prediction.predicted_winner_id:
                actual_winner_id = match.home_team_id if match.home_won else match.away_team_id
                prediction.was_correct = (prediction.predicted_winner_id == actual_winner_id)
                actual_team = Team.query.get(actual_winner_id)
                prediction.actual_outcome = actual_team.team_code if actual_team else str(actual_winner_id)

            # 2. Score Accuracy (if applicable)
            if prediction.predicted_first_innings_score is not None:
                actual_score = match.home_score_runs if match.home_bat_first else match.away_score_runs
                actual_wickets = match.home_score_wickets if match.home_bat_first else match.away_score_wickets

                prediction.actual_first_innings_score = actual_score
                prediction.actual_first_innings_wickets = actual_wickets
                if actual_score is not None:
                    prediction.score_error_runs = abs(prediction.predicted_first_innings_score - actual_score)
                    if prediction.predicted_winner_id is None and prediction.predicted_outcome is None:
                        prediction.was_correct = (prediction.score_error_runs <= 15)
                if actual_wickets is not None and prediction.predicted_first_innings_wickets is not None:
                    prediction.score_error_wickets = round(abs(prediction.predicted_first_innings_wickets - actual_wickets), 1)

            # 3. Situation / Wickets Outcome (if applicable)
            if prediction.predicted_outcome is not None:
                won_bat_first = (match.home_won and match.home_bat_first) or (not match.home_won and not match.home_bat_first)
                actual_outcome = 'Defended' if won_bat_first else 'Chased'
                prediction.actual_outcome = actual_outcome
                if prediction.predicted_winner_id is None:
                    prediction.was_correct = (prediction.predicted_outcome == actual_outcome)

            prediction.feedback_date = datetime.utcnow()
            db.session.commit()

            # Trigger learning for this tournament ONLY
            from predictor import update_model_for_tournament
            t_id = match.tournament_id or prediction.tournament_id or 1
            update_model_for_tournament(t_id)

            return jsonify({
                'message': 'Prediction linked and evaluated',
                'prediction_id': prediction.id,
                'match_id': match.id,
                'was_correct': prediction.was_correct,
                'score_error_runs': prediction.score_error_runs,
                'score_error_wickets': prediction.score_error_wickets,
                'actual_outcome': prediction.actual_outcome
            }), 200

        @app.route('/api/predictions/<int:prediction_id>/candidates', methods=['GET'])
        def get_prediction_candidates(prediction_id):
            """
            Returns candidate matches from same tournament to link with this prediction.
            """
            prediction = Prediction.query.get_or_404(prediction_id)
            t_id = prediction.tournament_id
            
            query = Match.query.filter_by(is_deleted=False)
            if t_id:
                query = query.filter_by(tournament_id=t_id)

            # Candidates matching same teams
            h_id = prediction.home_team_id
            a_id = prediction.away_team_id
            query = query.filter(
                or_(
                    and_(Match.home_team_id == h_id, Match.away_team_id == a_id),
                    and_(Match.home_team_id == a_id, Match.away_team_id == h_id)
                )
            )

            candidates = query.order_by(Match.match_date.desc(), Match.match_daily_number.desc()).all()
            
            # If no matches found between exact teams, provide recent matches in tournament
            if not candidates and t_id:
                candidates = Match.query.filter_by(tournament_id=t_id, is_deleted=False).order_by(Match.match_date.desc()).limit(15).all()

            return jsonify(matches_schema.dump(candidates)), 200

        @app.route('/api/predictions/<int:prediction_id>/feedback', methods=['POST'])
        def submit_prediction_feedback(prediction_id):
            """
            User can confirm if prediction was correct (for matches not in DB or manual override).
            """
            data = request.json or {}
            prediction = Prediction.query.get_or_404(prediction_id)

            if 'actual_winner_id' in data:
                actual_winner_id = int(data['actual_winner_id'])
                prediction.was_correct = (prediction.predicted_winner_id == actual_winner_id)
            elif 'was_correct' in data:
                prediction.was_correct = bool(data['was_correct'])

            prediction.feedback_date = datetime.utcnow()
            db.session.commit()

            from predictor import get_current_accuracy
            return jsonify({
                'message': 'Feedback recorded',
                'prediction_id': prediction.id,
                'was_correct': prediction.was_correct,
                'model_updated': True,
                'current_accuracy': get_current_accuracy(prediction.tournament_id)
            }), 200

        @app.route('/api/model/performance', methods=['GET'])
        def get_model_performance_route():
            tournament_id = request.args.get('tournament_id', type=int)
            from predictor import get_model_performance
            perf = get_model_performance(tournament_id)
            return jsonify(perf), 200

        @app.route('/api/model/benchmark', methods=['POST'])
        def run_model_benchmark_route():
            data = request.json or {}
            tournament_id = data.get('tournament_id')
            count = data.get('count', 120)
            from predictor import run_walk_forward_benchmark, get_model_performance
            added = run_walk_forward_benchmark(tournament_id, count=count)
            perf = get_model_performance(tournament_id)
            return jsonify({
                'message': f'Benchmarked {added} historical matches with zero data leakage',
                'added_predictions': added,
                'performance': perf
            }), 200

        @app.route('/api/predictions/evaluate', methods=['POST'])
        def evaluate_predictions():
            all_matches = Match.query.filter_by(is_deleted=False).order_by(Match.match_date).all()
            if not all_matches:
                return jsonify({"error": "No matches available"}), 400
                
            split_idx = int(len(all_matches) * 0.8)
            train_matches = all_matches[:split_idx]
            test_matches = all_matches[split_idx:]
            
            from predictor import calculate_prediction
            
            correct = 0
            total = len(test_matches)
            
            for m in test_matches:
                toss_winner = m.home_team_id if m.home_won_toss else m.away_team_id
                
                home_bat = m.home_bat_first
                if m.home_won_toss:
                    toss_decision = 'Bat' if home_bat else 'Bowl'
                else:
                    toss_decision = 'Bowl' if home_bat else 'Bat'
                
                res = calculate_prediction(
                    m.home_team_id, m.away_team_id, toss_winner, toss_decision, m.time_slot, None, train_matches
                )
                
                actual_winner = m.home_team_id if m.home_won else m.away_team_id
                if res['predicted_winner_id'] == actual_winner:
                    correct += 1
            
            accuracy = (correct / total) * 100 if total > 0 else 0
            return jsonify({
                "train_size": len(train_matches),
                "test_size": total,
                "correct_predictions": correct,
                "accuracy_percent": round(accuracy, 2)
            })

        @app.route('/api/predict/score', methods=['POST'])
        def predict_score():
            data = request.json or {}
            home_team_id = int(data.get('home_team_id'))
            away_team_id = int(data.get('away_team_id'))
            time_slot = str(data.get('time_slot', '1930'))
            toss_winner_id = int(data.get('toss_winner_id')) if data.get('toss_winner_id') else None
            toss_decision = data.get('toss_decision')
            tournament_id = int(data.get('tournament_id')) if data.get('tournament_id') else None
            match_date = data.get('match_date')
            
            from predictor import calculate_score_prediction, parse_date
            import json
            res = calculate_score_prediction(
                home_team_id, away_team_id, time_slot, toss_winner_id, toss_decision, tournament_id=tournament_id
            )

            p_date = parse_date(match_date) or datetime.utcnow().date()
            new_pred = Prediction(
                tournament_id=tournament_id,
                home_team_id=home_team_id,
                away_team_id=away_team_id,
                prediction_type='score',
                toss_winner_id=toss_winner_id,
                toss_decision=toss_decision,
                time_slot=time_slot,
                predicted_first_innings_score=res.get('predicted_score'),
                predicted_first_innings_wickets=float(res.get('predicted_wickets')) if res.get('predicted_wickets') is not None else None,
                confidence=res.get('confidence'),
                prediction_date=datetime.utcnow(),
                match_date=p_date,
                factor_breakdown_json=json.dumps(res.get('breakdown', {}))
            )
            db.session.add(new_pred)
            db.session.commit()

            out = dict(res)
            out['id'] = new_pred.id
            out['prediction_id'] = new_pred.id
            return jsonify(out), 200

        @app.route('/api/predict/score/evaluate', methods=['POST'])
        def evaluate_score_predictions():
            all_matches = Match.query.filter_by(is_deleted=False).order_by(Match.match_date).all()
            if not all_matches:
                return jsonify({"error": "No matches available"}), 400
                
            split_idx = int(len(all_matches) * 0.8)
            train_matches = all_matches[:split_idx]
            test_matches = all_matches[split_idx:]
            
            from predictor import calculate_score_prediction
            
            correct_10 = 0
            correct_15 = 0
            correct_20 = 0
            total_error = 0
            valid_tests = 0
            
            for m in test_matches:
                if m.home_score_runs is None or m.away_score_runs is None:
                    continue
                    
                toss_winner = m.home_team_id if m.home_won_toss else m.away_team_id
                
                home_bat = m.home_bat_first
                if m.home_won_toss:
                    toss_decision = 'Bat' if home_bat else 'Bowl'
                else:
                    toss_decision = 'Bowl' if home_bat else 'Bat'
                
                res = calculate_score_prediction(
                    m.home_team_id, m.away_team_id, m.time_slot, toss_winner, toss_decision, train_matches
                )
                
                actual_score = m.home_score_runs if home_bat else m.away_score_runs
                predicted_score = res['predicted_score']
                
                error = abs(actual_score - predicted_score)
                total_error += error
                valid_tests += 1
                
                if error <= 10:
                    correct_10 += 1
                if error <= 15:
                    correct_15 += 1
                if error <= 20:
                    correct_20 += 1
            
            if valid_tests == 0:
                return jsonify({"error": "No test matches with valid scores"}), 400
                
            avg_error = total_error / valid_tests
            
            return jsonify({
                "train_size": len(train_matches),
                "test_size": valid_tests,
                "accuracy_10": round((correct_10 / valid_tests) * 100, 2),
                "accuracy_15": round((correct_15 / valid_tests) * 100, 2),
                "accuracy_20": round((correct_20 / valid_tests) * 100, 2),
                "avg_error": round(avg_error, 2)
            }), 200

        @app.route('/api/debug/api-url', methods=['GET'])
        def debug_api_url():
            return jsonify({
                'api_base': request.url_root,
                'all_routes': [str(rule) for rule in app.url_map.iter_rules()]
            })

        @app.route('/api/predict/match-situation', methods=['POST'])
        def predict_match_situation():
            data = request.json or {}
            home_team_id = int(data.get('home_team_id'))
            away_team_id = int(data.get('away_team_id'))
            time_slot = str(data.get('time_slot', '1930'))
            first_innings_score = int(data.get('first_innings_score')) if data.get('first_innings_score') else None
            first_innings_wickets = int(data.get('first_innings_wickets')) if data.get('first_innings_wickets') else None
            tournament_id = int(data.get('tournament_id')) if data.get('tournament_id') else None
            match_date = data.get('match_date')
            
            from predictor import predict_match_situation as calc_match_situation, parse_date
            res = calc_match_situation(
                home_team_id, away_team_id, time_slot, first_innings_score, first_innings_wickets, tournament_id=tournament_id
            )

            p_date = parse_date(match_date) or datetime.utcnow().date()
            new_pred = Prediction(
                tournament_id=tournament_id,
                home_team_id=home_team_id,
                away_team_id=away_team_id,
                prediction_type='situation',
                time_slot=time_slot,
                first_innings_score=first_innings_score,
                predicted_first_innings_wickets=float(first_innings_wickets) if first_innings_wickets is not None else None,
                predicted_outcome=res.get('predicted_outcome'),
                defend_probability=res.get('defend_probability'),
                chase_probability=res.get('chase_probability'),
                confidence=res.get('confidence'),
                prediction_date=datetime.utcnow(),
                match_date=p_date
            )
            db.session.add(new_pred)
            db.session.commit()

            out = dict(res)
            out['id'] = new_pred.id
            out['prediction_id'] = new_pred.id
            return jsonify(out), 200

        @app.route('/api/predict/defend-chase-by-wickets', methods=['POST'])
        def predict_defend_chase_by_wickets_route():
            data = request.json or {}
            home_team_id = int(data.get('home_team_id'))
            away_team_id = int(data.get('away_team_id'))
            time_slot = str(data.get('time_slot', '1930'))
            first_innings_score = int(data.get('first_innings_score')) if data.get('first_innings_score') else None
            first_innings_wickets = int(data.get('first_innings_wickets')) if data.get('first_innings_wickets') else None
            tournament_id = int(data.get('tournament_id')) if data.get('tournament_id') else None
            match_date = data.get('match_date')
            
            from predictor import predict_defend_chase_by_wickets as calc_defend_chase_by_wickets, parse_date
            res = calc_defend_chase_by_wickets(
                home_team_id, away_team_id, time_slot, first_innings_score, first_innings_wickets, tournament_id=tournament_id
            )

            p_date = parse_date(match_date) or datetime.utcnow().date()
            new_pred = Prediction(
                tournament_id=tournament_id,
                home_team_id=home_team_id,
                away_team_id=away_team_id,
                prediction_type='wickets',
                time_slot=time_slot,
                first_innings_score=first_innings_score,
                predicted_first_innings_wickets=float(first_innings_wickets) if first_innings_wickets is not None else None,
                predicted_outcome=res.get('predicted_outcome'),
                defend_probability=res.get('defend_probability'),
                chase_probability=res.get('chase_probability'),
                confidence=res.get('confidence'),
                prediction_date=datetime.utcnow(),
                match_date=p_date
            )
            db.session.add(new_pred)
            db.session.commit()

            out = dict(res)
            out['id'] = new_pred.id
            out['prediction_id'] = new_pred.id
            return jsonify(out), 200

        # ==========================================
        # IMPORT / EXPORT ENDPOINTS
        # ==========================================
        @app.route('/api/import/csv', methods=['POST'])
        def import_csv():
            if 'file' not in request.files:
                return jsonify({'error': 'No file part'}), 400
            file = request.files['file']
            
            content = file.read().decode('utf-8')
            lines = content.splitlines()
            
            # Cache teams
            teams = Team.query.all()
            team_map = {t.team_code: t.id for t in teams}
            
            imported_count = 0
            errors = []
            imported_matches_list = []
            
            is_csv = False
            if lines and ',' in lines[0] and 'raw_match_code' in lines[0]:
                is_csv = True
                lines = lines[1:]

            import csv
            reader = csv.reader(lines) if is_csv else None

            from datetime import timedelta
            default_date = datetime(2026, 1, 1).date()
            missing_date_counter = 0

            for idx, line in enumerate(lines):
                if not is_csv:
                    line = line.strip()
                    if not line: continue
                
                try:
                    date_code = None
                    toss_code = None
                    
                    if is_csv:
                        # Workaround: we consume the pre-parsed csv lines
                        row = next(reader)
                        if len(row) < 7: continue
                        
                        raw_match_code = row[0].strip()
                        toss_code = row[2].strip() if len(row) > 2 else None
                        fixture = row[3].strip()
                        score_str = row[4].strip()
                        wl_margin = row[5].strip()
                        ao_code = row[6].strip()
                        tournament_id = int(row[9]) if len(row) > 9 and row[9].strip().isdigit() else 1
                        
                        if raw_match_code and len(raw_match_code) >= 8:
                            date_code = raw_match_code
                        else:
                            date_code = None
                            
                        # parse W/L/Margin
                        wl_match = re.match(r'^([WL])(?:\s+(\d+)(runs|wickets))?$', wl_margin)
                        if wl_match:
                            wl_code = wl_match.group(1)
                            win_margin = int(wl_match.group(2)) if wl_match.group(2) else None
                            win_margin_type = wl_match.group(3) if wl_match.group(3) else None
                        else:
                            wl_code = wl_margin
                            win_margin = None
                            win_margin_type = None
                    else:
                        match = re.match(r'^(\d{8})\s+(\w\d)\s+(\w{2,3})\s+([A-Za-z0-9]+-[A-Za-z0-9]+\([\d:]+\))(?:\s+([\d/\(\)\.-]+))?\s+([WL])\s*(?:(\d+)(runs|wickets))?\s+([AO])(?:\s+(\d+))?$', line)
                        if not match:
                            raise ValueError("Invalid format")
                        parts = match.groups()
                        date_code = parts[0]
                        toss_code = parts[2]
                        fixture = parts[3]
                        score_str = parts[4]
                        wl_code = parts[5]
                        win_margin = int(parts[6]) if parts[6] else None
                        win_margin_type = parts[7]
                        ao_code = parts[8]
                        tournament_id = int(parts[9]) if parts[9] else 1
                    
                    if date_code:
                        day = int(date_code[0:2])
                        month = int(date_code[2:4])
                        year = 2000 + int(date_code[4:6])
                        match_date = datetime(year, month, day).date()
                        match_num = int(date_code[6:8])
                    else:
                        match_date = default_date + timedelta(days=missing_date_counter)
                        match_num = 1
                        missing_date_counter += 1
                        
                    # Toss logic
                    home_won_toss = False
                    if toss_code in ('TW1', 'TL2'): home_won_toss = True
                    elif toss_code in ('TL1', 'TW2'): home_won_toss = False
                    
                    # Fixture & Time
                    match_fixture = re.match(r"([A-Za-z0-9]+)-([A-Za-z0-9]+)\(([\d:]+)\)", fixture)
                    if not match_fixture:
                        raise ValueError(f"Invalid fixture format: {fixture}")
                    home_code, away_code, raw_time_slot = match_fixture.groups()
                    time_slot = raw_time_slot.replace(':', '').zfill(4)
                    
                    if home_code not in team_map:
                        new_h = Team(team_code=home_code, name=home_code)
                        db.session.add(new_h)
                        db.session.flush()
                        team_map[home_code] = new_h.id

                    if away_code not in team_map:
                        new_a = Team(team_code=away_code, name=away_code)
                        db.session.add(new_a)
                        db.session.flush()
                        team_map[away_code] = new_a.id
                        
                    # Score Parsing
                    home_score_runs = home_score_wickets = home_score_overs = None
                    away_score_runs = away_score_wickets = away_score_overs = None
                    if score_str and '-' in score_str:
                        h_part, a_part = score_str.split('-')
                        if '/' in h_part:
                            hw_split = h_part.split('(')[0]
                            home_score_runs = int(hw_split.split('/')[0])
                            home_score_wickets = int(hw_split.split('/')[1])
                            if '(' in h_part:
                                home_score_overs = float(h_part.split('(')[1].replace(')', ''))
                        if '/' in a_part:
                            aw_split = a_part.split('(')[0]
                            away_score_runs = int(aw_split.split('/')[0])
                            away_score_wickets = int(aw_split.split('/')[1])
                            if '(' in a_part:
                                away_score_overs = float(a_part.split('(')[1].replace(')', ''))

                    home_won = (wl_code == 'W')
                    home_bat_first = (ao_code == 'A')
                    
                    # Handle Tied Match: if scores are equal and it's missing margin, make it a tie (win_margin=0)
                    if not win_margin and home_score_runs is not None and home_score_runs == away_score_runs:
                        win_margin = 0
                        win_margin_type = None

                    # Idempotent: check if exists
                    if date_code:
                        existing = Match.query.filter_by(
                            match_date=match_date, 
                            match_daily_number=match_num,
                            home_team_id=team_map[home_code],
                            away_team_id=team_map[away_code],
                            is_deleted=False
                        ).first()
                    else:
                        existing = Match.query.filter_by(
                            home_team_id=team_map[home_code],
                            away_team_id=team_map[away_code],
                            home_score_runs=home_score_runs,
                            away_score_runs=away_score_runs,
                            home_score_wickets=home_score_wickets,
                            away_score_wickets=away_score_wickets,
                            is_deleted=False
                        ).first()
                    
                    if existing:
                        continue # Skip existing

                    new_match = Match(
                        match_date=match_date,
                        match_daily_number=match_num,
                        time_slot=time_slot,
                        home_team_id=team_map[home_code],
                        away_team_id=team_map[away_code],
                        home_won=home_won,
                        home_bat_first=home_bat_first,
                        home_won_toss=home_won_toss,
                        win_margin=win_margin,
                        win_margin_type=win_margin_type,
                        home_score_runs=home_score_runs,
                        home_score_wickets=home_score_wickets,
                        home_score_overs=home_score_overs,
                        away_score_runs=away_score_runs,
                        away_score_wickets=away_score_wickets,
                        away_score_overs=away_score_overs,
                        tournament_id=tournament_id
                    )
                    db.session.add(new_match)
                    imported_matches_list.append(new_match)
                    imported_count += 1
                except Exception as e:
                    errors.append(f"Line {idx+1}: {str(e)}")

            db.session.commit()

            return jsonify({
                'imported': imported_count,
                'errors': errors
            })

        @app.route('/api/export/csv', methods=['GET'])
        def export_csv():
            from sqlalchemy import text
            tournament_id = request.args.get('tournament_id', type=int)
            
            query = '''
                SELECT m.*, ht.team_code as home_code, at.team_code as away_code 
                FROM matches m 
                JOIN teams ht ON m.home_team_id = ht.id 
                JOIN teams at ON m.away_team_id = at.id 
                WHERE m.is_deleted = 0
            '''
            
            if tournament_id:
                query += f" AND m.tournament_id = {tournament_id}"
                
            query += " ORDER BY m.match_date"
            
            matches = db.session.execute(text(query)).mappings().all()
            
            lines = []
            for m in matches:
                fixture = f"{m['home_code']}-{m['away_code']}({m['time_slot']})"
                
                score_str = ""
                if m['home_score_runs'] is not None and m['away_score_runs'] is not None:
                    home_score = f"{m['home_score_runs']}/{m['home_score_wickets']}"
                    if m['home_score_overs'] is not None:
                        home_score += f"({m['home_score_overs']})"
                    away_score = f"{m['away_score_runs']}/{m['away_score_wickets']}"
                    if m['away_score_overs'] is not None:
                        away_score += f"({m['away_score_overs']})"
                    score_str = f"{home_score}-{away_score}"
                
                wl = 'W' if m['home_won'] else 'L'
                margin_str = ""
                if m['win_margin'] and m['win_margin_type']:
                    margin_str = f"{m['win_margin']}{m['win_margin_type']}"
                elif m['win_margin'] == 0:
                    pass # Tie
                
                wl_margin = f"{wl} {margin_str}".strip()
                
                ao = 'A' if m['home_bat_first'] else 'O'
                t_id = m['tournament_id'] if m['tournament_id'] else 1
                
                date_parts = str(m['match_date']).split('-')
                date_str = f"{date_parts[2]}{date_parts[1]}{date_parts[0][2:]}"
                match_num = str(m['match_daily_number']).zfill(2)
                raw_code = m['raw_match_code'] if m['raw_match_code'] else f"{date_str}{match_num}"
                
                win_res = m['win_result_code']
                if not win_res:
                    if m['home_won'] and m['home_bat_first']: win_res = 'C1'
                    elif not m['home_won'] and not m['home_bat_first']: win_res = 'C2'
                    elif m['home_won'] and not m['home_bat_first']: win_res = 'C3'
                    else: win_res = 'C4'
                
                toss_res = m['toss_result_code']
                if not toss_res:
                    if m['home_won_toss'] and m['home_bat_first']: toss_res = 'TW1'
                    elif m['home_won_toss'] and not m['home_bat_first']: toss_res = 'TW2'
                    elif not m['home_won_toss'] and m['home_bat_first']: toss_res = 'TL1'
                    else: toss_res = 'TL2'
                
                line = f"{raw_code} {win_res} {toss_res} {fixture} {score_str} {wl_margin} {ao} {t_id}"
                line = " ".join(line.split())
                lines.append(line)
                
            response = make_response("\n".join(lines))
            response.headers['Content-Disposition'] = 'attachment; filename=matches.txt'
            response.headers['Content-type'] = 'text/plain'
            return response


    def auto_backup_db():
        try:
            import shutil, glob
            from datetime import datetime
            backup_dir = r"D:\CricketDataRecording\backups"
            os.makedirs(backup_dir, exist_ok=True)
            from config import DATABASE_PATH
            if os.path.exists(DATABASE_PATH):
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                backup_file = os.path.join(backup_dir, f"cricket_db_auto_{timestamp}.sqlite")
                shutil.copy2(DATABASE_PATH, backup_file)
                # Keep last 10 backups
                backups = sorted(glob.glob(os.path.join(backup_dir, "cricket_db_*.sqlite")), key=os.path.getmtime, reverse=True)
                for old in backups[10:]:
                    try: os.remove(old)
                    except Exception: pass
        except Exception:
            pass

    import atexit
    atexit.register(auto_backup_db)

    return app

if __name__ == '__main__':
    app = create_app()
    app.run(debug=True, port=5000)

