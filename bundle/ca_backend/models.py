from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import FetchedValue

db = SQLAlchemy()

class Tournament(db.Model):
    __tablename__ = 'tournaments'

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    name = db.Column(db.String, nullable=False)
    year = db.Column(db.Integer, nullable=False)
    created_at = db.Column(db.DateTime, server_default=FetchedValue())
    updated_at = db.Column(db.DateTime, server_default=FetchedValue())
    is_deleted = db.Column(db.Boolean, default=False)

    matches = db.relationship('Match', backref='tournament', lazy=True)
    teams = db.relationship('Team', backref='tournament', lazy=True)

class Team(db.Model):
    __tablename__ = 'teams'

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    tournament_id = db.Column(db.Integer, db.ForeignKey('tournaments.id'), nullable=True)
    team_code = db.Column(db.String, unique=True, nullable=False)
    name = db.Column(db.String, nullable=False)
    home_venue = db.Column(db.String)
    created_at = db.Column(db.DateTime, server_default=FetchedValue())
    updated_at = db.Column(db.DateTime, server_default=FetchedValue())
    is_deleted = db.Column(db.Boolean, default=False)

class Match(db.Model):
    __tablename__ = 'matches'

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    tournament_id = db.Column(db.Integer, db.ForeignKey('tournaments.id'))
    
    match_date = db.Column(db.Date, nullable=False)
    match_daily_number = db.Column(db.Integer, nullable=False)
    time_slot = db.Column(db.String, nullable=False)
    
    home_team_id = db.Column(db.Integer, db.ForeignKey('teams.id'), nullable=False)
    away_team_id = db.Column(db.Integer, db.ForeignKey('teams.id'), nullable=False)
    
    home_won = db.Column(db.Boolean, nullable=False)
    home_bat_first = db.Column(db.Boolean, nullable=False)
    home_won_toss = db.Column(db.Boolean, nullable=False)
    
    win_margin = db.Column(db.Integer, nullable=True)
    win_margin_type = db.Column(db.String(10), nullable=True)
    
    home_score_runs = db.Column(db.Integer, nullable=True)
    home_score_wickets = db.Column(db.Integer, nullable=True)
    home_score_overs = db.Column(db.Float, nullable=True)
    away_score_runs = db.Column(db.Integer, nullable=True)
    away_score_wickets = db.Column(db.Integer, nullable=True)
    away_score_overs = db.Column(db.Float, nullable=True)
    
    # Generated columns in SQLite, treated as read-only by SQLAlchemy
    win_result_code = db.Column(db.String, server_default=FetchedValue())
    toss_result_code = db.Column(db.String, server_default=FetchedValue())
    raw_match_code = db.Column(db.String, server_default=FetchedValue())

    created_at = db.Column(db.DateTime, server_default=FetchedValue())
    updated_at = db.Column(db.DateTime, server_default=FetchedValue())
    is_deleted = db.Column(db.Boolean, default=False)

    home_team = db.relationship('Team', foreign_keys=[home_team_id], backref='home_matches')
    away_team = db.relationship('Team', foreign_keys=[away_team_id], backref='away_matches')

class Prediction(db.Model):
    __tablename__ = 'predictions'

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    tournament_id = db.Column(db.Integer, db.ForeignKey('tournaments.id'), nullable=True)
    match_id = db.Column(db.Integer, db.ForeignKey('matches.id'), nullable=True)
    home_team_id = db.Column(db.Integer, db.ForeignKey('teams.id'), nullable=False)
    away_team_id = db.Column(db.Integer, db.ForeignKey('teams.id'), nullable=False)
    
    prediction_type = db.Column(db.String(50), default='winner', nullable=False)
    
    toss_winner_id = db.Column(db.Integer, db.ForeignKey('teams.id'), nullable=True)
    toss_decision = db.Column(db.String, nullable=True)
    time_slot = db.Column(db.String, nullable=False)
    first_innings_score = db.Column(db.Integer, nullable=True)
    
    predicted_first_innings_score = db.Column(db.Integer, nullable=True)
    predicted_first_innings_wickets = db.Column(db.Float, nullable=True)
    actual_first_innings_score = db.Column(db.Integer, nullable=True)
    actual_first_innings_wickets = db.Column(db.Integer, nullable=True)
    score_error_runs = db.Column(db.Integer, nullable=True)
    score_error_wickets = db.Column(db.Float, nullable=True)
    
    predicted_winner_id = db.Column(db.Integer, db.ForeignKey('teams.id'), nullable=True)
    win_probability = db.Column(db.Float, nullable=True)
    
    predicted_outcome = db.Column(db.String(50), nullable=True)
    actual_outcome = db.Column(db.String(50), nullable=True)
    defend_probability = db.Column(db.Float, nullable=True)
    chase_probability = db.Column(db.Float, nullable=True)
    
    confidence = db.Column(db.String, nullable=True)
    was_correct = db.Column(db.Boolean, nullable=True)
    prediction_date = db.Column(db.DateTime, nullable=True)
    match_date = db.Column(db.Date, nullable=True)
    feedback_date = db.Column(db.DateTime, nullable=True)
    factor_breakdown_json = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, server_default=FetchedValue())
    is_deleted = db.Column(db.Boolean, default=False)

    tournament = db.relationship('Tournament', foreign_keys=[tournament_id])
    home_team = db.relationship('Team', foreign_keys=[home_team_id])
    away_team = db.relationship('Team', foreign_keys=[away_team_id])
    toss_winner = db.relationship('Team', foreign_keys=[toss_winner_id])
    predicted_winner = db.relationship('Team', foreign_keys=[predicted_winner_id])
    match = db.relationship('Match', backref='predictions')
