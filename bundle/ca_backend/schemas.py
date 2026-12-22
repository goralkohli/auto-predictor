from flask_marshmallow import Marshmallow
from models import Tournament, Team, Match, Prediction

ma = Marshmallow()

class TeamSchema(ma.SQLAlchemyAutoSchema):
    class Meta:
        model = Team
        load_instance = True
        include_fk = True
        exclude = ('is_deleted',)

class TournamentSchema(ma.SQLAlchemyAutoSchema):
    class Meta:
        model = Tournament
        load_instance = True
        exclude = ('is_deleted',)

class MatchSchema(ma.SQLAlchemyAutoSchema):
    class Meta:
        model = Match
        load_instance = True
        include_fk = True
        exclude = ('is_deleted',)
    
    win_margin = ma.auto_field(allow_none=True)
    win_margin_type = ma.auto_field(allow_none=True)
    
    home_score_runs = ma.auto_field(allow_none=True)
    home_score_wickets = ma.auto_field(allow_none=True)
    home_score_overs = ma.auto_field(allow_none=True)
    away_score_runs = ma.auto_field(allow_none=True)
    away_score_wickets = ma.auto_field(allow_none=True)
    away_score_overs = ma.auto_field(allow_none=True)
    
    # Nested fields for full details on read
    home_team = ma.Nested(TeamSchema(only=("id", "team_code", "name")), dump_only=True)
    away_team = ma.Nested(TeamSchema(only=("id", "team_code", "name")), dump_only=True)
    tournament = ma.Nested(TournamentSchema(only=("id", "name", "year")), dump_only=True)

class PredictionSchema(ma.SQLAlchemyAutoSchema):
    class Meta:
        model = Prediction
        load_instance = True
        include_fk = True
        exclude = ('is_deleted',)
    
    home_team = ma.Nested(TeamSchema(only=("id", "team_code", "name")), dump_only=True)
    away_team = ma.Nested(TeamSchema(only=("id", "team_code", "name")), dump_only=True)
    toss_winner = ma.Nested(TeamSchema(only=("id", "team_code", "name")), dump_only=True)
    predicted_winner = ma.Nested(TeamSchema(only=("id", "team_code", "name")), dump_only=True)
    tournament = ma.Nested(TournamentSchema(only=("id", "name", "year")), dump_only=True)
    match = ma.Nested(MatchSchema(only=("id", "match_date", "home_won", "home_score_runs", "home_score_wickets", "away_score_runs", "away_score_wickets", "win_margin", "win_margin_type", "time_slot")), dump_only=True)
