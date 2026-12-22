"""Core data structures and 8-code outcome mapping for CPL Pattern Predictor."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class OutcomeSpec:
    """Represents one of the 8 deterministic match outcome codes."""
    wd_code: str          # e.g. "H-D-TW"
    col2: str             # C1, C2, D1, D2
    col3: str             # TW1, TW2, TL1, TL2
    col4: str             # A1B1, A1B2, A2B1, A2B2
    col5: str             # A2B2, A2B1, A1B2, A1B1
    col6: str             # H1, H2, A1, A2
    toss_winner: str      # "HOME" or "AWAY"
    toss_decision: str    # "BAT" or "BOWL"
    bat_first: str        # "HOME" or "AWAY"
    match_winner: str     # "HOME" or "AWAY"
    win_style: str        # "DEFEND" or "CHASE"


OUTCOME_SPECS: Dict[str, OutcomeSpec] = {
    "H-D-TW": OutcomeSpec("H-D-TW", "D1", "TW1", "A1B1", "A2B2", "H1", "HOME", "BAT", "HOME", "HOME", "DEFEND"),
    "H-C-TL": OutcomeSpec("H-C-TL", "C2", "TL2", "A1B2", "A2B1", "A2", "HOME", "BAT", "HOME", "AWAY", "CHASE"),
    "A-C-TW": OutcomeSpec("A-C-TW", "C1", "TW1", "A1B1", "A2B2", "H1", "HOME", "BOWL", "AWAY", "HOME", "CHASE"),
    "A-D-TL": OutcomeSpec("A-D-TL", "D2", "TL2", "A1B2", "A2B1", "A2", "HOME", "BOWL", "AWAY", "AWAY", "DEFEND"),
    "A-D-TW": OutcomeSpec("A-D-TW", "D2", "TW2", "A2B2", "A1B1", "A1", "AWAY", "BAT", "AWAY", "AWAY", "DEFEND"),
    "A-C-TL": OutcomeSpec("A-C-TL", "C1", "TL1", "A2B1", "A1B2", "H2", "AWAY", "BAT", "AWAY", "HOME", "CHASE"),
    "H-C-TW": OutcomeSpec("H-C-TW", "C2", "TW2", "A2B2", "A1B1", "A1", "AWAY", "BOWL", "HOME", "AWAY", "CHASE"),
    "H-D-TL": OutcomeSpec("H-D-TL", "D1", "TL1", "A2B1", "A1B2", "H2", "AWAY", "BOWL", "HOME", "HOME", "DEFEND"),
}


def get_possible_outcomes(toss_winner: str, toss_decision: str) -> Tuple[OutcomeSpec, OutcomeSpec]:
    """Return (home_win_spec, away_win_spec) for a given toss winner ('HOME'|'AWAY') and decision ('BAT'|'BOWL')."""
    tw = toss_winner.upper()
    td = toss_decision.upper()
    home_spec = None
    away_spec = None
    for spec in OUTCOME_SPECS.values():
        if spec.toss_winner == tw and spec.toss_decision == td:
            if spec.match_winner == "HOME":
                home_spec = spec
            else:
                away_spec = spec
    if home_spec is None or away_spec is None:
        raise ValueError(f"Invalid toss_winner={toss_winner!r} or toss_decision={toss_decision!r}")
    return home_spec, away_spec


@dataclass
class MatchRecord:
    """A single parsed match from Patterns.txt + WICKET DECISION.txt."""
    seq_num: int
    match_id: str
    slot: str              # e.g. "01", "02", "03", "04"
    fixture: str           # e.g. "BR-SLK(1230)"
    home_team: str         # e.g. "BR"
    away_team: str         # e.g. "SLK"
    time_str: str          # e.g. "1230"
    col2: str = ""
    col3: str = ""
    col4: str = ""
    col5: str = ""
    col6: str = ""
    score: str = ""
    wd_code: str = ""
    is_completed: bool = False

    @property
    def spec(self) -> Optional[OutcomeSpec]:
        if self.wd_code in OUTCOME_SPECS:
            return OUTCOME_SPECS[self.wd_code]
        # Fallback: infer from col2 + col3 if wd_code missing
        for s in OUTCOME_SPECS.values():
            if s.col2 == self.col2 and s.col3 == self.col3:
                return s
        return None

    @property
    def winner_team(self) -> Optional[str]:
        s = self.spec
        if s is None:
            return None
        return self.home_team if s.match_winner == "HOME" else self.away_team

    def format_patterns_line(self) -> str:
        base = (
            f"{self.seq_num:02d} {self.match_id}\t"
            f"{self.col2}\t{self.col3}\t{self.col4}\t{self.col5}\t{self.col6}\t"
            f"{self.slot}\t{self.fixture}"
        )
        if self.score:
            return f"{base}\t{self.score}"
        return base

    def format_wd_line(self) -> str:
        sep = "\t\t" if len(self.score) < 16 else "\t"
        return f"{self.seq_num:02d} {self.match_id}\t{self.fixture}\t{self.score}{sep}{self.wd_code}"


@dataclass
class PredictionResult:
    """Complete output of the pattern prediction engine."""
    seq_num: int
    match_id: str
    slot: str
    fixture: str
    home_team: str
    away_team: str
    time_str: str
    toss_winner_team: str
    toss_winner_side: str       # "HOME" or "AWAY"
    toss_decision: str          # "BAT" or "BOWL"

    primary_spec: OutcomeSpec
    alternate_spec: OutcomeSpec
    primary_win_prob: float     # 0.0 to 1.0
    confidence: str             # "HIGH", "MEDIUM", "LOW"

    primary_patterns_line: str
    primary_wd_line: str
    alternate_patterns_line: str
    alternate_wd_line: str

    exact_twins: List[MatchRecord] = field(default_factory=list)
    venue_toss_twins: List[MatchRecord] = field(default_factory=list)
    h2h_matches: List[MatchRecord] = field(default_factory=list)
    slot_toss_matches: List[MatchRecord] = field(default_factory=list)
    all_toss_matches: List[MatchRecord] = field(default_factory=list)
    home_role_matches: List[MatchRecord] = field(default_factory=list)
    away_role_matches: List[MatchRecord] = field(default_factory=list)
    elo_ratings: Dict[str, float] = field(default_factory=dict)
    rationale_bullets: List[str] = field(default_factory=list)
    signal_breakdown: Dict[str, Tuple[float, str]] = field(default_factory=dict)
