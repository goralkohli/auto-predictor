"""Unified Engine connecting Cricket Analytics (01), Pattern App ML (02), and CPL/IPL Pattern Predictor (03)."""

import datetime
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


from accuracy import write_accuracy_report
from ai_vs_me import grade_duels
from folder_sync import sync_league_folders
from lstm_engine import LSTMEngine
from markov_engine import predict_markov

_BASE = Path(__file__).resolve().parent
CA_BACKEND_DIR = str(_BASE / "bundle" / "ca_backend")
PATTERN_APP_DIR = str(_BASE / "bundle" / "pattern_app")
PREDICTOR_03_DIR = str(_BASE / "bundle" / "p03")
AUTO_LOGS_ROOT = _BASE / "logs"
_DATA_ROOT = _BASE / "bundle" / "data"

LEAGUES = {
    "IPL": {
        "tournament_id": 1,
        "teams": ["CSK", "DC", "GT", "KKR", "LSG", "MI", "PBKS", "RCB", "RR", "SRH"],
        "patterns_path": _DATA_ROOT / "IPL" / "1.01 PATTERNS.txt",
        "wd_path": _DATA_ROOT / "IPL" / "1.01 WICKET DECISION" / "WICKET DECISIONS.txt",
        "log_dir": AUTO_LOGS_ROOT / "IPL",
        "timings": ["0030", "0830", "0930", "1330", "1430", "1930", "2230"],
    },
    "CPL": {
        "tournament_id": 2,
        "teams": ["ABF", "BR", "GAW", "JK", "SKN", "SLK", "TKR"],
        "patterns_path": _DATA_ROOT / "CPL" / "Patterns.txt",
        "wd_path": _DATA_ROOT / "CPL" / "WICKET DECISION" / "WICKET DECISION.txt",
        "log_dir": AUTO_LOGS_ROOT / "CPL",
        "timings": ["0130", "0630", "1230", "1630", "1830", "2330"],
    },
    "INT": {
        "tournament_id": None,
        "teams": ["AFG", "AUS", "BAN", "ENG", "IND", "NZ", "PAK", "SA", "SL", "WI"],
        "patterns_path": _DATA_ROOT / "INT" / "PATTERNS.txt",
        "wd_path": _DATA_ROOT / "INT" / "WICKET DECISIONS" / "WICKET DECISIONS.txt",
        "log_dir": AUTO_LOGS_ROOT / "INT",
        "timings": ["0130", "0530", "1030", "1530", "2030"],
    },
}

# Mapping between Patterns.txt codes and Cricket Analytics DB team_code
CA_TEAM_CODE_MAP = {
    "BR": "BT",
    "JK": "JAM",
}
REVERSE_CA_TEAM_CODE_MAP = {v: k for k, v in CA_TEAM_CODE_MAP.items()}

SCORE_RE = re.compile(r"(\d+)/(\d+)(?:\(([\d.]+)\))?")


class UnifiedEngine:
    def __init__(self):
        self._init_ca()
        self._init_pattern_app()
        self._init_predictor_03()
        self.lstm_engine = LSTMEngine()
        self._ml_models_cache: Dict[str, dict] = {}

    def _init_ca(self):
        if CA_BACKEND_DIR not in sys.path:
            sys.path.insert(0, CA_BACKEND_DIR)
        from app import create_app as ca_create_app
        from models import db as ca_db, Team as ca_Team, Match as ca_Match, Prediction as ca_Prediction
        from predictor import calculate_prediction as ca_calc, update_model_for_tournament as ca_update

        self.ca_app = ca_create_app()
        self.ca_db = ca_db
        self.ca_Team = ca_Team
        self.ca_Match = ca_Match
        self.ca_Prediction = ca_Prediction
        self.ca_calc = ca_calc
        self.ca_update = ca_update

    def _init_pattern_app(self):
        if PATTERN_APP_DIR not in sys.path:
            sys.path.append(PATTERN_APP_DIR)
        import ml_model as pa_ml_model
        self.pa_ml = pa_ml_model

    def _init_predictor_03(self):
        if PREDICTOR_03_DIR not in sys.path:
            sys.path.append(PREDICTOR_03_DIR)
        from src.parser import load_dataset
        from src.engine import predict_match
        self.p03_load_dataset = load_dataset
        self.p03_predict_match = predict_match

    def _get_ml_models(self, league: str, force_retrain: bool = False) -> dict:
        if league not in self.pa_ml.TOURNAMENTS:
            return {}
        if force_retrain or league not in self._ml_models_cache:
            paths = self.pa_ml.TOURNAMENTS[league]["ensemble_paths"]
            self._ml_models_cache[league] = self.pa_ml.train_all_models(paths=paths)
        return self._ml_models_cache[league]

    def retrain_ml(self, league: str) -> dict:
        if league not in self.pa_ml.TOURNAMENTS:
            return {"note": f"{league} uses Markov Chain + Pattern Predictor (no Pattern App ML dataset)."}
        models = self._get_ml_models(league, force_retrain=True)
        cfg = LEAGUES[league]
        completed, _, _ = self.p03_load_dataset(cfg["patterns_path"], cfg["wd_path"])
        _, lstm_meta = self.lstm_engine.train_or_load(league, completed, force_retrain=True)
        res = {
            k: {
                "status": v.get("status", "Online"),
                "match_count": v.get("match_count", 0),
            }
            for k, v in models.items()
        }
        res["lstm"] = {"status": "Online", "match_count": lstm_meta.get("trained_count", 0)}
        return res

    def _parse_match_id_info(self, match_id: str) -> Tuple[datetime.date, int]:
        dd = int(match_id[0:2])
        mm = int(match_id[2:4])
        yy = int(match_id[4:6])
        daily_no = int(match_id[6:8])
        try:
            return datetime.date(2000 + yy, mm, dd), daily_no
        except ValueError:
            return datetime.date.today(), daily_no

    def _get_ca_team_id(self, team_code: str, tournament_id: int) -> Optional[int]:
        mapped = CA_TEAM_CODE_MAP.get(team_code, team_code)
        t = self.ca_Team.query.filter_by(team_code=mapped, tournament_id=tournament_id).first()
        if not t:
            t = self.ca_Team.query.filter_by(team_code=team_code, tournament_id=tournament_id).first()
        return t.id if t else None

    def _get_last_completed_seq_features(self, league: str) -> Tuple[str, str]:
        """Return (prev_winner 'H'|'A'|'NONE', prev_method 'C'|'D'|'NONE') from last completed match."""
        cfg = LEAGUES[league]
        completed, _, _ = self.p03_load_dataset(cfg["patterns_path"], cfg["wd_path"])
        if not completed:
            return "NONE", "NONE"
        last = completed[-1]
        spec = last.spec
        if not spec:
            return "NONE", "NONE"
        pw = "H" if spec.match_winner == "HOME" else "A"
        pm = "D" if spec.win_style == "DEFEND" else "C"
        return pw, pm

    def get_upcoming_and_recent(self, league: str) -> Dict:
        cfg = LEAGUES[league]
        completed, upcoming, _ = self.p03_load_dataset(cfg["patterns_path"], cfg["wd_path"])
        next_seq = (completed[-1].seq_num + 1) if completed else 1
        up_list = [
            {
                "seq_num": m.seq_num,
                "match_id": m.match_id,
                "slot": m.slot,
                "home_team": m.home_team,
                "away_team": m.away_team,
                "time_str": m.time_str,
                "fixture": m.fixture,
            }
            for m in upcoming
        ]
        recent_list = [
            {
                "seq_num": m.seq_num,
                "match_id": m.match_id,
                "fixture": m.fixture,
                "wd_code": m.wd_code,
                "score": m.score,
                "winner": m.winner_team,
            }
            for m in completed[-8:]
        ]
        return {
            "league": league,
            "teams": cfg["teams"],
            "timings": cfg["timings"],
            "completed_count": len(completed),
            "next_seq": next_seq,
            "upcoming": up_list,
            "recent_completed": list(reversed(recent_list)),
        }

    def predict_all(
        self,
        league: str,
        match_id: str,
        home_team: str,
        away_team: str,
        toss_winner_side: str,  # "HOME" or "AWAY"
        toss_decision: str,     # "BAT" or "BOWL"
        time_str: str,
        slot: Optional[str] = None,
        save_to_ca_db: bool = False,
    ) -> Dict:
        cfg = LEAGUES[league]
        t_id = cfg["tournament_id"]
        match_date, daily_no = self._parse_match_id_info(match_id)
        if not slot:
            slot = f"{daily_no:02d}"

        toss_winner_team = home_team if toss_winner_side.upper() == "HOME" else away_team
        toss_choice_title = "Bat" if toss_decision.upper() == "BAT" else "Bowl"

        # ------------------------------------------------------------------
        # 03: CPL / IPL / INT Pattern Predictor (load completed first so Markov can use it too)
        # ------------------------------------------------------------------
        completed, _, _ = self.p03_load_dataset(cfg["patterns_path"], cfg["wd_path"])
        seq_num = (completed[-1].seq_num + 1) if completed else 1
        p03_res = self.p03_predict_match(
            completed_matches=completed,
            seq_num=seq_num,
            match_id=match_id,
            slot=slot,
            home_team=home_team,
            away_team=away_team,
            time_str=time_str,
            toss_winner_side=toss_winner_side.upper(),
            toss_decision=toss_decision.upper(),
        )
        from src.models import get_possible_outcomes
        home_spec, away_spec = get_possible_outcomes(toss_winner_side, toss_decision)
        markov_res = predict_markov(completed, toss_winner_side, toss_decision, home_spec, away_spec)

        # ------------------------------------------------------------------
        # 01: Cricket Analytics (or Markov Chain for INT)
        # ------------------------------------------------------------------
        if t_id is None:
            token_01 = markov_res["token"]
            short_01 = markov_res["short"]
            ca_prob = markov_res["win_prob"]
            ca_conf_label = f"Markov ({markov_res['detail']})"
        else:
            with self.ca_app.app_context():
                h_id = self._get_ca_team_id(home_team, t_id)
                a_id = self._get_ca_team_id(away_team, t_id)
                if not h_id or not a_id:
                    raise ValueError(f"Team not found in Cricket Analytics DB: {home_team} vs {away_team} (league={league})")
                tw_id = h_id if toss_winner_side.upper() == "HOME" else a_id

                ca_res = self.ca_calc(
                    home_team_id=h_id,
                    away_team_id=a_id,
                    toss_winner_id=tw_id,
                    toss_decision=toss_choice_title,
                    time_slot=time_str,
                    first_innings_score=None,
                    tournament_id=t_id,
                    match_date=match_date.isoformat(),
                )

                ca_prob = float(ca_res.get("win_probability", 50.0))
                ca_pred_id = ca_res.get("predicted_winner_id")
                ca_side = "H" if ca_pred_id == h_id else "A"
                if abs(ca_prob - 50.0) < 0.05:
                    ca_side_tok = f"T({ca_side})"
                else:
                    ca_side_tok = ca_side

                if ca_prob >= 68.0:
                    ca_tier = "H"
                elif ca_prob >= 55.0:
                    ca_tier = "M"
                else:
                    ca_tier = "L"

                token_01 = f"{ca_side_tok}-{ca_tier}-{ca_prob:.1f}"
                short_01 = ca_side_tok
                ca_conf_label = ca_res.get("confidence", "Low")

                if save_to_ca_db:
                    import json
                    existing_pred = self.ca_Prediction.query.filter_by(
                        tournament_id=t_id,
                        home_team_id=h_id,
                        away_team_id=a_id,
                        match_date=match_date,
                        time_slot=time_str,
                    ).first()
                    if not existing_pred:
                        new_pred = self.ca_Prediction(
                            tournament_id=t_id,
                            home_team_id=h_id,
                            away_team_id=a_id,
                            prediction_type="winner",
                            toss_winner_id=tw_id,
                            toss_decision=toss_choice_title,
                            time_slot=time_str,
                            first_innings_score=None,
                            predicted_winner_id=ca_pred_id,
                            win_probability=ca_prob,
                            confidence=ca_res.get("confidence", "Low"),
                            prediction_date=datetime.datetime.utcnow(),
                            match_date=match_date,
                            factor_breakdown_json=json.dumps(ca_res.get("factor_breakdown", {})),
                        )
                        self.ca_db.session.add(new_pred)
                        self.ca_db.session.commit()

        # ------------------------------------------------------------------
        # 02: Pattern App ML (or Markov fallback if league not in Pattern App)
        # ------------------------------------------------------------------
        ml_models = self._get_ml_models(league)
        if not ml_models:
            m_master = m_time = m_wickets = m_macro = markov_res["short"]
            c_master = c_time = c_wickets = c_macro = markov_res["win_prob"]
            short_02 = markov_res["short"]
        else:
            prev_w, prev_m = self._get_last_completed_seq_features(league)
            ml_preds = self.pa_ml.predict_all_models(
                home_team=home_team,
                away_team=away_team,
                toss_winner=toss_winner_team,
                toss_choice=toss_choice_title,
                timing=time_str,
                models=ml_models,
                prev_winner=prev_w,
                prev_method=prev_m,
            )

            def _extract_ml_side(p: dict) -> Tuple[str, float]:
                if not p or p.get("status") == "Offline":
                    return "N/A", 0.0
                pat = p.get("compound_pattern", "")
                raw_tok = pat.split("-")[0] if pat else "H"
                if raw_tok in ("C1", "D1"):
                    w = "H"
                elif raw_tok in ("C2", "D2"):
                    w = "A"
                else:
                    w = raw_tok
                conf = float(p.get("winner_confidence", p.get("confidence", 0.5))) * 100.0
                if abs(conf - 50.0) < 0.5:
                    return f"T-{w}", conf
                return w, conf

            m_master, c_master = _extract_ml_side(ml_preds.get("master", {}))
            m_time, c_time = _extract_ml_side(ml_preds.get("time", {}))
            m_wickets, c_wickets = _extract_ml_side(ml_preds.get("wicket_teams", {}))
            m_macro, c_macro = _extract_ml_side(ml_preds.get("macro_teams", {}))

            votes_02 = [x for x in (m_master, m_time, m_wickets, m_macro) if x in ("H", "A")]
            if votes_02.count("H") > votes_02.count("A"):
                short_02 = "H"
            elif votes_02.count("A") > votes_02.count("H"):
                short_02 = "A"
            else:
                short_02 = m_master if m_master in ("H", "A") else "T"

        p03_prob = p03_res.primary_win_prob * 100.0
        p03_side = "H" if p03_res.primary_spec.match_winner == "HOME" else "A"
        p03_tier = "H" if p03_prob >= 68.0 else ("M" if p03_prob >= 55.0 else "L")
        main_03 = f"{p03_side}-{p03_tier}-{p03_prob:.1f}"

        def _fmt_signal(sig_key: str) -> str:
            prob, desc = p03_res.signal_breakdown.get(sig_key, (0.5, ""))
            if sig_key == "EXACT_TWINS" and not p03_res.exact_twins:
                return "N/A"
            if abs(prob - 0.5) < 0.005:
                return f"T({p03_side})"
            return "H" if prob > 0.5 else "A"

        sig_cols_03 = {
            "MAIN": main_03,
            "EXACT_TWINS": _fmt_signal("EXACT_TWINS"),
            "H2H": _fmt_signal("H2H"),
            "SLOT_TOSS": _fmt_signal("SLOT_TOSS"),
            "ROLE_SPLITS": _fmt_signal("ROLE_SPLITS"),
            "ELO": _fmt_signal("ELO"),
            "RECENT_FORM": _fmt_signal("RECENT_FORM"),
        }
        short_03 = p03_side

        # ------------------------------------------------------------------
        # 04: LSTM (for IPL & CPL)
        # ------------------------------------------------------------------
        lstm_res = None
        if t_id is not None:
            lstm_res = self.lstm_engine.predict(
                league=league,
                completed_matches=completed,
                home_team=home_team,
                away_team=away_team,
                time_str=time_str,
                toss_winner_side=toss_winner_side,
                toss_decision=toss_decision,
            )

        # Overall consensus
        if t_id is None:
            clean_votes = [x for x in (short_01, short_03) if x in ("H", "A")]
            if len(clean_votes) == 2 and len(set(clean_votes)) == 1:
                consensus = f"BOTH AGREE: {clean_votes[0]}"
            else:
                consensus = "SPLIT"
        else:
            votes_all = [short_01, short_02, short_03]
            if lstm_res:
                votes_all.append(lstm_res["short"])
            clean_votes = [x for x in votes_all if x in ("H", "A")]
            h_cnt = clean_votes.count("H")
            a_cnt = clean_votes.count("A")
            n_tot = len(votes_all)
            if h_cnt == n_tot:
                consensus = f"ALL {n_tot} AGREE: H"
            elif a_cnt == n_tot:
                consensus = f"ALL {n_tot} AGREE: A"
            elif h_cnt > a_cnt and h_cnt >= (n_tot // 2 + 1):
                consensus = f"MAJORITY ({h_cnt}/{n_tot}): H"
            elif a_cnt > h_cnt and a_cnt >= (n_tot // 2 + 1):
                consensus = f"MAJORITY ({a_cnt}/{n_tot}): A"
            else:
                consensus = "SPLIT"

        return {
            "league": league,
            "match_id": match_id,
            "time_str": time_str,
            "fixture": f"{home_team}-{away_team}({time_str})",
            "toss": f"{toss_winner_team} ({toss_winner_side}) chose {toss_choice_title}",
            "01": {
                "token": token_01,
                "short": short_01,
                "win_prob": round(ca_prob, 1),
                "confidence": ca_conf_label,
            },
            "02": {
                "MASTER": m_master,
                "TIME": m_time,
                "WICKETS": m_wickets,
                "MACRO": m_macro,
                "short": short_02,
                "confidences": {
                    "MASTER": round(c_master, 1),
                    "TIME": round(c_time, 1),
                    "WICKETS": round(c_wickets, 1),
                    "MACRO": round(c_macro, 1),
                },
            },
            "03": {
                **sig_cols_03,
                "short": short_03,
                "wd_code": p03_res.primary_spec.wd_code,
            },
            "04": lstm_res,
            "consensus": consensus,
        }

    def _append_line_to_file(self, path: Path, match_id: str, new_line: str) -> bool:
        """Append new_line to path if match_id is not already present. Inserts blank line if new date."""
        if not path.exists():
            path.write_text(new_line + "\n", encoding="utf-8")
            return True

        content = path.read_text(encoding="utf-8", errors="replace")
        lines = content.splitlines()
        for l in lines:
            if l.strip().startswith(match_id):
                return False  # Already logged

        # Check last non-empty line's date (first 6 chars)
        last_date = None
        for l in reversed(lines):
            s = l.strip()
            if s and len(s) >= 8 and s[:8].isdigit():
                last_date = s[:6]
                break

        if last_date and last_date != match_id[:6] and lines and lines[-1].strip() != "":
            lines.append("")
        lines.append(new_line)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return True

    def save_prediction_logs(self, pred: Dict) -> Dict[str, bool]:
        """Save ungraded prediction lines to 01, 02, 03, and 0-ALL-3.txt."""
        league = pred["league"]
        log_dir = LEAGUES[league]["log_dir"]
        log_dir.mkdir(parents=True, exist_ok=True)
        mid = pred["match_id"]
        tstr = pred["time_str"]

        line_01 = f"{mid}\t{tstr}\t{pred['01']['token']}"
        p02 = pred["02"]
        line_02 = f"{mid}\t{p02['MASTER']}\t\t{p02['TIME']}\t\t{p02['WICKETS']}\t\t{p02['MACRO']}"
        p03 = pred["03"]
        line_03 = (
            f"{mid}\t{p03['MAIN']}\t\t{p03['EXACT_TWINS']}\t\t{p03['H2H']}\t\t"
            f"{p03['SLOT_TOSS']}\t\t{p03['ROLE_SPLITS']}\t\t{p03['ELO']}\t\t{p03['RECENT_FORM']}"
        )
        line_all = f"{mid}\t{tstr}\t{pred['01']['short']}\t\t{p02['short']}\t\t{p03['short']}"

        res = {
            "01": self._append_line_to_file(log_dir / f"01 Cricket Data Recording {league}.txt", mid, line_01),
            "02": self._append_line_to_file(log_dir / f"02 Pattern App ML {league}.txt", mid, line_02),
            "03": self._append_line_to_file(log_dir / f"03 Pattern Predictor {league}.txt", mid, line_03),
            "0-ALL-3": self._append_line_to_file(log_dir / "0-ALL-3.txt", mid, line_all),
        }
        if pred.get("04"):
            line_04 = f"{mid}\t{tstr}\t{pred['04']['token']}"
            res["04"] = self._append_line_to_file(log_dir / f"04 LSTM {league}.txt", mid, line_04)
        write_accuracy_report(log_dir, league)
        return res

    def _grade_token_with_actual(self, token: str, actual_side: str) -> str:
        """Append -C or -IC to an ungraded token if it predicts H or A."""
        t = token.strip()
        if not t or t in ("N/A", "-", "T", "T-H", "T-A") or "/" in t:
            return t
        if t.endswith("-C") or t.endswith("-IC"):
            return t
        if t.startswith("T(") or t.startswith("T-"):
            # Ties like T(H) or T(A) are marked -IC when graded in logs, or leave if just T
            if "(H)" in t:
                return f"{t}-C" if actual_side == "H" else f"{t}-IC"
            if "(A)" in t:
                return f"{t}-C" if actual_side == "A" else f"{t}-IC"
            return t
        if t.startswith("H"):
            return f"{t}-C" if actual_side == "H" else f"{t}-IC"
        if t.startswith("A"):
            return f"{t}-C" if actual_side == "A" else f"{t}-IC"
        return t

    def sync_and_grade(self, league: str) -> Dict:
        """
        1. Sync completed matches from Patterns.txt + WICKET DECISION.txt into cricket_db.sqlite.
        2. Link any matching unlinked Prediction rows in cricket_db.sqlite & trigger learning.
        3. Grade ungraded rows (-C / -IC) in all 4 log files.
        """
        cfg = LEAGUES[league]
        t_id = cfg["tournament_id"]
        completed, _, _ = self.p03_load_dataset(cfg["patterns_path"], cfg["wd_path"])

        actual_winners: Dict[str, str] = {}
        for m in completed:
            if m.spec:
                actual_winners[m.match_id] = "H" if m.spec.match_winner == "HOME" else "A"

        # 1 & 2: Sync to Cricket Analytics SQLite DB + link & learn
        inserted_matches = 0
        linked_predictions = 0

        if t_id is not None:
            with self.ca_app.app_context():
                for m in completed:
                    if not m.spec:
                        continue
                    try:
                        m_date, daily_no = self._parse_match_id_info(m.match_id)
                    except Exception:
                        continue

                    h_id = self._get_ca_team_id(m.home_team, t_id)
                    a_id = self._get_ca_team_id(m.away_team, t_id)
                    if not h_id or not a_id:
                        continue

                    existing = self.ca_Match.query.filter_by(
                        match_date=m_date,
                        match_daily_number=daily_no,
                        home_team_id=h_id,
                        away_team_id=a_id,
                        tournament_id=t_id,
                        is_deleted=False,
                    ).first()

                    if not existing:
                        # Parse score if available: e.g. "156/3(17.5)-153/5"
                        h_runs = h_wkts = h_overs = a_runs = a_wkts = a_overs = None
                        if m.score and "-" in m.score:
                            s_parts = m.score.split("-", 1)
                            m1 = SCORE_RE.search(s_parts[0])
                            m2 = SCORE_RE.search(s_parts[1])
                            if m1 and m2:
                                r1, w1, o1 = int(m1.group(1)), int(m1.group(2)), float(m1.group(3) or 20.0)
                                r2, w2, o2 = int(m2.group(1)), int(m2.group(2)), float(m2.group(3) or 20.0)
                                if m.spec.bat_first == "HOME":
                                    h_runs, h_wkts, h_overs = r1, w1, o1
                                    a_runs, a_wkts, a_overs = r2, w2, o2
                                else:
                                    a_runs, a_wkts, a_overs = r1, w1, o1
                                    h_runs, h_wkts, h_overs = r2, w2, o2

                        new_m = self.ca_Match(
                            tournament_id=t_id,
                            match_date=m_date,
                            match_daily_number=daily_no,
                            time_slot=m.time_str or "1930",
                            home_team_id=h_id,
                            away_team_id=a_id,
                            home_won=(m.spec.match_winner == "HOME"),
                            home_bat_first=(m.spec.bat_first == "HOME"),
                            home_won_toss=(m.spec.toss_winner == "HOME"),
                            home_score_runs=h_runs,
                            home_score_wickets=h_wkts,
                            home_score_overs=h_overs,
                            away_score_runs=a_runs,
                            away_score_wickets=a_wkts,
                            away_score_overs=a_overs,
                        )
                        self.ca_db.session.add(new_m)
                        self.ca_db.session.flush()
                        existing = new_m
                        inserted_matches += 1

                    # Link any unlinked prediction for this match
                    unlinked = self.ca_Prediction.query.filter_by(
                        tournament_id=t_id,
                        home_team_id=h_id,
                        away_team_id=a_id,
                        match_date=m_date,
                        match_id=None,
                    ).all()
                    for pred_row in unlinked:
                        pred_row.match_id = existing.id
                        if pred_row.predicted_winner_id:
                            actual_w_id = existing.home_team_id if existing.home_won else existing.away_team_id
                            pred_row.was_correct = (pred_row.predicted_winner_id == actual_w_id)
                            actual_t = self.ca_Team.query.get(actual_w_id)
                            pred_row.actual_outcome = actual_t.team_code if actual_t else str(actual_w_id)
                        pred_row.feedback_date = datetime.datetime.utcnow()
                        linked_predictions += 1

                self.ca_db.session.commit()
                if linked_predictions > 0 or inserted_matches > 0:
                    self.ca_update(t_id)

        # 3: Grade log files
        log_dir = cfg["log_dir"]
        files_to_grade = [
            (log_dir / f"01 Cricket Data Recording {league}.txt", 2),
            (log_dir / f"02 Pattern App ML {league}.txt", 1),
            (log_dir / f"03 Pattern Predictor {league}.txt", 1),
            (log_dir / f"04 LSTM {league}.txt", 2),
            (log_dir / "0-ALL-3.txt", 2),
        ]
        rows_graded = 0
        for fpath, skip_cols in files_to_grade:
            if not fpath.exists():
                continue
            orig_lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
            new_lines = []
            changed = False
            for raw in orig_lines:
                s = raw.strip()
                if not s or len(s) < 8 or not s[:8].isdigit():
                    new_lines.append(raw)
                    continue
                mid = s[:8]
                if mid not in actual_winners:
                    new_lines.append(raw)
                    continue
                actual_side = actual_winners[mid]
                # Preserve tab structure by grading each non-empty token after skip_cols
                parts = raw.split("\t")
                non_empty_indices = [i for i, p in enumerate(parts) if p.strip()]
                row_changed = False
                for idx in non_empty_indices[skip_cols:]:
                    old_tok = parts[idx].strip()
                    new_tok = self._grade_token_with_actual(old_tok, actual_side)
                    if new_tok != old_tok:
                        parts[idx] = new_tok
                        row_changed = True
                if row_changed:
                    rows_graded += 1
                    changed = True
                new_lines.append("\t".join(parts))
            if changed:
                fpath.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

        duels_graded = grade_duels(log_dir, actual_winners)
        folder_res = sync_league_folders(league, self.p03_load_dataset)
        write_accuracy_report(log_dir, league)
        return {
            "league": league,
            "ca_matches_inserted": inserted_matches,
            "ca_predictions_linked": linked_predictions,
            "log_rows_graded": rows_graded,
            "duels_graded": duels_graded,
            "folder_files_updated": folder_res["files_updated"],
        }
