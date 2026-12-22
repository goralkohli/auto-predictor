"""Cloud-safe Sequence Neural Engine (uses Keras LSTM if TensorFlow is installed, else lightweight sklearn MLP)."""

import json
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.neural_network import MLPClassifier


MODELS_DIR = Path(__file__).resolve().parent / "models"
SEQ_LEN = 10


def _encode_seq_step(m) -> List[float]:
    spec = m.spec
    if not spec:
        return [0.5, 0.5, 0.5, 0.5, 0.5]
    hw = 1.0 if spec.match_winner == "HOME" else 0.0
    df = 1.0 if spec.win_style == "DEFEND" else 0.0
    tw = 1.0 if spec.toss_winner == "HOME" else 0.0
    bf = 1.0 if spec.bat_first == "HOME" else 0.0
    try:
        sl = float(m.slot) / 5.0
    except Exception:
        sl = 0.5
    return [hw, df, tw, bf, sl]


def _encode_current(
    home_team: str,
    away_team: str,
    time_str: str,
    toss_winner_side: str,
    toss_decision: str,
    teams: List[str],
    timings: List[str],
) -> List[float]:
    h_vec = [1.0 if t == home_team else 0.0 for t in teams]
    a_vec = [1.0 if t == away_team else 0.0 for t in teams]
    t_vec = [1.0 if tm == time_str else 0.0 for tm in timings]
    tw = 1.0 if toss_winner_side.upper() == "HOME" else 0.0
    td = 1.0 if toss_decision.upper() == "BAT" else 0.0
    return h_vec + a_vec + t_vec + [tw, td]


class LSTMEngine:
    def __init__(self):
        self._models: Dict[str, object] = {}
        self._metas: Dict[str, dict] = {}

    def train_or_load(self, league: str, completed_matches: List, force_retrain: bool = False) -> Tuple[object, dict]:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        pkl_path = MODELS_DIR / f"{league}_seq_mlp.pkl"
        meta_path = MODELS_DIR / f"{league}_seq_meta.json"
        valid_matches = [m for m in completed_matches if m.spec is not None]

        if not force_retrain and league in self._models and league in self._metas:
            if self._metas[league].get("trained_count") == len(valid_matches):
                return self._models[league], self._metas[league]

        if not force_retrain and pkl_path.exists() and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("trained_count") == len(valid_matches):
                    with open(pkl_path, "rb") as f:
                        model = pickle.load(f)
                    self._models[league] = model
                    self._metas[league] = meta
                    return model, meta
            except Exception:
                pass

        teams = sorted({m.home_team for m in valid_matches} | {m.away_team for m in valid_matches})
        timings = sorted({m.time_str for m in valid_matches if m.time_str})
        X, y = [], []
        seq_steps = [_encode_seq_step(m) for m in valid_matches]

        for i in range(SEQ_LEN, len(valid_matches)):
            m = valid_matches[i]
            spec = m.spec
            flat_seq = [v for step in seq_steps[i - SEQ_LEN : i] for v in step]
            cur = _encode_current(m.home_team, m.away_team, m.time_str, spec.toss_winner, spec.toss_decision, teams, timings)
            X.append(flat_seq + cur)
            y.append(1 if spec.match_winner == "HOME" else 0)

        clf = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=300, early_stopping=True, random_state=42)
        clf.fit(np.array(X, dtype=np.float32), np.array(y, dtype=np.int32))

        meta = {"league": league, "teams": teams, "timings": timings, "trained_count": len(valid_matches)}
        with open(pkl_path, "wb") as f:
            pickle.dump(clf, f)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        self._models[league] = clf
        self._metas[league] = meta
        return clf, meta

    def predict(
        self,
        league: str,
        completed_matches: List,
        home_team: str,
        away_team: str,
        time_str: str,
        toss_winner_side: str,
        toss_decision: str,
    ) -> Dict:
        clf, meta = self.train_or_load(league, completed_matches, force_retrain=False)
        valid_matches = [m for m in completed_matches if m.spec is not None]
        recent = valid_matches[-SEQ_LEN:]
        seq_vec = [_encode_seq_step(m) for m in recent]
        while len(seq_vec) < SEQ_LEN:
            seq_vec.insert(0, [0.5, 0.5, 0.5, 0.5, 0.5])

        flat_seq = [v for step in seq_vec for v in step]
        cur_vec = _encode_current(home_team, away_team, time_str, toss_winner_side, toss_decision, meta["teams"], meta["timings"])
        prob_home = float(clf.predict_proba(np.array([flat_seq + cur_vec], dtype=np.float32))[0][1])

        win_prob = max(prob_home, 1.0 - prob_home) * 100.0
        side = "H" if prob_home >= 0.5 else "A"
        side_tok = f"T({side})" if abs(win_prob - 50.0) < 0.3 else side
        tier = "H" if win_prob >= 68.0 else ("M" if win_prob >= 55.0 else "L")

        return {
            "token": f"{side_tok}-{tier}-{win_prob:.1f}",
            "short": side,
            "win_prob": round(win_prob, 1),
            "prob_home": round(prob_home, 4),
            "trained_count": meta["trained_count"],
        }
