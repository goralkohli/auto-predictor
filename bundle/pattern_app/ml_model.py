# Prerequisites: Run pip install pandas scikit-learn before executing this file.

import datetime
import os
import re
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from pathlib import Path

_DATA_ROOT = Path(__file__).resolve().parent.parent / "data"

# Tournament configurations
TOURNAMENTS = {
    "IPL": {
        "path": str(_DATA_ROOT / "IPL" / "1.01 WICKET DECISION" / "WICKET DECISIONS.txt"),
        "teams": ["CSK", "DC", "GT", "KKR", "LSG", "MI", "PBKS", "RCB", "RR", "SRH"],
        "ensemble_paths": {
            "master": str(_DATA_ROOT / "IPL" / "1.01 WICKET DECISION" / "WICKET DECISIONS.txt"),
            "time": str(_DATA_ROOT / "IPL" / "1.01 WICKET DECISION" / "TIME"),
            "wicket_teams": str(_DATA_ROOT / "IPL" / "1.01 WICKET DECISION" / "TEAMS"),
            "macro_teams": str(_DATA_ROOT / "IPL" / "1.01 TEAMS"),
        },
    },
    "CPL": {
        "path": str(_DATA_ROOT / "CPL" / "WICKET DECISION" / "WICKET DECISION.txt"),
        "teams": ["ABF", "BR", "GAW", "JK", "SKN", "SLK", "TKR"],
        "ensemble_paths": {
            "master": str(_DATA_ROOT / "CPL" / "WICKET DECISION" / "WICKET DECISION.txt"),
            "time": str(_DATA_ROOT / "CPL" / "WICKET DECISION" / "TIME"),
            "wicket_teams": str(_DATA_ROOT / "CPL" / "WICKET DECISION" / "TEAMS"),
            "macro_teams": str(_DATA_ROOT / "CPL" / "TEAMS"),
        },
    },
}

# Default data path for backward compatibility
DEFAULT_DATA_PATH = TOURNAMENTS["IPL"]["path"]

# Module-level storage for trained models and feature columns
GLOBAL_MODELS = {}


# Default CPL 4-model ensemble paths
CPL_ENSEMBLE_PATHS = TOURNAMENTS["CPL"]["ensemble_paths"]

# Pre-match features strictly used for training and prediction (no post-match score leakage)
PRE_MATCH_FEATURES = [
    "home_team",
    "away_team",
    "timing",
    "toss_winner",
    "toss_choice",
    "prev_winner",
    "prev_method",
]
MACRO_FEATURES = ["home_team", "away_team", "timing", "ao", "prev_winner", "prev_method"]


def _extract_sort_key(token_str: str) -> tuple[datetime.date, int, int]:
    """
    Extracts chronological sort key (date, match_no, serial) from a line prefix
    like '01 03072601' or '03072601'.
    """
    m = re.match(r"^\s*(?:(\d+)\s+)?(\d{6})(\d{2})\b", token_str)
    if m:
        serial = int(m.group(1)) if m.group(1) else 0
        ddmmyy = m.group(2)
        match_no = int(m.group(3))
        try:
            dt = datetime.datetime.strptime(ddmmyy, "%d%m%y").date()
            return (dt, match_no, serial)
        except ValueError:
            pass
    return (datetime.date.min, 0, 0)


def _attach_sequence_features(records: list[dict], sort_chronologically: bool = False) -> list[dict]:
    """
    Attaches `prev_winner` (H/A/NONE) and `prev_method` (C/D/NONE) to each record.
    First row gets 'NONE' for both. Optionally sorts records chronologically first.
    """
    if sort_chronologically:
        records.sort(key=lambda r: r.get("_sort_key", (datetime.date.min, 0, 0)))

    prev_w = "NONE"
    prev_m = "NONE"
    for rec in records:
        rec["prev_winner"] = prev_w
        rec["prev_method"] = prev_m
        prev_w = rec.get("_seq_winner", rec.get("winner", "NONE"))
        prev_m = rec.get("_seq_method", rec.get("method", "NONE"))
        rec.pop("_sort_key", None)
        rec.pop("_seq_winner", None)
        rec.pop("_seq_method", None)
    return records


def _parse_score(score_str: str) -> tuple[int, int, float]:
    """
    Parses a single innings score string like '156/3(17.5)' or '153/5'.
    Returns (runs, wickets, overs).
    If overs are omitted (full quota completed), defaults to 20.0.
    """
    match = re.match(r"^(\d+)/(\d+)(?:\(([\d.]+)\))?$", score_str.strip())
    if not match:
        raise ValueError(f"Unable to parse score format: '{score_str}'")
    runs = int(match.group(1))
    wickets = int(match.group(2))
    overs = float(match.group(3)) if match.group(3) is not None else 20.0
    return runs, wickets, overs


def _parse_wicket_line(
    raw_line: str,
    discovered_timings: set[str],
    upcoming_fixtures: dict[tuple[str, str], str],
) -> dict | None:
    """
    Parses a single line from a WICKET DECISION file (master, time, or team perspective).
    Updates discovered_timings and upcoming_fixtures in place.
    Returns a parsed match record dict, or None if the line is blank/header/unplayed.
    """
    line = raw_line.strip()
    if (
        not line
        or line.startswith("-")
        or "N/A" in line
        or line.endswith(":")
        or line.upper().startswith(("HOME:", "AWAY:"))
    ):
        return None

    m_team = re.search(r"([A-Z]+)-([A-Z]+)\((\d{4})\)", line)
    if not m_team:
        return None

    home_team = m_team.group(1)
    away_team = m_team.group(2)
    timing = m_team.group(3)
    discovered_timings.add(timing)

    m_pat = re.search(r"([HA])-([CD])-(TW|TL)", line)
    if not m_pat:
        upcoming_fixtures[(home_team, away_team)] = timing
        return None

    winner_target = m_pat.group(1)  # 'H' or 'A'
    method_target = m_pat.group(2)  # 'C' or 'D'
    toss_target = m_pat.group(3)    # 'TW' or 'TL'
    pattern_target = m_pat.group(0) # e.g. 'A-C-TL'

    score_substring = line[m_team.end():m_pat.start()].strip()
    score_parts = score_substring.split("-")
    if len(score_parts) != 2:
        upcoming_fixtures[(home_team, away_team)] = timing
        return None

    try:
        _, w1, _ = _parse_score(score_parts[0])
        _, w2, _ = _parse_score(score_parts[1])
    except ValueError:
        upcoming_fixtures[(home_team, away_team)] = timing
        return None

    winner_team = home_team if winner_target == "H" else away_team
    loser_team = away_team if winner_target == "H" else home_team
    toss_winner = winner_team if toss_target == "TW" else loser_team

    if (method_target == "D" and winner_target == "H") or (method_target == "C" and winner_target == "A"):
        toss_choice = "Bat"
    else:
        toss_choice = "Bowl"

    if (winner_target == "H" and method_target == "D") or (winner_target == "A" and method_target == "C"):
        winner_wickets = w1
    else:
        winner_wickets = w2

    return {
        "_sort_key": _extract_sort_key(line),
        "home_team": home_team,
        "away_team": away_team,
        "timing": timing,
        "toss_winner": toss_winner,
        "toss_choice": toss_choice,
        "winner": winner_target,
        "method": method_target,
        "toss": toss_target,
        "pattern": pattern_target,
        "winner_wickets": winner_wickets,
    }


def _scan_wicket_file(
    filepath: str,
    records: list[dict],
    discovered_timings: set[str],
    upcoming_fixtures: dict[tuple[str, str], str],
) -> None:
    """Reads a single wicket-decision .txt file and appends parsed records."""
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            rec = _parse_wicket_line(raw_line, discovered_timings, upcoming_fixtures)
            if rec is not None:
                records.append(rec)


def load_and_prepare_data(filepath: str = DEFAULT_DATA_PATH) -> tuple[pd.DataFrame, list[str]]:
    """
    Reads and parses the master WICKET DECISIONS file.
    Extracts fixture info, scores, targets, derived toss features, and winner wickets.
    Dynamically discovers all unique 4-digit timings across both completed and upcoming matches.
    Returns (df, sorted_timings), with upcoming unplayed fixtures stored in df.attrs["upcoming_fixtures"].
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Wicket decision data file not found at: '{filepath}'. "
            "Please check the path and ensure the file exists."
        )

    records: list[dict] = []
    discovered_timings: set[str] = set()
    upcoming_fixtures: dict[tuple[str, str], str] = {}

    _scan_wicket_file(filepath, records, discovered_timings, upcoming_fixtures)
    _attach_sequence_features(records, sort_chronologically=False)

    df = pd.DataFrame(records)
    df.attrs["upcoming_fixtures"] = upcoming_fixtures
    return df, sorted(discovered_timings)


def load_wicket_directory(dirpath: str) -> tuple[pd.DataFrame, list[str]]:
    """
    Recursively scans a WICKET DECISION directory (TIME or TEAMS) for all .txt files.
    Sorts records chronologically and attaches prev_winner / prev_method sequence features.
    Returns (df, sorted_timings).
    """
    if not os.path.exists(dirpath):
        raise FileNotFoundError(f"Wicket decision directory not found at: '{dirpath}'.")

    records: list[dict] = []
    discovered_timings: set[str] = set()
    upcoming_fixtures: dict[tuple[str, str], str] = {}

    for root, _, files in os.walk(dirpath):
        for fn in sorted(files):
            if fn.lower().endswith(".txt"):
                _scan_wicket_file(os.path.join(root, fn), records, discovered_timings, upcoming_fixtures)

    _attach_sequence_features(records, sort_chronologically=True)

    df = pd.DataFrame(records)
    df.attrs["upcoming_fixtures"] = upcoming_fixtures
    return df, sorted(discovered_timings)


def load_macro_directory(dirpath: str) -> tuple[pd.DataFrame, list[str]]:
    """
    Recursively scans a macro TEAMS directory (e.g., E:\\SRL\\02 CPL\\TEAMS) for all .txt files.
    Parses the 10-column macro format:
      [DateID] [C1/D1] [TW1/TL1] [A1B1] [A2B2] [H1] [MatchNo] [Fixture(Time)] [W/L] [A/O]
    Extracts pre-match features (home_team, away_team, timing, ao) and target macro_pattern.
    """
    if not os.path.exists(dirpath):
        raise FileNotFoundError(f"Macro teams directory not found at: '{dirpath}'.")

    records: list[dict] = []
    discovered_timings: set[str] = set()

    for root, _, files in os.walk(dirpath):
        for fn in sorted(files):
            if not fn.lower().endswith(".txt"):
                continue
            fpath = os.path.join(root, fn)
            with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                for raw_line in f:
                    line = raw_line.strip()
                    if (
                        not line
                        or line.startswith("-")
                        or "N/A" in line
                        or line.endswith(":")
                        or line.upper().startswith(("HOME:", "AWAY:"))
                    ):
                        continue

                    parts = line.split("\t")
                    if len(parts) < 10:
                        parts = line.split()
                    if len(parts) < 10:
                        continue

                    cd = parts[1].strip().upper()
                    twtl = parts[2].strip().upper()
                    fixture_str = parts[7].strip()
                    wl = parts[8].strip().upper()
                    ao = parts[9].strip().upper()

                    if wl not in ("W", "L") or ao not in ("A", "O"):
                        continue

                    m_team = re.search(r"([A-Z]+)-([A-Z]+)\((\d{4})\)", fixture_str)
                    if not m_team:
                        continue

                    home_team, away_team, timing = m_team.groups()
                    discovered_timings.add(timing)
                    macro_pattern = f"{cd}-{twtl}-{wl}"

                    col5 = parts[5].strip().upper()
                    seq_winner = col5[0] if col5 and col5[0] in ("H", "A") else "NONE"
                    seq_method = cd[0] if cd and cd[0] in ("C", "D") else "NONE"

                    records.append({
                        "_sort_key": _extract_sort_key(parts[0].strip()),
                        "_seq_winner": seq_winner,
                        "_seq_method": seq_method,
                        "home_team": home_team,
                        "away_team": away_team,
                        "timing": timing,
                        "ao": ao,
                        "cd": cd,
                        "twtl": twtl,
                        "wl": wl,
                        "macro_pattern": macro_pattern,
                    })

    _attach_sequence_features(records, sort_chronologically=True)
    df = pd.DataFrame(records)
    return df, sorted(discovered_timings)


def train_models(
    df: pd.DataFrame,
    n_estimators: int = 100,
    random_state: int = 42
) -> dict:
    """
    Encodes categorical features and trains:
    1. RandomForestClassifier for 'winner' (H or A)
    2. RandomForestClassifier for 'method' (C or D)
    3. RandomForestClassifier for 'toss' (TW or TL)
    4. RandomForestRegressor for 'winner_wickets' (Wickets Lost by Winning Team)

    Returns a dictionary containing the fitted models, target classes, and feature columns.
    """
    global GLOBAL_MODELS

    if df.empty:
        raise ValueError("No completed match records found in dataset.")

    feature_cols = PRE_MATCH_FEATURES
    X_raw = df[feature_cols]

    # Convert categorical variables to numerical using pd.get_dummies()
    X = pd.get_dummies(X_raw)
    if "timing_UNSEEN" not in X.columns:
        X["timing_UNSEEN"] = False
    train_cols = X.columns.tolist()
    known_timings = sorted(df["timing"].astype(str).unique().tolist())

    # Targets
    y_winner = df["winner"]
    y_method = df["method"]
    y_toss = df["toss"]
    y_wickets = df["winner_wickets"]

    # Initialize models
    clf_winner = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    clf_method = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    clf_toss = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    reg_wickets = RandomForestRegressor(n_estimators=n_estimators, random_state=random_state)

    # Fit models
    clf_winner.fit(X, y_winner)
    clf_method.fit(X, y_method)
    clf_toss.fit(X, y_toss)
    reg_wickets.fit(X, y_wickets)

    models_bundle = {
        "clf": clf_winner,
        "reg": reg_wickets,
        "features": train_cols,
        "clf_winner": clf_winner,
        "clf_method": clf_method,
        "clf_toss": clf_toss,
        "reg_wickets": reg_wickets,
        "feature_cols": feature_cols,
        "train_cols": train_cols,
        "known_timings": known_timings,
        "match_count": len(df),
    }

    # Store in global module context for quick access
    GLOBAL_MODELS = models_bundle
    return models_bundle


def predict_match(
    home_team: str,
    away_team: str,
    toss_winner: str,
    toss_choice: str,
    timing: str,
    models: dict | None = None,
    prev_winner: str = "NONE",
    prev_method: str = "NONE",
) -> dict:
    """
    Builds a feature vector matching the training data, generates predictions for:
    - Winner (H / A)
    - Method (C / D)
    - Toss (TW / TL)
    - Wickets Lost by winning team

    Returns a dictionary with the compound pattern (e.g., 'H-D-TW'), predicted wickets,
    and individual/joint confidence probabilities.
    """
    global GLOBAL_MODELS

    # If no models bundle is passed, use the global trained models
    if models is None:
        if not GLOBAL_MODELS:
            df, _ = load_and_prepare_data()
            models = train_models(df)
        else:
            models = GLOBAL_MODELS

    clf_winner: RandomForestClassifier = models["clf_winner"]
    clf_method: RandomForestClassifier = models["clf_method"]
    clf_toss: RandomForestClassifier = models["clf_toss"]
    reg_wickets: RandomForestRegressor = models["reg_wickets"]
    train_cols: list[str] = models["train_cols"]
    known_timings: list[str] = models.get("known_timings", [])

    # Map unknown/unplayed timings to the "UNSEEN" bucket
    is_unseen_timing = timing not in known_timings and f"timing_{timing}" not in train_cols
    model_timing = "UNSEEN" if is_unseen_timing else timing

    # Build 1-row DataFrame for input features
    input_df = pd.DataFrame([{
        "home_team": home_team,
        "away_team": away_team,
        "toss_winner": toss_winner,
        "toss_choice": toss_choice,
        "timing": model_timing,
        "prev_winner": prev_winner,
        "prev_method": prev_method,
    }])

    # One-hot encode and reindex to guarantee identical columns to training matrix
    input_encoded = pd.get_dummies(input_df).reindex(columns=train_cols, fill_value=0)

    # 1. Predict Winner
    pred_w = clf_winner.predict(input_encoded)[0]
    prob_w_arr = clf_winner.predict_proba(input_encoded)[0]
    classes_w = list(clf_winner.classes_)
    w_probs = {cls: float(prob) for cls, prob in zip(classes_w, prob_w_arr)}
    conf_w = float(w_probs[pred_w])

    # 2. Predict Method
    pred_m = clf_method.predict(input_encoded)[0]
    prob_m_arr = clf_method.predict_proba(input_encoded)[0]
    classes_m = list(clf_method.classes_)
    m_probs = {cls: float(prob) for cls, prob in zip(classes_m, prob_m_arr)}
    conf_m = float(m_probs[pred_m])

    # 3. Predict Toss
    pred_t = clf_toss.predict(input_encoded)[0]
    prob_t_arr = clf_toss.predict_proba(input_encoded)[0]
    classes_t = list(clf_toss.classes_)
    t_probs = {cls: float(prob) for cls, prob in zip(classes_t, prob_t_arr)}
    conf_t = float(t_probs[pred_t])

    # 4. Predict Wickets Lost
    pred_wickets = float(reg_wickets.predict(input_encoded)[0])

    # Compound Pattern & Joint Confidence
    compound_pattern = f"{pred_w}-{pred_m}-{pred_t}"
    joint_confidence = float(conf_w * conf_m * conf_t)

    result = {
        "compound_pattern": compound_pattern,
        "predicted_pattern": compound_pattern,
        "winner": pred_w,
        "method": pred_m,
        "toss": pred_t,
        "predicted_wickets": round(pred_wickets, 2),
        "winner_confidence": round(conf_w, 4),
        "method_confidence": round(conf_m, 4),
        "toss_confidence": round(conf_t, 4),
        "compound_confidence": round(joint_confidence, 4),
        "winner_probabilities": {k: round(v, 4) for k, v in w_probs.items()},
        "method_probabilities": {k: round(v, 4) for k, v in m_probs.items()},
        "toss_probabilities": {k: round(v, 4) for k, v in t_probs.items()},
        "is_unseen_timing": is_unseen_timing,
        "inputs": {
            "home_team": home_team,
            "away_team": away_team,
            "toss_winner": toss_winner,
            "toss_choice": toss_choice,
            "timing": timing,
            "prev_winner": prev_winner,
            "prev_method": prev_method,
        },
    }
    return result


def train_macro_model(
    df: pd.DataFrame,
    n_estimators: int = 100,
    random_state: int = 42,
) -> dict:
    """
    Trains Model 4 (Macro Teams) on pre-match features (home_team, away_team, timing, ao)
    to predict the compound macro pattern [C1/D1]-[TW1/TL1]-[W/L].
    """
    if df.empty:
        raise ValueError("No macro team match records found in dataset.")

    X_raw = df[MACRO_FEATURES]
    X = pd.get_dummies(X_raw)
    if "timing_UNSEEN" not in X.columns:
        X["timing_UNSEEN"] = False
    train_cols = X.columns.tolist()
    known_timings = sorted(df["timing"].astype(str).unique().tolist())

    clf = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    clf.fit(X, df["macro_pattern"])

    return {
        "clf": clf,
        "reg": None,
        "features": train_cols,
        "train_cols": train_cols,
        "known_timings": known_timings,
        "match_count": len(df),
    }


def predict_macro_match(
    home_team: str,
    away_team: str,
    toss_winner: str,
    toss_choice: str,
    timing: str,
    model_bundle: dict,
    prev_winner: str = "NONE",
    prev_method: str = "NONE",
) -> dict:
    """Generates a prediction from Model 4 (Macro Teams)."""
    clf: RandomForestClassifier = model_bundle["clf"]
    train_cols: list[str] = model_bundle["features"]
    known_timings: list[str] = model_bundle.get("known_timings", [])

    is_unseen_timing = timing not in known_timings and f"timing_{timing}" not in train_cols
    model_timing = "UNSEEN" if is_unseen_timing else timing

    # Derive Home team's Batting First ('A') vs Bowling First ('O') role
    home_bats_first = (
        (toss_winner == home_team and toss_choice == "Bat")
        or (toss_winner == away_team and toss_choice == "Bowl")
    )
    ao = "A" if home_bats_first else "O"

    input_df = pd.DataFrame([{
        "home_team": home_team,
        "away_team": away_team,
        "timing": model_timing,
        "ao": ao,
        "prev_winner": prev_winner,
        "prev_method": prev_method,
    }])
    input_encoded = pd.get_dummies(input_df).reindex(columns=train_cols, fill_value=0)

    pred_pattern = clf.predict(input_encoded)[0]
    prob_arr = clf.predict_proba(input_encoded)[0]
    classes = list(clf.classes_)
    probs = {cls: round(float(p), 4) for cls, p in zip(classes, prob_arr)}
    conf = float(probs[pred_pattern])

    parts = pred_pattern.split("-")
    return {
        "compound_pattern": pred_pattern,
        "cd": parts[0] if len(parts) > 0 else "",
        "twtl": parts[1] if len(parts) > 1 else "",
        "wl": parts[2] if len(parts) > 2 else "",
        "ao": ao,
        "confidence": round(conf, 4),
        "probabilities": probs,
        "is_unseen_timing": is_unseen_timing,
    }


def train_all_models(
    paths: dict[str, str] | None = None,
    n_estimators: int = 100,
    random_state: int = 42,
) -> dict[str, dict]:
    """
    Trains all four independent models:
      1. master:       Master WICKET DECISION.txt
      2. time:         WICKET DECISION\\TIME directory
      3. wicket_teams: WICKET DECISION\\TEAMS directory
      4. macro_teams:  Outer TEAMS directory (10-column macro format)
    Gracefully marks any missing or empty dataset as 'Offline' without crashing.
    Returns a dictionary of model bundles keyed by model name.
    """
    target_paths = paths or CPL_ENSEMBLE_PATHS
    bundles: dict[str, dict] = {}
    all_timings: set[str] = set()
    upcoming_fixtures: dict[tuple[str, str], str] = {}

    loaders_and_trainers = [
        ("master", load_and_prepare_data, train_models),
        ("time", load_wicket_directory, train_models),
        ("wicket_teams", load_wicket_directory, train_models),
        ("macro_teams", load_macro_directory, train_macro_model),
    ]

    online_count = 0
    for key, loader_fn, trainer_fn in loaders_and_trainers:
        path = target_paths.get(key, "")
        try:
            df, timings = loader_fn(path)
            bundle = trainer_fn(df, n_estimators=n_estimators, random_state=random_state)
            bundle["status"] = "Online"
            bundle["timings"] = timings
            bundles[key] = bundle
            all_timings.update(timings)
            if key == "master":
                upcoming_fixtures.update(df.attrs.get("upcoming_fixtures", {}))
            elif not upcoming_fixtures and df.attrs.get("upcoming_fixtures"):
                upcoming_fixtures.update(df.attrs.get("upcoming_fixtures", {}))
            online_count += 1
        except Exception as exc:
            bundles[key] = {
                "status": "Offline",
                "error": str(exc),
                "clf": None,
                "reg": None,
                "features": [],
                "match_count": 0,
                "timings": [],
            }

    if online_count == 0:
        first_err = bundles.get("master", {}).get("error", "All 4 data sources are missing or empty.")
        raise FileNotFoundError(first_err)

    bundles["_meta"] = {
        "timings": sorted(all_timings),
        "upcoming_fixtures": upcoming_fixtures,
    }
    return bundles


def predict_all_models(
    home_team: str,
    away_team: str,
    toss_winner: str,
    toss_choice: str,
    timing: str,
    models: dict[str, dict],
    prev_winner: str = "NONE",
    prev_method: str = "NONE",
) -> dict[str, dict]:
    """
    Runs the match setup through all four trained models ('master', 'time',
    'wicket_teams', 'macro_teams') and returns a dictionary of predictions.
    """
    results = {}
    for key in ("master", "time", "wicket_teams"):
        bundle = models.get(key)
        if not bundle or bundle.get("status") == "Offline" or bundle.get("clf") is None:
            results[key] = {
                "status": "Offline",
                "error": (bundle or {}).get("error", "Model offline"),
            }
        else:
            pred = predict_match(
                home_team=home_team,
                away_team=away_team,
                toss_winner=toss_winner,
                toss_choice=toss_choice,
                timing=timing,
                models=bundle,
                prev_winner=prev_winner,
                prev_method=prev_method,
            )
            pred["status"] = "Online"
            results[key] = pred

    macro_bundle = models.get("macro_teams")
    if not macro_bundle or macro_bundle.get("status") == "Offline" or macro_bundle.get("clf") is None:
        results["macro_teams"] = {
            "status": "Offline",
            "error": (macro_bundle or {}).get("error", "Model offline"),
        }
    else:
        pred_macro = predict_macro_match(
            home_team=home_team,
            away_team=away_team,
            toss_winner=toss_winner,
            toss_choice=toss_choice,
            timing=timing,
            model_bundle=macro_bundle,
            prev_winner=prev_winner,
            prev_method=prev_method,
        )
        pred_macro["status"] = "Online"
        results["macro_teams"] = pred_macro

    return results


if __name__ == "__main__":
    print("=" * 70)
    print("CRICKET 4-MODEL ENSEMBLE PREDICTION ENGINE (CPL)")
    print("=" * 70)
    print("\nIPL ensemble_paths:", TOURNAMENTS["IPL"]["ensemble_paths"])

    print("\n[1/2] Loading datasets and training all 4 models...")
    try:
        ensemble_models = train_all_models()
    except FileNotFoundError as err:
        print(f"      Error: {err}")
        exit(1)

    for model_name in ("master", "time", "wicket_teams", "macro_teams"):
        bundle = ensemble_models[model_name]
        print(
            f"      - {model_name:13}: {bundle['match_count']:4d} rows | "
            f"{len(bundle['features']):2d} features ({bundle.get('status', 'Online')})"
        )

    sim_home = "BR"
    sim_away = "GAW"
    sim_toss_winner = "BR"
    sim_toss_choice = "Bat"
    sim_timing = "0630"
    sim_prev_winner = "A"
    sim_prev_method = "C"

    print("\n[2/2] Simulating 4-model ensemble prediction:")
    print(f"      Fixture: {sim_home} (Home) vs {sim_away} (Away) | Timing: {sim_timing}")
    print(f"      Toss:    {sim_toss_winner} won toss & chose {sim_toss_choice}")
    print(f"      Prev:    prev_winner={sim_prev_winner}, prev_method={sim_prev_method}")
    print("-" * 70)

    preds = predict_all_models(
        home_team=sim_home,
        away_team=sim_away,
        toss_winner=sim_toss_winner,
        toss_choice=sim_toss_choice,
        timing=sim_timing,
        models=ensemble_models,
        prev_winner=sim_prev_winner,
        prev_method=sim_prev_method,
    )

    for key in ("master", "time", "wicket_teams"):
        p = preds[key]
        print(
            f"  [{key.upper():12}] Pattern: {p['compound_pattern']} | "
            f"Wickets: {p['predicted_wickets']:.2f} | "
            f"Joint Conf: {p['compound_confidence'] * 100:.2f}% "
            f"(W:{p['winner_confidence']*100:.1f}%, M:{p['method_confidence']*100:.1f}%, T:{p['toss_confidence']*100:.1f}%)"
        )

    mp = preds["macro_teams"]
    print(
        f"  [{'MACRO_TEAMS':12}] Pattern: {mp['compound_pattern']} (A/O={mp['ao']}) | "
        f"Conf: {mp['confidence'] * 100:.2f}%"
    )
    print("=" * 70)
