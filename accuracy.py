"""Accuracy calculator (Total + Monday-Sunday Weekly) for SRL Predictor logs."""

import datetime
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple


DATE_LINE_RE = re.compile(r"^(\d{8})\b")


def parse_match_date(match_id: str) -> Optional[datetime.date]:
    """Parse DDMMYYNN -> datetime.date(2000+YY, MM, DD)."""
    if len(match_id) < 6 or not match_id[:6].isdigit():
        return None
    try:
        dd = int(match_id[0:2])
        mm = int(match_id[2:4])
        yy = int(match_id[4:6])
        return datetime.date(2000 + yy, mm, dd)
    except ValueError:
        return None


def week_bounds_mon_sun(d: datetime.date) -> Tuple[datetime.date, datetime.date]:
    """Return (Monday, Sunday) for the week containing date d."""
    monday = d - datetime.timedelta(days=d.weekday())
    sunday = monday + datetime.timedelta(days=6)
    return monday, sunday


def grade_token(token: str) -> Optional[bool]:
    """
    Determine if a prediction token is Correct (True), Incorrect (False), or Ungraded/Split (None).
    Clean tokens end with '-C' or '-IC' without '/'.
    """
    t = token.strip()
    if not t or t in ("N/A", "-", "T", "T-H", "T-A"):
        return None
    if "/" in t:
        return None
    if t.endswith("-IC"):
        return False
    if t.endswith("-C"):
        return True
    return None


def extract_side(token: str) -> Optional[str]:
    """Extract predicted side 'H' or 'A' from a token, or None if tie/split/NA."""
    t = token.strip()
    if not t or "/" in t or t in ("N/A", "-"):
        return None
    if t.startswith("T"):
        return None
    if t.startswith("H"):
        return "H"
    if t.startswith("A"):
        return "A"
    return None


def _make_bucket() -> Dict:
    return {"correct": 0, "incorrect": 0, "other": 0}


def _finalize_bucket(b: Dict) -> Dict:
    c = b["correct"]
    ic = b["incorrect"]
    total = c + ic
    pct = round((c / total) * 100.0, 1) if total > 0 else 0.0
    return {
        "correct": c,
        "incorrect": ic,
        "other": b["other"],
        "total": total,
        "accuracy_pct": pct,
    }


def _parse_log_rows(path: Path) -> List[Tuple[str, datetime.date, List[str]]]:
    """Return list of (match_id, date, columns_after_time_or_date) from a log file."""
    if not path.exists():
        return []
    rows = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        m = DATE_LINE_RE.match(line)
        if not m:
            continue
        match_id = m.group(1)
        d = parse_match_date(match_id)
        if d is None:
            continue
        parts = [p.strip() for p in re.split(r"\t+", line) if p.strip()]
        rows.append((match_id, d, parts))
    return rows


def compute_file_accuracy(path: Path, col_names: List[str], skip_cols: int = 2) -> Dict:
    """
    Compute overall and Monday-Sunday weekly accuracy for a log file.
    skip_cols=2 skips [match_id, time] (or [match_id] if no time column).
    """
    rows = _parse_log_rows(path)
    overall = {name: _make_bucket() for name in col_names}
    weekly = defaultdict(lambda: {name: _make_bucket() for name in col_names})

    for _, d, parts in rows:
        mon, sun = week_bounds_mon_sun(d)
        week_key = (mon, sun)
        preds = parts[skip_cols:]
        for idx, name in enumerate(col_names):
            if idx >= len(preds):
                continue
            g = grade_token(preds[idx])
            if g is True:
                overall[name]["correct"] += 1
                weekly[week_key][name]["correct"] += 1
            elif g is False:
                overall[name]["incorrect"] += 1
                weekly[week_key][name]["incorrect"] += 1
            else:
                overall[name]["other"] += 1
                weekly[week_key][name]["other"] += 1

    today = datetime.date.today()
    cur_mon, _ = week_bounds_mon_sun(today)

    weekly_list = []
    for (mon, sun) in sorted(weekly.keys(), reverse=True):
        label = f"{mon.strftime('%d %b')} - {sun.strftime('%d %b %Y')}"
        if mon == cur_mon:
            label += " (This Week)"
        weekly_list.append({
            "week_start": mon.isoformat(),
            "week_end": sun.isoformat(),
            "label": label,
            "is_current_week": (mon == cur_mon),
            "columns": {name: _finalize_bucket(weekly[(mon, sun)][name]) for name in col_names},
        })

    return {
        "file": str(path),
        "total_rows": len(rows),
        "columns": col_names,
        "overall": {name: _finalize_bucket(overall[name]) for name in col_names},
        "weekly": weekly_list,
    }


def compute_league_accuracy(log_dir: Path, league: str) -> Dict:
    """Compute accuracy across all 4 log files for CPL or IPL."""
    f01 = log_dir / f"01 Cricket Data Recording {league}.txt"
    f02 = log_dir / f"02 Pattern App ML {league}.txt"
    f03 = log_dir / f"03 Pattern Predictor {league}.txt"
    f04 = log_dir / f"04 LSTM {league}.txt"
    fall = log_dir / "0-ALL-3.txt"

    acc_01 = compute_file_accuracy(f01, ["MAIN"], skip_cols=2)
    acc_02 = compute_file_accuracy(f02, ["MASTER", "TIME", "WICKETS", "MACRO"], skip_cols=1)
    acc_03 = compute_file_accuracy(
        f03,
        ["MAIN", "EXACT_TWINS", "H2H", "SLOT_TOSS", "ROLE_SPLITS", "ELO", "RECENT_FORM"],
        skip_cols=1,
    )
    acc_04 = compute_file_accuracy(f04, ["MAIN"], skip_cols=2)
    acc_all = compute_file_accuracy(fall, ["01", "02", "03"], skip_cols=2)

    # Also compute All-3-Agree accuracy from 0-ALL-3.txt
    agree_overall = _make_bucket()
    agree_weekly = defaultdict(_make_bucket)
    for _, d, parts in _parse_log_rows(fall):
        preds = parts[2:]
        if len(preds) < 3:
            continue
        sides = [extract_side(preds[0]), extract_side(preds[1]), extract_side(preds[2])]
        grades = [grade_token(preds[0]), grade_token(preds[1]), grade_token(preds[2])]
        if all(s is not None for s in sides) and len(set(sides)) == 1:
            g = grades[0]
            mon, sun = week_bounds_mon_sun(d)
            if g is True:
                agree_overall["correct"] += 1
                agree_weekly[(mon, sun)]["correct"] += 1
            elif g is False:
                agree_overall["incorrect"] += 1
                agree_weekly[(mon, sun)]["incorrect"] += 1

    today = datetime.date.today()
    cur_mon, _ = week_bounds_mon_sun(today)
    agree_weekly_list = []
    for (mon, sun) in sorted(agree_weekly.keys(), reverse=True):
        label = f"{mon.strftime('%d %b')} - {sun.strftime('%d %b %Y')}"
        if mon == cur_mon:
            label += " (This Week)"
        agree_weekly_list.append({
            "week_start": mon.isoformat(),
            "week_end": sun.isoformat(),
            "label": label,
            "is_current_week": (mon == cur_mon),
            **_finalize_bucket(agree_weekly[(mon, sun)]),
        })

    return {
        "league": league,
        "summary": {
            "01_cricket_analytics": acc_01["overall"]["MAIN"],
            "02_pattern_ml_master": acc_02["overall"]["MASTER"],
            "03_pattern_predictor_main": acc_03["overall"]["MAIN"],
            "04_lstm": acc_04["overall"]["MAIN"],
            "all_3_agree": _finalize_bucket(agree_overall),
        },
        "all_3_agree_weekly": agree_weekly_list,
        "files": {
            "0-ALL-3": acc_all,
            "01": acc_01,
            "02": acc_02,
            "03": acc_03,
            "04": acc_04,
        },
    }


def format_accuracy_report(acc: Dict) -> str:
    """Format a clean text report with Overall Total % and Weekly (Mon-Sun) %."""
    league = acc["league"]
    s = acc["summary"]
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    def _fmt(b: Dict) -> str:
        if not b or b["total"] == 0:
            return "  -   (0C / 0IC)"
        return f"{b['accuracy_pct']:5.1f}% ({b['correct']}C / {b['incorrect']}IC / {b['total']} Total)"

    is_int = (league == "INT")
    lbl_01 = "Markov Chain" if is_int else "01 Cricket Analytics"
    lbl_02 = "02 Pattern App ML (Master)"
    lbl_03 = "Pattern Predictor (Main)" if is_int else "03 Pattern Predictor (Main)"
    lbl_04 = "04 LSTM"
    lbl_ag = "Both Agree (Consensus)" if is_int else "All 3 Agree (01-03)"

    lines = [
        "=" * 82,
        f"SRL UNIFIED AUTO-PREDICTOR — {league} ACCURACY REPORT",
        f"Generated: {now_str}",
        "=" * 82,
        "",
        "1. OVERALL ACCURACY (ALL GRADED PREDICTIONS)",
        "-" * 82,
        f"  {lbl_01:<27}: {_fmt(s['01_cricket_analytics'])}",
    ]
    if not is_int:
        lines.append(f"  {lbl_02:<27}: {_fmt(s['02_pattern_ml_master'])}")
    lines.append(f"  {lbl_03:<27}: {_fmt(s['03_pattern_predictor_main'])}")
    if not is_int:
        lines.append(f"  {lbl_04:<27}: {_fmt(s['04_lstm'])}")
    lines.extend([
        f"  {lbl_ag:<27}: {_fmt(s['all_3_agree'])}",
        "",
        "2. WEEKLY ACCURACY (MONDAY TO SUNDAY)",
        "-" * 82,
    ])

    f01 = {w["week_start"]: w for w in acc["files"]["01"]["weekly"]}
    f02 = {w["week_start"]: w for w in acc["files"]["02"]["weekly"]}
    f03 = {w["week_start"]: w for w in acc["files"]["03"]["weekly"]}
    f04 = {w["week_start"]: w for w in acc["files"]["04"]["weekly"]}
    fag = {w["week_start"]: w for w in acc["all_3_agree_weekly"]}

    all_weeks = sorted(set(f01) | set(f02) | set(f03) | set(f04) | set(fag), reverse=True)
    if not all_weeks:
        lines.append("  No graded predictions recorded yet.")
    else:
        for ws in all_weeks:
            label = (f01.get(ws) or f02.get(ws) or f03.get(ws) or f04.get(ws) or fag.get(ws))["label"]
            b01 = f01[ws]["columns"]["MAIN"] if ws in f01 else None
            b02 = f02[ws]["columns"]["MASTER"] if ws in f02 else None
            b03 = f03[ws]["columns"]["MAIN"] if ws in f03 else None
            b04 = f04[ws]["columns"]["MAIN"] if ws in f04 else None
            bag = fag.get(ws)
            lines.append(f"  Week: {label}")
            lines.append(f"    {lbl_01:<27}: {_fmt(b01)}")
            if not is_int:
                lines.append(f"    {lbl_02:<27}: {_fmt(b02)}")
            lines.append(f"    {lbl_03:<27}: {_fmt(b03)}")
            if not is_int:
                lines.append(f"    {lbl_04:<27}: {_fmt(b04)}")
            lines.append(f"    {lbl_ag:<27}: {_fmt(bag)}")
            lines.append("")

    lines.append("=" * 82)
    return "\n".join(lines) + "\n"


def write_accuracy_report(log_dir: Path, league: str) -> Path:
    """Compute accuracy and write ACCURACY_REPORT.txt inside log_dir."""
    log_dir.mkdir(parents=True, exist_ok=True)
    acc = compute_league_accuracy(log_dir, league)
    report_path = log_dir / "ACCURACY_REPORT.txt"
    report_path.write_text(format_accuracy_report(acc), encoding="utf-8")
    return report_path
