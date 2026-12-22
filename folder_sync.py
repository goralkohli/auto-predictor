"""Safe auto-sync of TEAMS and WICKET DECISION subfolders from PATTERNS.txt + WICKET DECISION.txt."""

import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple


_DATA_ROOT = Path(__file__).resolve().parent / "bundle" / "data"

LEAGUE_FOLDER_CONFIG = {
    "IPL": {
        "patterns_path": _DATA_ROOT / "IPL" / "1.01 PATTERNS.txt",
        "wd_path": _DATA_ROOT / "IPL" / "1.01 WICKET DECISION" / "WICKET DECISIONS.txt",
        "teams_dir": _DATA_ROOT / "IPL" / "1.01 TEAMS",
        "wd_dir": _DATA_ROOT / "IPL" / "1.01 WICKET DECISION",
    },
    "CPL": {
        "patterns_path": _DATA_ROOT / "CPL" / "Patterns.txt",
        "wd_path": _DATA_ROOT / "CPL" / "WICKET DECISION" / "WICKET DECISION.txt",
        "teams_dir": _DATA_ROOT / "CPL" / "TEAMS",
        "wd_dir": _DATA_ROOT / "CPL" / "WICKET DECISION",
    },
    "INT": {
        "patterns_path": _DATA_ROOT / "INT" / "PATTERNS.txt",
        "wd_path": _DATA_ROOT / "INT" / "WICKET DECISIONS" / "WICKET DECISIONS.txt",
        "teams_dir": _DATA_ROOT / "INT" / "TEAMS",
        "wd_dir": _DATA_ROOT / "INT" / "WICKET DECISIONS",
    },
}


def _sort_key_match_id(match_id: str) -> Tuple[int, int, int, int]:
    try:
        dd = int(match_id[0:2])
        mm = int(match_id[2:4])
        yy = int(match_id[4:6])
        seq = int(match_id[6:8])
        return (yy, mm, dd, seq)
    except Exception:
        return (0, 0, 0, 0)


def _format_month_grouped(lines: List[str], match_ids: List[str], header: Optional[str] = None) -> str:
    out: List[str] = []
    if header:
        out.append(header)
    prev_m = None
    for line, mid in zip(lines, match_ids):
        mm = mid[2:4] if len(mid) >= 4 else ""
        if prev_m is not None and mm != prev_m:
            out.append("")
        out.append(line)
        prev_m = mm
    return "\n".join(out) + ("\n" if out else "")


def _format_home_away(
    home_items: List[Tuple[str, str]],
    away_items: List[Tuple[str, str]],
    away_label: str = "AWAY:",
) -> str:
    parts: List[str] = []
    if home_items:
        parts.append(_format_month_grouped([x[0] for x in home_items], [x[1] for x in home_items], "HOME:").rstrip("\n"))
    else:
        parts.append("HOME:")
    parts.append("")
    if away_items:
        parts.append(
            _format_month_grouped([x[0] for x in away_items], [x[1] for x in away_items], away_label).rstrip("\n")
        )
    else:
        parts.append(away_label)
    return "\n".join(parts) + "\n"


def _write_if_changed(path: Path, content: str) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = path.read_text(encoding="utf-8", errors="replace")
        if old == content:
            return False
    path.write_text(content, encoding="utf-8")
    return True


def sync_league_folders(league: str, load_dataset_fn) -> Dict:
    """
    Rebuild derived TEAMS and WICKET DECISION subfolder files from PATTERNS.txt + WICKET DECISION.txt.
    Never modifies PATTERNS.txt, WICKET DECISION.txt, or EXTRA folders.
    """
    cfg = LEAGUE_FOLDER_CONFIG[league]
    completed, _, teams = load_dataset_fn(cfg["patterns_path"], cfg["wd_path"])
    completed = sorted(completed, key=lambda m: _sort_key_match_id(m.match_id))

    teams_dir = cfg["teams_dir"]
    wd_dir = cfg["wd_dir"]
    wd_teams_dir = wd_dir / "TEAMS"
    wd_time_dir = wd_dir / "TIME"
    files_updated = 0

    # ------------------------------------------------------------------
    # 1. TEAMS/<TEAM>/...
    # ------------------------------------------------------------------
    for team in teams:
        t_root = teams_dir / team
        all_items: List[Tuple[str, str]] = []
        home_items: List[Tuple[str, str, object, str, str]] = []  # (line, mid, m, ao, wl)
        away_items: List[Tuple[str, str, object, str, str]] = []

        for m in completed:
            if m.home_team != team and m.away_team != team:
                continue
            spec = m.spec
            if not spec:
                continue
            is_home = (m.home_team == team)
            won = (spec.match_winner == "HOME") if is_home else (spec.match_winner == "AWAY")
            bat_first = (spec.bat_first == "HOME") if is_home else (spec.bat_first == "AWAY")
            wl = "W" if won else "L"
            ao = "A" if bat_first else "O"
            line = (
                f"{m.match_id}\t{m.col2}\t{m.col3}\t{m.col4}\t{m.col5}\t"
                f"{m.col6}\t{m.slot}\t{m.fixture}\t{wl}\t{ao}"
            )
            all_items.append((line, m.match_id))
            if is_home:
                home_items.append((line, m.match_id, m, ao, wl))
            else:
                away_items.append((line, m.match_id, m, ao, wl))

        # <TEAM> ALL.txt
        if _write_if_changed(
            t_root / f"{team} ALL.txt",
            _format_month_grouped([x[0] for x in all_items], [x[1] for x in all_items], "ALL:"),
        ):
            files_updated += 1

        # <TEAM>/<TEAM>.txt, A.txt, O.txt
        sep = "AWAY:" + ("-" * 84)
        if _write_if_changed(
            t_root / team / f"{team}.txt",
            _format_home_away([(x[0], x[1]) for x in home_items], [(x[0], x[1]) for x in away_items], sep),
        ):
            files_updated += 1
        if _write_if_changed(
            t_root / team / "A.txt",
            _format_home_away(
                [(x[0], x[1]) for x in home_items if x[3] == "A"],
                [(x[0], x[1]) for x in away_items if x[3] == "A"],
                sep,
            ),
        ):
            files_updated += 1
        if _write_if_changed(
            t_root / team / "O.txt",
            _format_home_away(
                [(x[0], x[1]) for x in home_items if x[3] == "O"],
                [(x[0], x[1]) for x in away_items if x[3] == "O"],
                sep,
            ),
        ):
            files_updated += 1

        # T-<TIME>/...
        timings = sorted({m.time_str for m in completed if m.time_str and (m.home_team == team or m.away_team == team)})
        for tstr in timings:
            t_folder = t_root / f"T-{tstr}"
            h_t = [(x[0], x[1]) for x in home_items if x[2].time_str == tstr]
            a_t = [(x[0], x[1]) for x in away_items if x[2].time_str == tstr]
            if _write_if_changed(t_folder / f"T-{tstr}.txt", _format_home_away(h_t, a_t, sep)):
                files_updated += 1
            if _write_if_changed(
                t_folder / "A.txt",
                _format_home_away(
                    [(x[0], x[1]) for x in home_items if x[2].time_str == tstr and x[3] == "A"],
                    [(x[0], x[1]) for x in away_items if x[2].time_str == tstr and x[3] == "A"],
                    sep,
                ),
            ):
                files_updated += 1
            if _write_if_changed(
                t_folder / "O.txt",
                _format_home_away(
                    [(x[0], x[1]) for x in home_items if x[2].time_str == tstr and x[3] == "O"],
                    [(x[0], x[1]) for x in away_items if x[2].time_str == tstr and x[3] == "O"],
                    sep,
                ),
            ):
                files_updated += 1

        # TW-TL and TL-TW
        h_tw = [x for x in home_items if x[2].spec.toss_winner == "HOME"]
        a_tw = [x for x in away_items if x[2].spec.toss_winner == "AWAY"]
        h_tl = [x for x in home_items if x[2].spec.toss_winner == "AWAY"]
        a_tl = [x for x in away_items if x[2].spec.toss_winner == "HOME"]

        for sub_name, h_sub, a_sub in [("TW-TL", h_tw, a_tw), ("TL-TW", h_tl, a_tl)]:
            sub_dir = t_root / sub_name
            if _write_if_changed(
                sub_dir / f"{sub_name}.txt",
                _format_home_away([(x[0], x[1]) for x in h_sub], [(x[0], x[1]) for x in a_sub], sep),
            ):
                files_updated += 1
            if _write_if_changed(
                sub_dir / "A.txt",
                _format_home_away(
                    [(x[0], x[1]) for x in h_sub if x[3] == "A"],
                    [(x[0], x[1]) for x in a_sub if x[3] == "A"],
                    sep,
                ),
            ):
                files_updated += 1
            if _write_if_changed(
                sub_dir / "O.txt",
                _format_home_away(
                    [(x[0], x[1]) for x in h_sub if x[3] == "O"],
                    [(x[0], x[1]) for x in a_sub if x[3] == "O"],
                    sep,
                ),
            ):
                files_updated += 1

        # VS-<OPP>.txt
        opps = sorted({t for t in teams if t != team})
        for opp in opps:
            h_vs = [(x[0], x[1]) for x in home_items if x[2].away_team == opp]
            a_vs = [(x[0], x[1]) for x in away_items if x[2].home_team == opp]
            if h_vs or a_vs:
                if _write_if_changed(t_root / f"VS-{opp}.txt", _format_home_away(h_vs, a_vs, sep)):
                    files_updated += 1

    # ------------------------------------------------------------------
    # 2. WICKET DECISION/TIME/ and WICKET DECISION/TEAMS/
    # ------------------------------------------------------------------
    wd_completed = [m for m in completed if m.wd_code and m.score]
    all_timings = sorted({m.time_str for m in wd_completed if m.time_str})
    for tstr in all_timings:
        items = [(m.format_wd_line(), m.match_id) for m in wd_completed if m.time_str == tstr]
        if _write_if_changed(
            wd_time_dir / f"T-{tstr}" / f"T-{tstr}.txt",
            _format_month_grouped([x[0] for x in items], [x[1] for x in items]),
        ):
            files_updated += 1

    h_wd = [(m.format_wd_line(), m.match_id) for m in wd_completed if m.wd_code.startswith("H-")]
    a_wd = [(m.format_wd_line(), m.match_id) for m in wd_completed if m.wd_code.startswith("A-")]
    if _write_if_changed(wd_time_dir / "H.txt", _format_month_grouped([x[0] for x in h_wd], [x[1] for x in h_wd])):
        files_updated += 1
    if _write_if_changed(wd_time_dir / "A.txt", _format_month_grouped([x[0] for x in a_wd], [x[1] for x in a_wd])):
        files_updated += 1

    for team in teams:
        wt_root = wd_teams_dir / team
        t_wd = [m for m in wd_completed if m.home_team == team or m.away_team == team]
        all_t_wd = [(m.format_wd_line(), m.match_id) for m in t_wd]
        h_t_wd = [(m.format_wd_line(), m.match_id) for m in t_wd if m.wd_code.startswith("H-")]
        a_t_wd = [(m.format_wd_line(), m.match_id) for m in t_wd if m.wd_code.startswith("A-")]
        if _write_if_changed(wt_root / team / f"{team}.txt", _format_month_grouped([x[0] for x in all_t_wd], [x[1] for x in all_t_wd])):
            files_updated += 1
        if _write_if_changed(wt_root / team / "H.txt", _format_month_grouped([x[0] for x in h_t_wd], [x[1] for x in h_t_wd])):
            files_updated += 1
        if _write_if_changed(wt_root / team / "A.txt", _format_month_grouped([x[0] for x in a_t_wd], [x[1] for x in a_t_wd])):
            files_updated += 1

    return {
        "league": league,
        "teams_synced": len(teams),
        "matches_processed": len(completed),
        "files_updated": files_updated,
    }
