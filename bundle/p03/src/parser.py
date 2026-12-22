"""Parser for Patterns.txt and WICKET DECISION.txt."""

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.models import OUTCOME_SPECS, MatchRecord


FIXTURE_RE = re.compile(r"^([A-Z0-9]+)-([A-Z0-9]+)\((\d+)\)$")


def parse_fixture(fixture: str) -> Tuple[str, str, str]:
    """Parse 'BR-SLK(1230)' -> ('BR', 'SLK', '1230')."""
    m = FIXTURE_RE.match(fixture.strip())
    if m:
        return m.group(1), m.group(2), m.group(3)
    # Fallback
    if "(" in fixture and "-" in fixture:
        teams_part, rest = fixture.split("(", 1)
        time_str = rest.rstrip(")")
        h, a = teams_part.split("-", 1)
        return h.strip(), a.strip(), time_str.strip()
    return "", "", ""


def _extract_wd_code(parts: List[str]) -> str:
    for p in reversed(parts):
        token = p.strip()
        if token in OUTCOME_SPECS:
            return token
        # Handle concatenated score+code edge cases like '128/2(12.5)H-C-TW'
        for code in OUTCOME_SPECS:
            if token.endswith(code):
                return code
    return ""


def load_dataset(
    patterns_path: Path,
    wd_path: Path,
) -> Tuple[List[MatchRecord], List[MatchRecord], List[str]]:
    """
    Load completed and upcoming matches from Patterns.txt and WICKET DECISION.txt.
    Returns (completed_matches, upcoming_matches, sorted_team_list).
    """
    if not patterns_path.exists():
        raise FileNotFoundError(f"Patterns.txt not found: {patterns_path}")

    wd_map: Dict[int, str] = {}
    if wd_path.exists():
        with open(wd_path, "r", encoding="utf-8", errors="ignore") as f:
            for raw in f:
                line = raw.strip()
                if not line or not line[0].isdigit():
                    continue
                parts = line.split("\t")
                try:
                    seq = int(parts[0].split()[0])
                except (ValueError, IndexError):
                    continue
                code = _extract_wd_code(parts)
                if code:
                    wd_map[seq] = code

    completed: List[MatchRecord] = []
    upcoming: List[MatchRecord] = []
    teams = set()

    with open(patterns_path, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.rstrip("\r\n")
            stripped = line.strip()
            if not stripped or not stripped[0].isdigit():
                continue

            parts = line.split("\t")
            first = parts[0].strip().split()
            if len(first) < 2:
                continue
            try:
                seq_num = int(first[0])
            except ValueError:
                continue
            match_id = first[1]

            col2 = parts[1].strip() if len(parts) > 1 else ""
            col3 = parts[2].strip() if len(parts) > 2 else ""
            col4 = parts[3].strip() if len(parts) > 3 else ""
            col5 = parts[4].strip() if len(parts) > 4 else ""
            col6 = parts[5].strip() if len(parts) > 5 else ""
            slot = parts[6].strip() if len(parts) > 6 else ""
            fixture = parts[7].strip() if len(parts) > 7 else ""
            score = parts[8].strip() if len(parts) > 8 else ""

            if not fixture:
                continue

            home, away, time_str = parse_fixture(fixture)
            if home:
                teams.add(home)
            if away:
                teams.add(away)

            wd_code = wd_map.get(seq_num, "")
            # Infer wd_code if missing in WICKET DECISION.txt
            if not wd_code and col2 and col3:
                for code, spec in OUTCOME_SPECS.items():
                    if spec.col2 == col2 and spec.col3 == col3:
                        wd_code = code
                        break

            is_done = bool(col2 and col3 and col6)
            rec = MatchRecord(
                seq_num=seq_num,
                match_id=match_id,
                slot=slot,
                fixture=fixture,
                home_team=home,
                away_team=away,
                time_str=time_str,
                col2=col2,
                col3=col3,
                col4=col4,
                col5=col5,
                col6=col6,
                score=score,
                wd_code=wd_code,
                is_completed=is_done,
            )
            if is_done:
                completed.append(rec)
            else:
                upcoming.append(rec)

    completed.sort(key=lambda m: m.seq_num)
    upcoming.sort(key=lambda m: m.seq_num)
    return completed, upcoming, sorted(teams)
