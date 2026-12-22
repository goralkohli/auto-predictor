"""Safe match result recorder with automatic timestamped backups."""

from datetime import datetime
from pathlib import Path
import shutil
from typing import Optional, Tuple

from src.models import OUTCOME_SPECS


def _backup_file(path: Path, backup_dir: Path) -> Path:
    backup_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = backup_dir / f"{path.stem}_{ts}{path.suffix}"
    shutil.copy2(path, dest)
    return dest


def record_match_result(
    patterns_path: Path,
    wd_path: Path,
    seq_num: int,
    match_id: str,
    slot: str,
    fixture: str,
    score: str,
    wd_code: str,
    backup_dir: Optional[Path] = None,
) -> Tuple[Path, Path]:
    """
    Update (or append) a match result in both Patterns.txt and WICKET DECISION.txt.
    Creates timestamped backups before modifying either file.
    Returns (patterns_backup_path, wd_backup_path).
    """
    if wd_code not in OUTCOME_SPECS:
        raise ValueError(f"Unknown outcome code: {wd_code!r}")
    spec = OUTCOME_SPECS[wd_code]
    score_clean = score.strip()
    if not score_clean:
        raise ValueError("Score cannot be empty.")

    bdir = backup_dir or (patterns_path.parent / "backups")
    p_bak = _backup_file(patterns_path, bdir)
    w_bak = _backup_file(wd_path, bdir)

    prefix = f"{seq_num:02d} {match_id}"
    new_patterns_line = (
        f"{prefix}\t{spec.col2}\t{spec.col3}\t{spec.col4}\t{spec.col5}\t{spec.col6}\t"
        f"{slot}\t{fixture}\t{score_clean}"
    )
    sep = "\t\t" if len(score_clean) < 16 else "\t"
    new_wd_line = f"{prefix}\t{fixture}\t{score_clean}{sep}{spec.wd_code}"

    _upsert_line(patterns_path, seq_num, new_patterns_line)
    _upsert_line(wd_path, seq_num, new_wd_line)

    return p_bak, w_bak


def _upsert_line(file_path: Path, seq_num: int, new_line: str) -> None:
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.read().splitlines()

    replaced = False
    out_lines = []
    for line in lines:
        stripped = line.strip()
        if stripped and stripped[0].isdigit():
            try:
                cur_seq = int(stripped.split("\t")[0].split()[0])
                if cur_seq == seq_num:
                    out_lines.append(new_line)
                    replaced = True
                    continue
            except (ValueError, IndexError):
                pass
        out_lines.append(line)

    if not replaced:
        out_lines.append(new_line)

    with open(file_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out_lines))
