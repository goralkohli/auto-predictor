"""Automatic IPL SRL Toss Watcher using Sportradar's public JSON feed."""

import datetime
import json
import re
import smtplib
import urllib.request
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from email_notifier import load_email_config


EVENTS_URL = "https://lsc.fn.sportradar.com/common/en/Etc:UTC/cricket/get_events/"
SCORECARD_URL = "https://lsc.fn.sportradar.com/common/en/Etc:UTC/cricket/get_scorecard/{}"
WATCHED_PATH = Path(__file__).resolve().parent / "logs" / "IPL" / "srl_watched.json"

SPORTRADAR_TEAM_MAP = {
    "Chennai Super Kings SRL": "CSK",
    "Delhi Capitals SRL": "DC",
    "Gujarat Titans SRL": "GT",
    "Kolkata Knight Riders SRL": "KKR",
    "Lucknow Super Giants SRL": "LSG",
    "Mumbai Indians SRL": "MI",
    "Punjab Kings SRL": "PBKS",
    "Rajasthan Royals SRL": "RR",
    "Royal Challengers Bangalore SRL": "RCB",
    "Royal Challengers Bengaluru SRL": "RCB",
    "Sunrisers Hyderabad SRL": "SRH",
}

TOSS_SHORT_MAP = {
    "CSK": "CSK",
    "DC": "DC",
    "GT": "GT",
    "KKR": "KKR",
    "LSG": "LSG",
    "MI": "MI",
    "PBKS": "PBKS",
    "PK": "PBKS",
    "RR": "RR",
    "RCB": "RCB",
    "SRH": "SRH",
}


def _fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _load_watched() -> Dict[str, dict]:
    if not WATCHED_PATH.exists():
        return {}
    try:
        return json.loads(WATCHED_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_watched(data: Dict[str, dict]) -> None:
    WATCHED_PATH.parent.mkdir(parents=True, exist_ok=True)
    WATCHED_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _ist_date_and_slot(utc_iso: str) -> Tuple[datetime.date, str, str]:
    """Convert UTC ISO '2026-12-22T03:00:00Z' -> (IST date, HHMM time_str, slot '01'..'04')."""
    dt_utc = datetime.datetime.fromisoformat(utc_iso.replace("Z", "+00:00"))
    dt_ist = dt_utc + datetime.timedelta(hours=5, minutes=30)
    hhmm = dt_ist.strftime("%H%M")
    # Map IST hour to standard IPL daily match slot
    h = dt_ist.hour
    if h < 5:
        slot = "01"
    elif h < 11:
        slot = "02"
    elif h < 17:
        slot = "03"
    else:
        slot = "04"
    return dt_ist.date(), hhmm, slot


def _parse_toss_from_scorecard(sc: dict, home_code: str, away_code: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Extract (toss_winner_side 'HOME'|'AWAY', toss_decision 'BAT'|'BOWL') from scorecard.
    """
    commentary = str(sc.get("matchCommentary", "") or "")
    innings = sc.get("innings") or []
    bat_first_code = None
    if innings:
        bf_name = innings[0].get("teamName", "")
        bat_first_code = SPORTRADAR_TEAM_MAP.get(bf_name)

    toss_winner_code = None
    toss_decision = None

    # Pattern 1: "(Toss:MI)" or "(Toss:PK)"
    m = re.search(r"\(Toss:\s*([A-Za-z]+)\)", commentary, re.IGNORECASE)
    if m:
        raw_t = m.group(1).upper()
        toss_winner_code = TOSS_SHORT_MAP.get(raw_t, raw_t)

    # Pattern 2: "<Team> won the toss and elected to bat/bowl/field"
    if not toss_winner_code:
        for full_name, code in SPORTRADAR_TEAM_MAP.items():
            short_base = full_name.replace(" SRL", "")
            if (full_name in commentary or short_base in commentary) and "toss" in commentary.lower():
                toss_winner_code = code
                break

    if "elected to bat" in commentary.lower() or "opt to bat" in commentary.lower() or "chose to bat" in commentary.lower():
        toss_decision = "BAT"
    elif "elected to bowl" in commentary.lower() or "elected to field" in commentary.lower() or "opt to field" in commentary.lower() or "chose to bowl" in commentary.lower():
        toss_decision = "BOWL"

    if toss_winner_code and not toss_decision and bat_first_code:
        toss_decision = "BAT" if toss_winner_code == bat_first_code else "BOWL"

    if not toss_winner_code or not toss_decision:
        return None, None

    if toss_winner_code == home_code:
        return "HOME", toss_decision
    if toss_winner_code == away_code:
        return "AWAY", toss_decision
    return None, None


def _send_ipl_toss_email(pred: Dict, sr_id: int, commentary: str) -> Dict:
    cfg = load_email_config()
    sender = cfg.get("sender_email", "").strip()
    app_pw = cfg.get("gmail_app_password", "").strip()
    recipient = cfg.get("recipient_email", "").strip()
    if not sender or not app_pw or not recipient:
        return {"sent": False, "reason": "Email credentials not configured."}

    base_url = cfg.get("base_url", "http://127.0.0.1:5055")
    p01 = pred["01"]["token"]
    p02 = f"{pred['02']['MASTER']} {pred['02']['TIME']} {pred['02']['WICKETS']} {pred['02']['MACRO']} (Cons: {pred['02']['short']})"
    p03 = pred["03"]["MAIN"]
    p04 = pred["04"]["token"] if pred.get("04") else "N/A"

    html = f"""
    <div style="font-family:Segoe UI,Arial,sans-serif;max-width:560px;padding:16px;border:1px solid #cbd5e1;border-radius:10px;">
      <h2 style="margin:0 0 8px 0;color:#0f172a;">[IPL SRL Toss Detected] {pred['fixture']}</h2>
      <p style="margin:4px 0;color:#475569;"><strong>Match ID:</strong> {pred['match_id']} | <strong>Toss:</strong> {pred['toss']}</p>
      <p style="margin:4px 0;color:#64748b;font-size:12px;">Sportradar ID: {sr_id} | {commentary}</p>
      <hr style="border:none;border-top:1px solid #e2e8f0;margin:12px 0;" />
      <h3 style="margin:0 0 8px 0;color:#1d4ed8;">Consensus: {pred['consensus']}</h3>
      <ul style="color:#1e293b;font-size:13px;line-height:1.6;">
        <li><strong>01 Cricket Analytics:</strong> {p01}</li>
        <li><strong>02 Pattern App ML:</strong> {p02}</li>
        <li><strong>03 Pattern Predictor:</strong> {p03}</li>
        <li><strong>04 Sequence Neural Net:</strong> {p04}</li>
      </ul>
      <div style="margin-top:14px;">
        <a href="{base_url}" style="display:inline-block;padding:10px 18px;background:#2563eb;color:#fff;text-decoration:none;border-radius:6px;font-weight:700;">Open Predictor &amp; Enter Odds</a>
      </div>
    </div>
    """
    msg = MIMEMultipart("alternative")
    msg["Subject"] = f"[IPL Toss Alert] {pred['fixture']} — {pred['consensus']}"
    msg["From"] = sender
    msg["To"] = recipient
    msg.attach(MIMEText(html, "html"))

    with smtplib.SMTP(cfg.get("smtp_host", "smtp.gmail.com"), int(cfg.get("smtp_port", 587)), timeout=15) as srv:
        srv.starttls()
        srv.login(sender, app_pw)
        srv.sendmail(sender, [recipient], msg.as_string())
    return {"sent": True, "recipient": recipient}


def check_sportradar_ipl(engine, notify: bool = True) -> Dict:
    """
    Poll Sportradar cricket/get_events/ for IPL SRL matches, inspect toss,
    run 4-model IPL prediction for newly tossed matches, and email user.
    """
    data = _fetch_json(EVENTS_URL)
    events = data.get("doc", [{}])[0].get("data", {}).get("sportEvents", [])
    ipl_events = [e for e in events if e.get("competitionInstance") == "Indian Premier League SRL"]

    watched = _load_watched()
    detected: List[Dict] = []
    emailed = 0

    for ev in ipl_events:
        sr_id = str(ev.get("premiumCricketEventId", ""))
        status = int(ev.get("status", 0))
        # Check live (1, 2) or recently ended (3) matches from today
        if status not in (1, 2, 3):
            continue

        cats = {c.get("eventCategoryType"): c.get("categoryValue") for c in ev.get("categories", [])}
        h_name = cats.get("Team1", "")
        a_name = cats.get("Team2", "")
        h_code = SPORTRADAR_TEAM_MAP.get(h_name)
        a_code = SPORTRADAR_TEAM_MAP.get(a_name)
        if not h_code or not a_code:
            continue

        d_ist, hhmm, slot = _ist_date_and_slot(ev["startDate"])
        if d_ist < datetime.date.today() - datetime.timedelta(days=1):
            continue

        sc_raw = _fetch_json(SCORECARD_URL.format(sr_id))
        sc = sc_raw.get("doc", [{}])[0].get("data", {}).get("score", {})
        toss_side, toss_dec = _parse_toss_from_scorecard(sc, h_code, a_code)
        if not toss_side or not toss_dec:
            continue

        match_id = f"{d_ist.strftime('%d%m%y')}{slot}"
        already = sr_id in watched

        if not already:
            pred = engine.predict_all(
                league="IPL",
                match_id=match_id,
                home_team=h_code,
                away_team=a_code,
                toss_winner_side=toss_side,
                toss_decision=toss_dec,
                time_str=hhmm,
                slot=slot,
                save_to_ca_db=False,
            )
            mail_res = {"sent": False, "reason": "notify=False"}
            if notify and status in (1, 2):
                mail_res = _send_ipl_toss_email(pred, int(sr_id), sc.get("matchCommentary", ""))
                if mail_res.get("sent"):
                    emailed += 1

            watched[sr_id] = {
                "match_id": match_id,
                "fixture": pred["fixture"],
                "toss": pred["toss"],
                "consensus": pred["consensus"],
                "status": status,
                "emailed": mail_res.get("sent", False),
                "checked_at": datetime.datetime.now().isoformat(),
            }
            detected.append({
                "sr_id": sr_id,
                "status": status,
                "prediction": pred,
                "email": mail_res,
            })

    if detected:
        _save_watched(watched)

    return {
        "ipl_events_found": len(ipl_events),
        "new_toss_detected": len(detected),
        "emailed": emailed,
        "detected": detected,
        "watched_count": len(watched),
    }
