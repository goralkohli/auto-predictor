"""Email Alerts & Human-in-the-Loop Bet Approval for IPL (with Night/Busy Timeout Rules)."""

import json
import os
import smtplib
import uuid
from datetime import datetime, timedelta
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Dict, List, Optional


BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "email_config.json"
PENDING_PATH = BASE_DIR / "logs" / "IPL" / "pending_approvals.json"

DEFAULT_CONFIG = {
    "recipient_email": "strungoutgamingshorts@gmail.com",
    "sender_email": "",
    "gmail_app_password": "",
    "smtp_host": "smtp.gmail.com",
    "smtp_port": 587,
    "base_url": "http://127.0.0.1:5055",
    "timeout_minutes": 10,
    # Options: "AUTO_SKIP", "AUTO_APPROVE_STRONG_ONLY"
    "timeout_mode": "AUTO_SKIP",
    "night_auto_max_stake": 1000.0,
}


def load_email_config() -> Dict:
    if not CONFIG_PATH.exists():
        CONFIG_PATH.write_text(json.dumps(DEFAULT_CONFIG, indent=2), encoding="utf-8")
        cfg = dict(DEFAULT_CONFIG)
    else:
        try:
            cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            merged = dict(DEFAULT_CONFIG)
            merged.update(cfg)
            cfg = merged
        except Exception:
            cfg = dict(DEFAULT_CONFIG)
    if os.environ.get("RENDER_EXTERNAL_URL"):
        cfg["base_url"] = os.environ["RENDER_EXTERNAL_URL"].rstrip("/")
    if os.environ.get("SENDER_EMAIL"):
        cfg["sender_email"] = os.environ["SENDER_EMAIL"]
    if os.environ.get("GMAIL_APP_PASSWORD"):
        cfg["gmail_app_password"] = os.environ["GMAIL_APP_PASSWORD"]
    if os.environ.get("RECIPIENT_EMAIL"):
        cfg["recipient_email"] = os.environ["RECIPIENT_EMAIL"]
    return cfg


def save_email_config(updates: Dict) -> Dict:
    cfg = load_email_config()
    for k in DEFAULT_CONFIG:
        if k in updates and updates[k] is not None:
            cfg[k] = updates[k]
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return cfg


def _load_pending() -> List[Dict]:
    if not PENDING_PATH.exists():
        return []
    try:
        return json.loads(PENDING_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []


def _save_pending(items: List[Dict]) -> None:
    PENDING_PATH.parent.mkdir(parents=True, exist_ok=True)
    PENDING_PATH.write_text(json.dumps(items, indent=2), encoding="utf-8")


def create_pending_approval(
    prediction: Dict,
    advice: Dict,
    home_odds: float,
    away_odds: float,
) -> Dict:
    cfg = load_email_config()
    token = uuid.uuid4().hex[:12]
    now = datetime.now()
    expires_at = now + timedelta(minutes=int(cfg.get("timeout_minutes", 10)))

    item = {
        "token": token,
        "league": prediction["league"],
        "match_id": prediction["match_id"],
        "fixture": prediction["fixture"],
        "time_str": prediction["time_str"],
        "toss": prediction["toss"],
        "home_odds": home_odds,
        "away_odds": away_odds,
        "advice": advice,
        "status": "PENDING",
        "created_at": now.isoformat(),
        "expires_at": expires_at.isoformat(),
        "resolved_by": "",
    }
    items = _load_pending()
    items.append(item)
    _save_pending(items)
    return item


def resolve_pending(token: str, action: str, resolved_by: str = "USER") -> Optional[Dict]:
    items = _load_pending()
    target = None
    for it in items:
        if it["token"] == token:
            if it["status"] == "PENDING":
                it["status"] = "APPROVED" if action.upper() == "APPROVE" else "SKIPPED"
                it["resolved_by"] = resolved_by
                it["resolved_at"] = datetime.now().isoformat()
            target = it
            break
    if target:
        _save_pending(items)
    return target


def process_expired_approvals() -> List[Dict]:
    """Apply timeout_mode (AUTO_SKIP or AUTO_APPROVE_STRONG_ONLY) to expired pending items."""
    cfg = load_email_config()
    mode = cfg.get("timeout_mode", "AUTO_SKIP")
    night_cap = float(cfg.get("night_auto_max_stake", 1000.0))
    now = datetime.now()
    items = _load_pending()
    changed = []

    for it in items:
        if it["status"] != "PENDING":
            continue
        exp = datetime.fromisoformat(it["expires_at"])
        if now < exp:
            continue

        adv = it["advice"]
        tier = adv.get("tier", "SKIP")
        stake = float(adv.get("recommended_stake", 0.0))
        if mode == "AUTO_APPROVE_STRONG_ONLY" and tier == "STRONG" and stake > 0 and stake <= night_cap:
            it["status"] = "APPROVED"
            it["resolved_by"] = "AUTO_TIMEOUT_STRONG"
        else:
            it["status"] = "SKIPPED"
            it["resolved_by"] = "AUTO_TIMEOUT_SKIP"
        it["resolved_at"] = now.isoformat()
        changed.append(it)

    if changed:
        _save_pending(items)
    return changed


def get_pending_list() -> List[Dict]:
    process_expired_approvals()
    return list(reversed(_load_pending()[-20:]))


def build_email_html(item: Dict, base_url: str) -> str:
    adv = item["advice"]
    approve_url = f"{base_url}/api/bet-approve?token={item['token']}&action=APPROVE"
    skip_url = f"{base_url}/api/bet-approve?token={item['token']}&action=SKIP"
    reasons_html = "".join(f"<li>{r}</li>" for r in adv.get("reasons", []))
    return f"""
    <div style="font-family:Segoe UI,Arial,sans-serif;max-width:560px;padding:16px;border:1px solid #cbd5e1;border-radius:10px;">
      <h2 style="margin:0 0 8px 0;color:#0f172a;">IPL Betting Alert: {item['fixture']}</h2>
      <p style="margin:4px 0;color:#475569;"><strong>Match ID:</strong> {item['match_id']} | <strong>Toss:</strong> {item['toss']}</p>
      <p style="margin:4px 0;color:#475569;"><strong>Odds:</strong> Home {item['home_odds']} / Away {item['away_odds']}</p>
      <hr style="border:none;border-top:1px solid #e2e8f0;margin:12px 0;" />
      <h3 style="margin:0 0 6px 0;color:#1d4ed8;">AI Decision: {adv['decision']}</h3>
      <p style="margin:4px 0;"><strong>Recommended Stake:</strong> {adv['recommended_stake']} ({adv['recommended_stake_pct']}% of AI bankroll) | <strong>EV:</strong> {adv['ev_pct']:+.1f}%</p>
      <ul style="color:#334155;font-size:13px;">{reasons_html}</ul>
      <div style="margin-top:16px;">
        <a href="{approve_url}" style="display:inline-block;padding:10px 18px;background:#16a34a;color:#fff;text-decoration:none;border-radius:6px;font-weight:700;margin-right:10px;">APPROVE BET</a>
        <a href="{skip_url}" style="display:inline-block;padding:10px 18px;background:#dc2626;color:#fff;text-decoration:none;border-radius:6px;font-weight:700;">SKIP BET</a>
      </div>
      <p style="font-size:11px;color:#64748b;margin-top:12px;">Expires at {item['expires_at']}.</p>
    </div>
    """


def send_bet_alert_email(item: Dict) -> Dict:
    cfg = load_email_config()
    sender = cfg.get("sender_email", "").strip()
    app_pw = cfg.get("gmail_app_password", "").strip()
    recipient = cfg.get("recipient_email", "").strip()

    if not sender or not app_pw or not recipient:
        return {
            "sent": False,
            "reason": "Configure sender_email and gmail_app_password in Email Settings first.",
        }

    msg = MIMEMultipart("alternative")
    msg["Subject"] = f"[IPL Alert] {item['fixture']} — {item['advice']['decision']}"
    msg["From"] = sender
    msg["To"] = recipient

    html = build_email_html(item, cfg.get("base_url", "http://127.0.0.1:5055"))
    msg.attach(MIMEText(html, "html"))

    with smtplib.SMTP(cfg.get("smtp_host", "smtp.gmail.com"), int(cfg.get("smtp_port", 587)), timeout=15) as server:
        server.starttls()
        server.login(sender, app_pw)
        server.sendmail(sender, [recipient], msg.as_string())

    return {"sent": True, "recipient": recipient}
