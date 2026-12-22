"""Local Flask Web UI for the Unified SRL Auto-Predictor & Logger."""

import datetime
import os
import threading
import webbrowser
from pathlib import Path
from flask import Flask, jsonify, render_template, request

from accuracy import compute_league_accuracy, format_accuracy_report, write_accuracy_report
from ai_vs_me import get_scoreboard, record_duel
from betting_advisor import analyze_bet
from email_notifier import (
    create_pending_approval,
    get_pending_list,
    load_email_config,
    resolve_pending,
    save_email_config,
    send_bet_alert_email,
)
from srl_ipl_watcher import check_sportradar_ipl
from unified_engine import LEAGUES, UnifiedEngine


app = Flask(__name__)
engine = UnifiedEngine()


@app.route("/health")
def health():
    return "ok", 200


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/state")
def api_state():
    league = request.args.get("league", "CPL").upper()
    if league not in LEAGUES:
        league = "CPL"
    info = engine.get_upcoming_and_recent(league)
    log_dir = LEAGUES[league]["log_dir"]
    acc = compute_league_accuracy(log_dir, league)
    today_id = datetime.date.today().strftime("%d%m%y") + "01"
    return jsonify({
        "info": info,
        "accuracy": acc,
        "report_text": format_accuracy_report(acc),
        "duel_scoreboard": get_scoreboard(log_dir),
        "email_config": {k: v for k, v in load_email_config().items() if k != "gmail_app_password"},
        "pending_approvals": get_pending_list(),
        "log_dir": str(log_dir),
        "default_match_id": today_id,
    })


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.json or {}
    league = data.get("league", "CPL").upper()
    match_id = data["match_id"].strip()
    home_team = data["home_team"].strip().upper()
    away_team = data["away_team"].strip().upper()
    toss_winner_side = data["toss_winner_side"].strip().upper()
    toss_decision = data["toss_decision"].strip().upper()
    time_str = data["time_str"].strip()
    save_logs = bool(data.get("save_logs", False))

    if home_team == away_team:
        return jsonify({"error": "Home and Away teams must be different."}), 400

    try:
        res = engine.predict_all(
            league=league,
            match_id=match_id,
            home_team=home_team,
            away_team=away_team,
            toss_winner_side=toss_winner_side,
            toss_decision=toss_decision,
            time_str=time_str,
            save_to_ca_db=save_logs,
        )
        saved = None
        if save_logs:
            saved = engine.save_prediction_logs(res)
        acc = compute_league_accuracy(LEAGUES[league]["log_dir"], league)
        return jsonify({"prediction": res, "saved": saved, "accuracy": acc, "report_text": format_accuracy_report(acc)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/sync", methods=["POST"])
def api_sync():
    data = request.json or {}
    league = data.get("league", "CPL").upper()
    sync_res = engine.sync_and_grade(league)
    retrain_res = engine.retrain_ml(league)
    acc = compute_league_accuracy(LEAGUES[league]["log_dir"], league)
    info = engine.get_upcoming_and_recent(league)
    return jsonify({
        "sync": sync_res,
        "retrain": retrain_res,
        "accuracy": acc,
        "report_text": format_accuracy_report(acc),
        "duel_scoreboard": get_scoreboard(LEAGUES[league]["log_dir"]),
        "info": info,
    })


@app.route("/api/retrain", methods=["POST"])
def api_retrain():
    data = request.json or {}
    league = data.get("league", "CPL").upper()
    res = engine.retrain_ml(league)
    return jsonify({"retrain": res})


@app.route("/api/bet-advice", methods=["POST"])
def api_bet_advice():
    data = request.json or {}
    try:
        pred = data["prediction"]
        league = pred["league"].upper()
        log_dir = LEAGUES[league]["log_dir"]
        ai_bankroll = get_scoreboard(log_dir)["ai"]["bankroll"]
        home_odds = float(data["home_odds"])
        away_odds = float(data["away_odds"])
        advice = analyze_bet(
            prediction=pred,
            home_odds=home_odds,
            away_odds=away_odds,
            ai_bankroll=ai_bankroll,
        )
        return jsonify({"advice": advice})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/email-config", methods=["POST"])
def api_email_config():
    data = request.json or {}
    cfg = save_email_config(data)
    return jsonify({"email_config": {k: v for k, v in cfg.items() if k != "gmail_app_password"}})


@app.route("/api/bet-request-approval", methods=["POST"])
def api_bet_request_approval():
    data = request.json or {}
    try:
        pred = data["prediction"]
        advice = data["advice"]
        ho = float(data["home_odds"])
        ao = float(data["away_odds"])
        item = create_pending_approval(pred, advice, ho, ao)
        mail_res = send_bet_alert_email(item)
        return jsonify({"item": item, "email": mail_res, "pending_approvals": get_pending_list()})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/bet-approve", methods=["GET", "POST"])
def api_bet_approve():
    token = request.args.get("token") or (request.json or {}).get("token", "")
    action = request.args.get("action") or (request.json or {}).get("action", "SKIP")
    item = resolve_pending(token, action, resolved_by="EMAIL_CLICK")
    if not item:
        return "Approval token not found.", 404
    if request.method == "GET":
        return (
            f"<h2>Bet {item['status']}</h2>"
            f"<p>{item['fixture']} ({item['match_id']}) — {item['advice']['decision']}</p>"
            f"<p>Resolved by: {item['resolved_by']}</p>"
        )
    return jsonify({"item": item, "pending_approvals": get_pending_list()})


@app.route("/api/duel/log", methods=["POST"])
def api_duel_log():
    data = request.json or {}
    try:
        league = data["league"].upper()
        log_dir = LEAGUES[league]["log_dir"]
        created = record_duel(
            log_dir=log_dir,
            match_id=data["match_id"].strip(),
            fixture=data["fixture"].strip(),
            home_odds=float(data["home_odds"]),
            away_odds=float(data["away_odds"]),
            ai_advice=data["ai_advice"],
            user_side=data["user_side"],
            user_stake=float(data.get("user_stake", 0)),
        )
        return jsonify({"created": created, "duel_scoreboard": get_scoreboard(log_dir)})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/check-srl-ipl", methods=["GET", "POST"])
def api_check_srl_ipl():
    notify = request.args.get("notify", "true").lower() != "false"
    res = check_sportradar_ipl(engine, notify=notify)
    return jsonify(res)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5055))
    url = f"http://127.0.0.1:{port}"
    if "PORT" not in os.environ:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    print(f"Starting SRL Unified Auto-Predictor at {url}")
    app.run(host="0.0.0.0", port=port, debug=False)
