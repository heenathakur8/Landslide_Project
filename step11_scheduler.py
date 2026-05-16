"""
step11_scheduler.py — Automated Daily Update Scheduler
=======================================================
Runs the real-time data fetch + risk recomputation on a schedule.

Two modes:
  A) schedule library  — lightweight, runs as a background process
  B) APScheduler       — more robust, production-ready

Also supports:
  - Telegram bot alerts when risk level hits HIGH
  - Email alerts (SMTP)
  - Writing updated risk to dashboard state file

Usage:
  python step11_scheduler.py            # runs forever, fetches every 6 hours
  python step11_scheduler.py --once     # fetch once and exit
  python step11_scheduler.py --test     # test alerts without fetching
"""

import argparse
import json
import time
import datetime
import smtplib
import os
from pathlib import Path
from email.mime.text import MIMEText

# ── Config — edit these ───────────────────────────────────────────────────────
SCHEDULE_CFG = {
    # How often to fetch (hours)
    "fetch_interval_hours": 6,

    # Telegram alert (optional — set BOT_TOKEN and CHAT_ID)
    "telegram_enabled":  False,
    "telegram_bot_token": os.getenv("TELEGRAM_BOT_TOKEN", ""),
    "telegram_chat_id":  os.getenv("TELEGRAM_CHAT_ID", ""),

    # Email alert (optional)
    "email_enabled":     False,
    "smtp_host":         "smtp.gmail.com",
    "smtp_port":         587,
    "smtp_user":         os.getenv("ALERT_EMAIL_USER", ""),
    "smtp_password":     os.getenv("ALERT_EMAIL_PASS", ""),
    "alert_recipients":  ["your_email@example.com"],

    # Risk threshold to trigger alert
    "alert_threshold":   "HIGH",   # "MEDIUM" or "HIGH"

    # State files
    "state_file":        "./data/realtime/latest_state.json",
    "alert_log":         "./data/realtime/alert_log.json",
}
# ─────────────────────────────────────────────────────────────────────────────

RT_DIR = Path("./data/realtime")
RT_DIR.mkdir(parents=True, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════════
# ALERT SYSTEM
# ═══════════════════════════════════════════════════════════════════════════════

def _load_alert_log() -> list:
    p = Path(SCHEDULE_CFG["alert_log"])
    if p.exists():
        with open(p) as f:
            try:
                return json.load(f)
            except Exception:
                return []
    return []


def _already_alerted_today(risk_level: str) -> bool:
    """Prevent duplicate alerts — one per risk level per day."""
    today = datetime.date.today().isoformat()
    log   = _load_alert_log()
    return any(
        e.get("date") == today and e.get("risk_level") == risk_level
        for e in log
    )


def _log_alert(risk_level: str, channel: str):
    log  = _load_alert_log()
    log.append({
        "date":       datetime.date.today().isoformat(),
        "time":       datetime.datetime.utcnow().isoformat(),
        "risk_level": risk_level,
        "channel":    channel,
    })
    with open(SCHEDULE_CFG["alert_log"], "w") as f:
        json.dump(log[-200:], f, indent=2)


def send_telegram_alert(risk: dict):
    """Send Telegram message via Bot API (no library needed — pure HTTP)."""
    import urllib.request, urllib.parse

    token   = SCHEDULE_CFG["telegram_bot_token"]
    chat_id = SCHEDULE_CFG["telegram_chat_id"]
    if not token or not chat_id:
        print("  [Telegram] Not configured — skipping.")
        return

    emoji = {"LOW": "🟢", "MEDIUM": "🟡", "HIGH": "🔴"}.get(risk["risk_level"], "⚠️")
    msg   = (
        f"{emoji} *SHIMLA LANDSLIDE ALERT*\n\n"
        f"*Risk Level:* {risk['risk_level']}\n"
        f"*Score:* {risk['susceptibility_score']}\n\n"
        f"*3-day rainfall:*   {risk['factors']['rainfall_3day_mm']} mm\n"
        f"*7-day rainfall:*   {risk['factors']['rainfall_7day_mm']} mm\n"
        f"*Peak day:*         {risk['factors']['rainfall_max_daily_mm']} mm\n"
        f"*Anomaly:*          {risk['factors']['rainfall_anomaly_pct']:+.0f}% vs normal\n"
        f"*NDVI:* {risk['factors']['ndvi_mean']}\n\n"
        f"*Advisory:* {risk['advice']}\n\n"
        f"_Updated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M IST')}_"
    )

    url  = f"https://api.telegram.org/bot{token}/sendMessage"
    data = urllib.parse.urlencode({
        "chat_id":    chat_id,
        "text":       msg,
        "parse_mode": "Markdown",
    }).encode()

    try:
        req  = urllib.request.Request(url, data=data)
        resp = urllib.request.urlopen(req, timeout=10)
        print(f"  [Telegram] Alert sent. Status: {resp.status}")
        _log_alert(risk["risk_level"], "telegram")
    except Exception as e:
        print(f"  [Telegram] Failed: {e}")


def send_email_alert(risk: dict):
    """Send email alert via SMTP."""
    cfg = SCHEDULE_CFG
    if not cfg["email_enabled"] or not cfg["smtp_user"]:
        print("  [Email] Not configured — skipping.")
        return

    emoji = {"LOW": "🟢", "MEDIUM": "🟡", "HIGH": "🔴"}.get(risk["risk_level"], "⚠️")
    body  = f"""
Shimla Landslide Risk Alert
============================
Risk Level  : {emoji} {risk['risk_level']}
Risk Score  : {risk['susceptibility_score']} / 1.0
Computed At : {risk['computed_at']}

Contributing Factors:
  Rainfall 3-day  : {risk['factors']['rainfall_3day_mm']} mm
  Rainfall 7-day  : {risk['factors']['rainfall_7day_mm']} mm
  Peak daily      : {risk['factors']['rainfall_max_daily_mm']} mm
  Anomaly         : {risk['factors']['rainfall_anomaly_pct']:+.0f}% vs monthly normal
  NDVI (vegetation)  : {risk['factors']['ndvi_mean']}

Advisory:
  {risk['advice']}

--
Shimla Landslide Susceptibility System
Academic Project — Himachal Pradesh, India
"""

    msg = MIMEText(body)
    msg["Subject"] = f"[LANDSLIDE ALERT] {risk['risk_level']} RISK — Shimla"
    msg["From"]    = cfg["smtp_user"]
    msg["To"]      = ", ".join(cfg["alert_recipients"])

    try:
        with smtplib.SMTP(cfg["smtp_host"], cfg["smtp_port"]) as server:
            server.starttls()
            server.login(cfg["smtp_user"], cfg["smtp_password"])
            server.sendmail(cfg["smtp_user"], cfg["alert_recipients"], msg.as_string())
        print(f"  [Email] Alert sent to: {cfg['alert_recipients']}")
        _log_alert(risk["risk_level"], "email")
    except Exception as e:
        print(f"  [Email] Failed: {e}")


def dispatch_alerts(risk: dict):
    """Fire alerts if risk meets threshold and not already alerted today."""
    threshold = SCHEDULE_CFG["alert_threshold"]
    levels    = ["LOW", "MEDIUM", "HIGH"]

    if levels.index(risk["risk_level"]) < levels.index(threshold):
        print(f"  [Alerts] Risk {risk['risk_level']} below threshold {threshold} — no alert.")
        return

    if _already_alerted_today(risk["risk_level"]):
        print(f"  [Alerts] Already alerted today for {risk['risk_level']} — skipping.")
        return

    print(f"  [Alerts] Dispatching {risk['risk_level']} risk alerts …")
    if SCHEDULE_CFG["telegram_enabled"]:
        send_telegram_alert(risk)
    if SCHEDULE_CFG["email_enabled"]:
        send_email_alert(risk)


# ═══════════════════════════════════════════════════════════════════════════════
# CORE JOB
# ═══════════════════════════════════════════════════════════════════════════════

def run_update_job():
    """One full cycle: fetch → compute risk → alert → update dashboard state."""
    print(f"\n{'='*60}")
    print(f"  Scheduled job @ {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}")

    # 1. Fetch all live data
    try:
        from step10_api_connectors import run_fetch_all
        risk = run_fetch_all()
    except Exception as e:
        print(f"  [ERROR] Fetch failed: {e}")
        return

    # 2. Dispatch alerts if needed
    # dispatch_alerts(risk)

    # 3. Touch a "last_run" file for the dashboard health check
    (RT_DIR / "last_run.txt").write_text(
        datetime.datetime.utcnow().isoformat()
    )

    print(f"\n  Job complete. Next run in {SCHEDULE_CFG['fetch_interval_hours']}h.")


# ═══════════════════════════════════════════════════════════════════════════════
# SCHEDULER LOOP
# ═══════════════════════════════════════════════════════════════════════════════

def run_scheduler_simple():
    """
    Simple scheduler using the `schedule` library.
    Install: pip install schedule
    """
    try:
        import schedule
    except ImportError:
        print("Install schedule library: pip install schedule")
        print("Falling back to manual loop …")
        run_scheduler_manual()
        return

    interval = SCHEDULE_CFG["fetch_interval_hours"]
    print(f"Scheduler started. Fetching every {interval} hours.")
    print("Press Ctrl+C to stop.\n")

    # Run immediately on start, then on schedule
    run_update_job()
    schedule.every(interval).hours.do(run_update_job)

    while True:
        schedule.run_pending()
        time.sleep(60)


def run_scheduler_manual():
    """Pure Python fallback — no external libraries needed."""
    interval_secs = SCHEDULE_CFG["fetch_interval_hours"] * 3600
    print(f"Scheduler started (manual loop). Fetching every "
          f"{SCHEDULE_CFG['fetch_interval_hours']} hours.")

    run_update_job()

    while True:
        next_run = datetime.datetime.now() + datetime.timedelta(seconds=interval_secs)
        print(f"  Next run at: {next_run.strftime('%Y-%m-%d %H:%M:%S')}")
        time.sleep(interval_secs)
        run_update_job()


def run_apscheduler():
    """
    APScheduler — more robust, survives errors gracefully.
    Install: pip install apscheduler
    Best for: running as a system service / production deployment.
    """
    try:
        from apscheduler.schedulers.blocking import BlockingScheduler
        from apscheduler.triggers.interval   import IntervalTrigger
    except ImportError:
        print("Install APScheduler: pip install apscheduler")
        run_scheduler_simple()
        return

    scheduler = BlockingScheduler(timezone="Asia/Kolkata")
    scheduler.add_job(
        run_update_job,
        trigger  = IntervalTrigger(hours=SCHEDULE_CFG["fetch_interval_hours"]),
        id       = "shimla_risk_update",
        name     = "Shimla Landslide Risk Update",
        replace_existing = True,
        max_instances    = 1,
        misfire_grace_time = 300,
    )

    print(f"APScheduler started. Fetching every "
          f"{SCHEDULE_CFG['fetch_interval_hours']} hours (Asia/Kolkata).")
    run_update_job()   # immediate first run

    try:
        scheduler.start()
    except KeyboardInterrupt:
        scheduler.shutdown()
        print("\nScheduler stopped.")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Shimla Landslide Risk Scheduler")
    parser.add_argument("--once",  action="store_true", help="Fetch once and exit")
    parser.add_argument("--test",  action="store_true", help="Test alerts with dummy HIGH risk")
    parser.add_argument("--mode",  choices=["simple", "apscheduler"], default="simple")
    args = parser.parse_args()

    if args.test:
        dummy_risk = {
            "risk_level": "HIGH",
            "risk_score": 0.82,
            "risk_color": "#e74c3c",
            "advice":     "TEST ALERT — HIGH RISK conditions simulated.",
            "computed_at": datetime.datetime.utcnow().isoformat(),
            "factors": {"rainfall_3day_mm":     180.0,
                        "rainfall_7day_mm":     320.0,
                        "rainfall_max_daily_mm": 75.0,
                        "rainfall_anomaly_pct": +180.0,
                        "rainfall_yesterday_mm": 75.0,
                        "ndvi_mean": 0.18},
        }
        print("Sending test alerts …")
        dispatch_alerts(dummy_risk)

    elif args.once:
        run_update_job()

    elif args.mode == "apscheduler":
        run_apscheduler()

    else:
        run_scheduler_simple()
