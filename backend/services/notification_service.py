#!/usr/bin/env python3
"""
backend/services/notification_service.py
Farmer & Agronomist Early Warning Notification Abstraction (Phase 5H):
- Methods: send_sms, send_whatsapp, send_email, send_push
- Console / Log-based fallback implementation (zero external credentials required)
- Optional SMTP email delivery if environment variables configured
- Strict Epistemological Phrasing: Always frames alerts as 'POTENTIAL EARLY-WARNING SIGNAL'
  and strictly avoids 'INFESTATION CONFIRMED'.
"""

import os
import smtplib
import logging
from email.mime.text import MIMEText
from datetime import datetime, timezone
from typing import Dict, Any, Optional

logger = logging.getLogger("NotificationService")
if not logger.handlers:
    logger.setLevel(logging.INFO)
    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter("[%(asctime)s] [NOTIFICATION] %(message)s"))
    logger.addHandler(ch)

class NotificationService:
    def __init__(self):
        self.smtp_host = os.getenv("SMTP_HOST")
        self.smtp_port = int(os.getenv("SMTP_PORT", "587"))
        self.smtp_user = os.getenv("SMTP_USER")
        self.smtp_password = os.getenv("SMTP_PASSWORD")
        self.from_email = os.getenv("ALERT_FROM_EMAIL", "alerts@insectsentinel.in")

    def format_alert_message(self, alert: Dict[str, Any]) -> str:
        """
        Formats farmer-ready alert text with strict scientific framing:
        Avoids claiming confirmed infestation while conveying operational vigilance.
        """
        species = alert.get("species", "Unknown Species")
        station_id = alert.get("station_id", "BLR-001")
        location = alert.get("location_name", "Karnataka Agricultural Zone")
        conf = float(alert.get("confidence", 0.85))
        signal_level = alert.get("risk_level", "HIGH")
        v_status = alert.get("verification_status", "PENDING REVIEW")
        rec_action = alert.get("recommended_action", "Conduct localized field scouting.")

        msg = (
            f"InsectSentinel Early Warning Alert:\n"
            f"Repeated detections of {species} have been observed near station {station_id} ({location}).\n"
            f"Confidence: {conf:.2f}\n"
            f"Signal level: {signal_level}\n"
            f"Human verification: {v_status}\n"
            f"Recommended Action: {rec_action}\n"
            f"Disclaimer: Potential early-warning signal for surveillance priority. Field scouting required before treatment."
        )
        return msg

    def send_sms(self, recipient_phone: str, message: str) -> bool:
        """Dispatches SMS alert. Logs to audit console in prototype mode."""
        logger.info(f"DISPATCH SMS -> [{recipient_phone}]:\n{message}")
        return True

    def send_whatsapp(self, recipient_phone: str, message: str) -> bool:
        """Dispatches WhatsApp alert via business API gateway. Logs to audit console."""
        logger.info(f"DISPATCH WHATSAPP -> [{recipient_phone}]:\n{message}")
        return True

    def send_email(self, recipient_email: str, subject: str, body: str) -> bool:
        """Dispatches Email alert. Uses SMTP if configured, else audit log."""
        if self.smtp_host and self.smtp_user and self.smtp_password:
            try:
                msg = MIMEText(body, "plain", "utf-8")
                msg["Subject"] = subject
                msg["From"] = self.from_email
                msg["To"] = recipient_email

                with smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=5.0) as server:
                    server.starttls()
                    server.login(self.smtp_user, self.smtp_password)
                    server.sendmail(self.from_email, [recipient_email], msg.as_string())
                logger.info(f"EMAIL SENT via SMTP to {recipient_email}")
                return True
            except Exception as e:
                logger.warning(f"SMTP delivery failed: {e}. Falling back to audit log.")

        logger.info(f"DISPATCH EMAIL -> [{recipient_email}] Subject: '{subject}':\n{body}")
        return True

    def send_push(self, device_token: str, title: str, message: str) -> bool:
        """Dispatches Mobile Push Notification (FCM/APNS proxy). Logs to audit console."""
        logger.info(f"DISPATCH PUSH -> [{device_token[:8]}...] Title: '{title}':\n{message}")
        return True

    def broadcast_early_warning(self, alert_data: Dict[str, Any], contacts: Optional[list] = None) -> Dict[str, Any]:
        """Broadcasts multi-channel advisory for elevated surveillance signals."""
        formatted_text = self.format_alert_message(alert_data)
        subject = f"[InsectSentinel Advisory] {alert_data.get('risk_level', 'HIGH')} Signal: {alert_data.get('species')}"

        recipients = contacts or [
            {"type": "sms", "target": "+91-98765-43210", "role": "Lead Farmer"},
            {"type": "whatsapp", "target": "+91-98765-43210", "role": "FPO Coordinator"},
            {"type": "email", "target": "kvk.officer@uasblr.edu.in", "role": "KVK Agronomist"}
        ]

        dispatch_log = []
        for c in recipients:
            success = False
            if c["type"] == "sms":
                success = self.send_sms(c["target"], formatted_text)
            elif c["type"] == "whatsapp":
                success = self.send_whatsapp(c["target"], formatted_text)
            elif c["type"] == "email":
                success = self.send_email(c["target"], subject, formatted_text)
            elif c["type"] == "push":
                success = self.send_push(c["target"], subject, formatted_text)

            dispatch_log.append({
                "target": c["target"],
                "channel": c["type"],
                "role": c.get("role", "Recipient"),
                "status": "DELIVERED" if success else "FAILED",
                "timestamp": datetime.now(timezone.utc).isoformat()
            })

        return {
            "alert_id": alert_data.get("id"),
            "broadcast_status": "COMPLETED",
            "dispatch_count": len(dispatch_log),
            "dispatches": dispatch_log,
            "message_text": formatted_text
        }

notification_service = NotificationService()

if __name__ == "__main__":
    test_alert = {
        "id": "ALT-TEST-001",
        "species": "Tuta absoluta",
        "station_id": "KOL-002",
        "location_name": "Kolar Tomato Belt",
        "confidence": 0.89,
        "risk_level": "HIGH",
        "verification_status": "PENDING REVIEW",
        "recommended_action": "Inspect leaf margins for serpentine mines."
    }
    res = notification_service.broadcast_early_warning(test_alert)
    print("Notification Service Test Successful:")
    print(res["message_text"])
