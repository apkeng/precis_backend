"""Paid quiz access, without a payment gateway.

1. A signed-in reader opens the payment screen, which shows a UPI QR code for
   the monthly price with their account reference in the payment note.
2. They pay from any UPI app (nothing here sees the payment) and press
   "I've paid", which records the confirmation.
3. An admin matches the payment (by reference) and, from the admin panel,
   grants access and sends a login email.
"""
from __future__ import annotations

import base64
import html
import io
from datetime import date, datetime, timedelta, timezone
from urllib.parse import quote, urlencode

import segno

from app import mailer, store
from app.config import settings


class PaymentsNotConfigured(RuntimeError):
    pass


def _now() -> datetime:
    return datetime.now(timezone.utc)


def today() -> str:
    return date.today().isoformat()


def upi_uri(ref: str) -> str:
    if not settings.upi_vpa:
        raise PaymentsNotConfigured("Payments aren't set up yet (UPI_VPA). Please try again later.")
    params = {
        "pa": settings.upi_vpa,
        "pn": settings.upi_payee_name,
        "am": f"{settings.subscription_price_inr:.2f}",
        "cu": "INR",
        "tn": f"Truesight quiz {ref}",
    }
    # UPI apps expect the "@" in a UPI ID as-is.
    return "upi://pay?" + urlencode(params, quote_via=lambda v, *_: quote(v, safe="@"))


def qr_png(data: str) -> bytes:
    out = io.BytesIO()
    segno.make(data, error="m").save(out, kind="png", scale=8, border=2)
    return out.getvalue()


def _greeting(s: store.Subscriber) -> str:
    return f"Hi {s.name.split()[0]}," if s.name else "Hi,"


def _page(body: str) -> str:
    return (
        '<div style="font-family:Georgia,serif;color:#3b1e1a;max-width:520px;line-height:1.5">'
        f"{body}"
        '<p style="color:#7d5a54;font-size:13px">Questions? Just reply to this email.<br>Truesight support</p>'
        "</div>"
    )


def payment_details(s: store.Subscriber) -> dict:
    """What the payment screen shows: the amount, the UPI ID, the reader's
    reference, and a QR code that pays exactly that (the reference is in the
    payment note, so the admin can match it)."""
    uri = upi_uri(s.ref)
    return {
        "upi_uri": uri,
        "qr_png": "data:image/png;base64," + base64.b64encode(qr_png(uri)).decode("ascii"),
        "upi_id": settings.upi_vpa,
        "payee_name": settings.upi_payee_name,
        "amount_inr": settings.subscription_price_inr,
        "days": settings.subscription_days,
        "ref": s.ref,
    }


def confirm_payment(s: store.Subscriber) -> store.Subscriber:
    """Record that the reader says they've paid, for the admin to match."""
    upi_uri(s.ref)  # refuse while payments aren't set up
    return store.update_subscriber(s.uid, payment_confirmed_at=_now().isoformat())


def login_email(s: store.Subscriber) -> tuple[str, str, str]:
    end = date.fromisoformat(s.access_until) if s.access_until else None
    until = f"{end.day} {end:%B %Y}" if end else ""
    link = f"{settings.app_url}/?signin=1"
    subject = "Your Truesight quiz access is on"
    body = (
        f"<p>{html.escape(_greeting(s))}</p>"
        f"<p>We've received your payment. Quizzes are open to you until <b>{until}</b>.</p>"
        f'<p><a href="{link}" style="display:inline-block;background:#b8463b;color:#fff;'
        'padding:10px 18px;border-radius:6px;text-decoration:none">Sign in and start a quiz</a></p>'
        f"<p>Sign in with <b>{html.escape(s.email)}</b>, the account you subscribed with.</p>"
    )
    text = (
        f"{_greeting(s)}\n\nWe've received your payment. Quizzes are open to you until {until}.\n\n"
        f"Sign in at {link} with {s.email}, the account you subscribed with.\n\nTruesight support"
    )
    return subject, _page(body), text


def grant_and_email(s: store.Subscriber, days: int, admin: str) -> store.Subscriber:
    """Extend access by `days` (from today, or from the end of current access
    if that's later) and send the login email. `days=0` just resends it."""
    fields: dict = {}
    if days:
        start = max(date.today(), date.fromisoformat(s.access_until) + timedelta(days=1)) if s.access_until else date.today()
        fields = {
            "access_until": (start + timedelta(days=days - 1)).isoformat(),
            "activated_at": _now().isoformat(),
            "activated_by": admin,
        }
    elif not s.access_until or s.access_until < today():
        raise ValueError("This reader has no current access; grant days to activate them.")
    preview = store.Subscriber(**{**s.__dict__, **fields})
    subject, body, text = login_email(preview)
    mailer.send(s.email, subject, body, text)
    return store.update_subscriber(s.uid, **fields, login_email_sent_at=_now().isoformat())
