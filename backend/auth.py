import base64
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import smtplib
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Optional

from fastapi import Depends, Header, HTTPException
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")
AUTH_DB = Path(os.getenv("AUTH_DB_PATH", PROJECT_ROOT / "auth.db"))
JWT_SECRET = os.getenv("AUTH_SECRET", "development-only-change-me")
JWT_LIFETIME_HOURS = int(os.getenv("AUTH_TOKEN_HOURS", "24"))


def _connect():
    AUTH_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(AUTH_DB)
    conn.row_factory = sqlite3.Row
    return conn


def init_auth_db():
    with _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                theme TEXT NOT NULL DEFAULT 'light',
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS reset_tokens (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                expires_at TEXT NOT NULL,
                used INTEGER NOT NULL DEFAULT 0,
                FOREIGN KEY(user_id) REFERENCES users(id)
            );
            """
        )


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 200_000)
    return f"pbkdf2_sha256$200000${salt}${base64.b64encode(digest).decode()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algorithm, rounds, salt, encoded = stored.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256", password.encode(), salt.encode(), int(rounds)
        )
        return hmac.compare_digest(base64.b64encode(digest).decode(), encoded)
    except (ValueError, TypeError):
        return False


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _b64_decode(data: str) -> bytes:
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))


def create_session_token(user_id: int, email: str) -> str:
    header = _b64(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode())
    payload = _b64(
        json.dumps(
            {
                "sub": str(user_id),
                "email": email,
                "exp": int(
                    (datetime.now(timezone.utc) + timedelta(hours=JWT_LIFETIME_HOURS)).timestamp()
                ),
            },
            separators=(",", ":"),
        ).encode()
    )
    unsigned = f"{header}.{payload}".encode()
    signature = _b64(hmac.new(JWT_SECRET.encode(), unsigned, hashlib.sha256).digest())
    return f"{header}.{payload}.{signature}"


def decode_session_token(token: str) -> dict:
    try:
        header, payload, signature = token.split(".")
        unsigned = f"{header}.{payload}".encode()
        expected = _b64(hmac.new(JWT_SECRET.encode(), unsigned, hashlib.sha256).digest())
        if not hmac.compare_digest(signature, expected):
            raise ValueError
        claims = json.loads(_b64_decode(payload))
        if int(claims["exp"]) < int(datetime.now(timezone.utc).timestamp()):
            raise ValueError
        return claims
    except (ValueError, KeyError, json.JSONDecodeError):
        raise HTTPException(status_code=401, detail="Your session is invalid or has expired.")


def get_current_user(authorization: Optional[str] = Header(default=None)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Please sign in to continue.")
    claims = decode_session_token(authorization[7:].strip())
    with _connect() as conn:
        row = conn.execute(
            "SELECT id, name, email, theme FROM users WHERE id = ?", (int(claims["sub"]),)
        ).fetchone()
    if not row:
        raise HTTPException(status_code=401, detail="Please sign in to continue.")
    return {"id": row["id"], "name": row["name"], "email": row["email"], "theme": row["theme"]}


def normalize_email(email: str) -> str:
    return email.strip().lower()


def validate_password(password: str) -> Optional[str]:
    if len(password) < 8:
        return "Password must be at least 8 characters."
    if not any(c.isupper() for c in password):
        return "Password must include an uppercase letter."
    if not any(c.isdigit() for c in password):
        return "Password must include a number."
    return None


def create_reset_token(user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    expires_at = (datetime.now(timezone.utc) + timedelta(minutes=30)).isoformat()
    with _connect() as conn:
        conn.execute(
            "INSERT INTO reset_tokens (token_hash, user_id, expires_at, used) VALUES (?, ?, ?, 0)",
            (token_hash, user_id, expires_at),
        )
    return token


def consume_reset_token(token: str, new_password_hash: str) -> bool:
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    with _connect() as conn:
        row = conn.execute(
            "SELECT user_id, expires_at, used FROM reset_tokens WHERE token_hash = ?",
            (token_hash,),
        ).fetchone()
        if not row or row["used"]:
            return False
        if datetime.fromisoformat(row["expires_at"]) <= datetime.now(timezone.utc):
            return False
        conn.execute("UPDATE users SET password_hash = ? WHERE id = ?", (new_password_hash, row["user_id"]))
        conn.execute("UPDATE reset_tokens SET used = 1 WHERE token_hash = ?", (token_hash,))
        return True


def send_reset_email(email: str, reset_link: str) -> bool:
    host = os.getenv("SMTP_HOST")
    if not host:
        return False
    message = EmailMessage()
    message["Subject"] = "Reset your Resume Match password"
    message["From"] = os.getenv("SMTP_FROM", email)
    message["To"] = email
    message.set_content(
        "We received a request to reset your password.\n\n"
        f"Reset it using this link: {reset_link}\n\n"
        "This link expires in 30 minutes. If you did not request it, you can ignore this email."
    )
    port = int(os.getenv("SMTP_PORT", "587"))
    with smtplib.SMTP(host, port, timeout=10) as server:
        if os.getenv("SMTP_USE_TLS", "true").lower() == "true":
            server.starttls()
        username = os.getenv("SMTP_USERNAME")
        password = os.getenv("SMTP_PASSWORD")
        if username:
            server.login(username, password or "")
        server.send_message(message)
    return True
