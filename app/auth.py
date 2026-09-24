"""Clinician authentication.

Voice intake transcripts and audio are PHI. Every clinician-facing route must require this.

This is a deliberately minimal stop-gap: one shared bearer token via the CLINICIAN_TOKEN
env var, checked with a constant-time comparison. It fails CLOSED: if CLINICIAN_TOKEN is
not set, a random token is generated at process startup and printed once to the server log,
so the API never silently runs wide open. Replace this with per-user accounts, SSO and role
checks (plus an access audit log) before any real patient data reaches this system.
"""
import hmac
import os
import secrets

from fastapi import Header, HTTPException

_env_token = os.environ.get("CLINICIAN_TOKEN")
CLINICIAN_TOKEN = _env_token or secrets.token_urlsafe(24)
CLINICIAN_TOKEN_GENERATED = _env_token is None


def require_clinician(authorization: str | None = Header(default=None)) -> str:
    """FastAPI dependency: raises 401 unless `Authorization: Bearer <CLINICIAN_TOKEN>` matches."""
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Clinician authentication required")
    supplied = authorization[len("Bearer "):].strip()
    if not hmac.compare_digest(supplied.encode("utf-8"), CLINICIAN_TOKEN.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Invalid clinician token")
    return "clinician"