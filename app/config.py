"""Addresses the backend hands out or accepts, set by environment variable so the app can run
somewhere other than localhost (another machine on the network, a phone, or behind a domain)."""
import os

# Base URL the browser uses to reach this backend; audio links in API responses start with it.
PUBLIC_API_URL = os.getenv("PUBLIC_API_URL", "http://localhost:8000").rstrip("/")

# Browser origins allowed to call the API (comma-separated): wherever the frontend is served from.
CORS_ORIGINS = [
    o.strip().rstrip("/")
    for o in os.getenv("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")
    if o.strip()
]

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
