"""Tests for Freefall-adapted security primitives: redaction & anti-homoglyph checks."""
from __future__ import annotations

from batu.core.redact import MARK, normalize_security_text, redact, security_readings, strip_invisible


def test_redact_scrubs_keys_headers_urls_and_env() -> None:
    sample = (
        "Failed request https://alice:s3cr3tpass@proxy.local:8443/v1?key=AIzaSyDummyGoogleKey1234567890 "
        "Authorization: Bearer tok_super_secret_98765 "
        "openai=sk-proj-1234567890abcdef groq=gsk_1234567890abcdef "
        "jwt=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2VyIn0.sig123456"
    )
    scrubbed = redact(sample, env={"MY_CUSTOM_API_KEY": "custom-secret-value-99"})
    assert "s3cr3tpass" not in scrubbed
    assert "AIzaSyDummyGoogleKey1234567890" not in scrubbed
    assert "tok_super_secret_98765" not in scrubbed
    assert "sk-proj-1234567890abcdef" not in scrubbed
    assert "gsk_1234567890abcdef" not in scrubbed
    assert "eyJhbGciOiJIUzI1NiJ9" not in scrubbed
    assert MARK in scrubbed
    assert "proxy.local:8443" in scrubbed

    env_redacted = redact("Using custom-secret-value-99 now", env={"MY_CUSTOM_API_KEY": "custom-secret-value-99"})
    assert env_redacted == f"Using {MARK} now"


def test_invisible_marks_and_cyrillic_homoglyphs_normalized() -> None:
    # Zero-width joiners inside "Delete" and Cyrillic 'Ѕеnd'
    invisible = "De\u200ble\u2060te"
    assert strip_invisible(invisible) == "Delete"
    assert normalize_security_text(invisible) == "delete"

    spoofed = "Ѕеnd money"
    views = security_readings(spoofed)
    assert any("send money" in v for v in views)
