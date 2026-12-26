import base64

from app.auth.clerk import jwks_url_from_publishable_key


def test_jwks_url_from_publishable_key():
    host = "example-clerk.clerk.accounts.dev$"
    key = "pk_test_" + base64.urlsafe_b64encode(host.encode()).decode().rstrip("=")
    assert jwks_url_from_publishable_key(key) == "https://example-clerk.clerk.accounts.dev/.well-known/jwks.json"


def test_jwks_url_invalid_key():
    assert jwks_url_from_publishable_key("not-a-key") is None
