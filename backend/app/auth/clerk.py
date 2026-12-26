"""Verify Clerk session JWTs against Clerk's JWKS endpoint."""

from __future__ import annotations

import base64
import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

import httpx
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import settings

logger = logging.getLogger(__name__)
bearer_scheme = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class ClerkIdentity:
    user_id: str
    session_id: Optional[str] = None
    email: Optional[str] = None
    claims: Dict[str, Any] | None = None


def jwks_url_from_publishable_key(publishable_key: str) -> Optional[str]:
    """Derive the Clerk frontend API JWKS URL from a pk_test_/pk_live_ key."""
    if not publishable_key or not publishable_key.startswith("pk_"):
        return None
    # Clerk keys look like pk_test_<base64(url$)> or pk_live_<base64(url$)>
    encoded = publishable_key.split("_")[-1]
    padding = "=" * (-len(encoded) % 4)
    try:
        decoded = base64.urlsafe_b64decode(encoded + padding).decode("utf-8")
        host = decoded.rstrip("$").split("$")[0]
        return f"https://{host}/.well-known/jwks.json"
    except Exception:
        return None


class ClerkVerifier:
    def __init__(self) -> None:
        url = settings.clerk_jwks_url or jwks_url_from_publishable_key(
            settings.clerk_publishable_key
        )
        self._jwks_url = url
        self._keys: Dict[str, Any] = {}
        self._fetched_at: float = 0.0
        self._ttl: float = 300.0

    async def _jwks(self, force: bool = False) -> Dict[str, Any]:
        if not self._jwks_url:
            raise RuntimeError("CLERK_JWKS_URL or CLERK_PUBLISHABLE_KEY is not configured")
        now = time.monotonic()
        if not force and self._keys and now - self._fetched_at < self._ttl:
            return self._keys
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(self._jwks_url)
            resp.raise_for_status()
            data = resp.json()
        self._keys = {k["kid"]: k for k in data.get("keys", [])}
        self._fetched_at = now
        return self._keys

    async def verify(self, token: str) -> ClerkIdentity:
        try:
            header = jwt.get_unverified_header(token)
            kid = header.get("kid")
            if not kid:
                raise jwt.InvalidTokenError("missing kid")
            keys = await self._jwks()
            if kid not in keys:
                keys = await self._jwks(force=True)
            if kid not in keys:
                raise jwt.InvalidTokenError("unknown kid")
            public_key = jwt.algorithms.RSAAlgorithm.from_jwk(keys[kid])
            audience = settings.clerk_audience or None
            claims = jwt.decode(
                token,
                key=public_key,
                algorithms=["RS256"],
                audience=audience,
                issuer=settings.clerk_issuer or None,
                options={"verify_aud": audience is not None},
            )
            sub = claims.get("sub")
            if not sub:
                raise jwt.InvalidTokenError("missing sub")
            email = None
            if isinstance(claims.get("email"), str):
                email = claims["email"]
            elif isinstance(claims.get("primary_email_address_id"), str):
                email = claims.get("email_address") or None
            return ClerkIdentity(
                user_id=sub,
                session_id=claims.get("sid"),
                email=email,
                claims=claims,
            )
        except Exception as exc:
            logger.warning("Clerk token verification failed: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired Clerk session token",
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc


verifier = ClerkVerifier()


async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
) -> ClerkIdentity:
    if not settings.require_auth:
        return ClerkIdentity(user_id="dev-user")
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return await verifier.verify(credentials.credentials)
