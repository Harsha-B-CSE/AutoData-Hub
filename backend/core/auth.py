"""FastAPI Bearer / API-key authentication & tenant isolation helpers."""

from __future__ import annotations

from dataclasses import dataclass
import hmac
import json
import os
import secrets
from typing import Dict, Optional

from fastapi import Header, HTTPException, status


_DEV_API_TOKEN: str = secrets.token_urlsafe(32)


@dataclass(frozen=True)
class TenantContext:
    """Authenticated caller identity used to scope dataset and job queries."""

    tenant_id: str
    auth_scheme: str


def get_dev_api_token() -> str:
    """Return process-local development token when no env secret is configured."""
    return _DEV_API_TOKEN


def _load_token_map() -> Dict[str, str]:
    """Resolve configured ``token -> tenant_id`` mapping from environment variables."""
    raw_map = os.getenv("AUTODATA_API_TOKENS", "").strip()
    if raw_map:
        try:
            parsed = json.loads(raw_map)
            if isinstance(parsed, dict) and parsed and all(
                isinstance(token, str) and token.strip() == token and token
                and isinstance(tenant, str) and tenant.strip() == tenant and 0 < len(tenant) <= 64
                for token, tenant in parsed.items()
            ):
                return parsed
        except json.JSONDecodeError:
            pass
        raise HTTPException(status_code=503, detail="Invalid API credential configuration.")

    single = os.getenv("AUTODATA_API_TOKEN", "").strip()
    if single:
        tenant = os.getenv("AUTODATA_DEFAULT_TENANT", "default").strip()
        if not 0 < len(tenant) <= 64:
            raise HTTPException(status_code=503, detail="Invalid API credential configuration.")
        return {single: tenant}

    if os.getenv("ENVIRONMENT", "development").lower() not in {"development", "test"}:
        raise HTTPException(status_code=503, detail="API credentials are not configured.")
    return {_DEV_API_TOKEN: "default"}


def _extract_token(
    authorization: Optional[str],
    x_api_key: Optional[str],
) -> tuple[Optional[str], str]:
    if authorization:
        scheme, _, value = authorization.partition(" ")
        if scheme.lower() == "bearer" and value.strip():
            return value.strip(), "bearer"
    if x_api_key and x_api_key.strip():
        return x_api_key.strip(), "api_key"
    return None, "none"


def require_auth(
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    x_tenant_id: Optional[str] = Header(default=None, alias="X-Tenant-ID"),
) -> TenantContext:
    """Authenticate caller via constant-time ``hmac.compare_digest`` and resolve tenant."""
    presented, auth_scheme = _extract_token(authorization, x_api_key)
    if not presented:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authentication token. Provide Bearer token or X-API-Key.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token_map = _load_token_map()
    matched_tenant: Optional[str] = None
    for expected_token, tenant in token_map.items():
        if hmac.compare_digest(presented.encode("utf-8"), expected_token.encode("utf-8")):
            matched_tenant = tenant
            break

    if matched_tenant is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # The optional header is an assertion, never an identity source.
    if x_tenant_id is not None and x_tenant_id.strip() != matched_tenant:
        raise HTTPException(status_code=403, detail="Token is not authorized for the requested tenant.")
    return TenantContext(tenant_id=matched_tenant, auth_scheme=auth_scheme)
