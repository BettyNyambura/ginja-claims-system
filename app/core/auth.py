import hmac
import os
from typing import Optional

from fastapi import Header, HTTPException, status


def _valid_keys() -> "list[str]":
    return [k.strip() for k in os.getenv("API_KEYS", "").split(",") if k.strip()]


def require_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    """Reject any request without a valid X-API-Key header.

    If API_KEYS is unset or empty, every request is denied.
    """
    keys = _valid_keys()
    supplied = x_api_key or ""
    # Compare against every key so timing does not reveal which one matched.
    matched = False
    for key in keys:
        if hmac.compare_digest(supplied.encode(), key.encode()):
            matched = True
    if not matched:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
        )
