"""
Access control for the OCR endpoints.
"""
import ipaddress
import secrets
from typing import Optional

from fastapi import Header, HTTPException, Request

from .config import config


def _is_local(request: Request) -> bool:
    try:
        return ipaddress.ip_address(request.client.host).is_loopback
    except (AttributeError, ValueError):
        return False


async def require_access(
    request: Request, x_api_key: Optional[str] = Header(default=None)
) -> None:
    """Require the configured API key, or a local caller if none is configured."""
    if config.api_key:
        if not secrets.compare_digest((x_api_key or "").encode(), config.api_key.encode()):
            raise HTTPException(status_code=401, detail="Invalid or missing API key")
    elif not _is_local(request):
        raise HTTPException(status_code=403, detail="Set API_KEY to allow remote access")
