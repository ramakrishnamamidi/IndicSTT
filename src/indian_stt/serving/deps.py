"""
Dependency injection for FastAPI.

Provides reusable dependencies for request validation, rate limiting, etc.
"""

from typing import Optional

from fastapi import Header, HTTPException

from indian_stt.utils.logging import get_logger

logger = get_logger(__name__)


async def verify_api_key(
    x_api_key: Optional[str] = Header(None),
) -> Optional[str]:
    """
    Verify API key from header.
    
    This is a placeholder for authentication.
    In production, implement proper API key validation.
    
    Args:
        x_api_key: API key from X-API-Key header
        
    Returns:
        API key if valid
        
    Raises:
        HTTPException: If API key is invalid
    """
    # TODO: Implement actual API key validation
    # For now, just return the key if provided
    return x_api_key


async def rate_limiter(
    x_api_key: Optional[str] = Header(None),
) -> None:
    """
    Rate limiting middleware.
    
    This is a placeholder for rate limiting.
    In production, implement proper rate limiting using Redis or similar.
    
    Args:
        x_api_key: API key from header
        
    Raises:
        HTTPException: If rate limit exceeded
    """
    # TODO: Implement actual rate limiting
    # For now, this is a no-op
    pass


def get_client_ip(x_forwarded_for: Optional[str] = Header(None)) -> str:
    """
    Get client IP address.
    
    Args:
        x_forwarded_for: X-Forwarded-For header
        
    Returns:
        Client IP address
    """
    if x_forwarded_for:
        # Get first IP from chain
        return x_forwarded_for.split(",")[0].strip()
    return "unknown"
