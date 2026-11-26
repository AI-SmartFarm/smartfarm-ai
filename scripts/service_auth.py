"""Backend service JWT authentication; API key remains available during migration."""
import os
import secrets

import jwt
from fastapi import Header, HTTPException

JWT_SECRET = os.environ.get("AI_SERVICE_JWT_SECRET", "")
API_KEY = os.environ.get("API_KEY", "")
if JWT_SECRET and len(JWT_SECRET.encode()) < 32:
    raise RuntimeError("AI_SERVICE_JWT_SECRET must be at least 32 bytes")


def require_service_auth(authorization: str | None = Header(default=None),
                         x_api_key: str | None = Header(default=None)):
    if authorization is not None:
        scheme, _, token = authorization.partition(" ")
        try:
            if scheme.lower() != "bearer" or not token or not JWT_SECRET:
                raise ValueError("invalid authorization")
            claims = jwt.decode(token, JWT_SECRET, algorithms=["HS256"],
                                issuer="smartfarm-backend", audience="smartfarm-ai",
                                options={"require": ["iss", "aud", "iat", "exp"]})
            if claims["exp"] <= claims["iat"] or claims["exp"] - claims["iat"] > 60:
                raise ValueError("invalid lifetime")
            return
        except (jwt.PyJWTError, ValueError, TypeError):
            raise HTTPException(status_code=401, detail="invalid or expired service token")
    if API_KEY and x_api_key and secrets.compare_digest(x_api_key.encode(), API_KEY.encode()):
        return
    raise HTTPException(status_code=401, detail="service authentication required")
