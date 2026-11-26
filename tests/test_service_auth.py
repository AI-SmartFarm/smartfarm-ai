import os
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
os.environ["AI_SERVICE_JWT_SECRET"] = "test-service-secret-32-bytes-or-more"
os.environ["API_KEY"] = "legacy-test-key"
import jwt
from fastapi import HTTPException
import service_auth as auth


class ServiceAuthTest(unittest.TestCase):
    def token(self, **changes):
        now = int(time.time())
        claims = dict(iss="smartfarm-backend", aud="smartfarm-ai", iat=now, exp=now + 60)
        claims.update(changes)
        return jwt.encode(claims, auth.JWT_SECRET, algorithm="HS256")

    def test_valid(self):
        auth.require_service_auth("Bearer " + self.token(), None)

    def test_invalid_claims(self):
        for changes in [dict(iss="other"), dict(aud="other"), dict(exp=0), dict(exp=int(time.time()) + 120)]:
            with self.subTest(changes=changes), self.assertRaises(HTTPException) as error:
                auth.require_service_auth("Bearer " + self.token(**changes), "legacy-test-key")
            self.assertEqual(error.exception.status_code, 401)

    def test_invalid_signature_and_algorithm(self):
        for token in [jwt.encode({}, "different-secret-32-bytes-or-more", algorithm="HS256"),
                      jwt.encode({}, auth.JWT_SECRET, algorithm="HS512")]:
            with self.assertRaises(HTTPException):
                auth.require_service_auth("Bearer " + token, None)

    def test_missing_and_legacy(self):
        with self.assertRaises(HTTPException):
            auth.require_service_auth(None, None)
        auth.require_service_auth(None, "legacy-test-key")


if __name__ == "__main__":
    unittest.main()
