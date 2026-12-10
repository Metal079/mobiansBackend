import unittest
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials

import backend


class FailingPool:
    def connection(self):
        raise RuntimeError("database unavailable")


class AuthSessionAvailabilityTests(unittest.IsolatedAsyncioTestCase):
    async def test_get_current_user_returns_503_when_auth_lookup_fails(self):
        credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials="session-token")

        with patch.object(backend, "db_pool", FailingPool()):
            with self.assertRaises(HTTPException) as context:
                await backend.get_current_user(credentials)

        self.assertEqual(context.exception.status_code, 503)

    async def test_require_auth_preserves_auth_service_unavailable_errors(self):
        unavailable = HTTPException(status_code=503, detail=backend.AUTH_SERVICE_UNAVAILABLE_DETAIL)

        with patch.object(backend, "get_current_user", AsyncMock(side_effect=unavailable)):
            with self.assertRaises(HTTPException) as context:
                await backend.require_auth()

        self.assertEqual(context.exception.status_code, 503)

    async def test_require_auth_still_returns_401_when_token_is_invalid(self):
        with patch.object(backend, "get_current_user", AsyncMock(return_value=None)):
            with self.assertRaises(HTTPException) as context:
                await backend.require_auth()

        self.assertEqual(context.exception.status_code, 401)


if __name__ == "__main__":
    unittest.main()
