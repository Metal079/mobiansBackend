import json
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import backend


class LoraSuggestionLimitTests(unittest.IsolatedAsyncioTestCase):
    async def test_third_pending_suggestion_is_accepted_and_fourth_is_rejected(self):
        self.assertEqual(backend.LORA_SUGGESTION_LIMIT, 3)

        suggestion = backend.addLoraSuggestion(
            lora_version_id=12345,
            name="Example LoRA",
            version="v1",
            status="pending",
            is_nsfw=False,
            is_minor=False,
            preview_image="",
        )
        user = {"user_id": "user-1"}

        for pending_count, expected_status in ((2, 200), (3, 429)):
            with self.subTest(pending_count=pending_count):
                cursor = MagicMock()
                cursor.__aenter__ = AsyncMock(return_value=cursor)
                cursor.__aexit__ = AsyncMock(return_value=None)
                cursor.execute = AsyncMock()
                cursor.fetchone = AsyncMock(side_effect=[None, (pending_count,)])

                connection = MagicMock()
                connection.__aenter__ = AsyncMock(return_value=connection)
                connection.__aexit__ = AsyncMock(return_value=None)
                connection.cursor.return_value = cursor

                pool = MagicMock()
                pool.connection.return_value = connection

                with (
                    patch.object(backend, "db_pool", pool),
                    patch.object(
                        backend,
                        "validate_lora_suggestion_version",
                        AsyncMock(return_value="Illustrious"),
                    ) as validate,
                ):
                    response = await backend.add_lora_suggestion(suggestion, user)

                self.assertEqual(response.status_code, expected_status)
                self.assertEqual(cursor.execute.await_count, 3 if pending_count == 2 else 2)
                if pending_count == 3:
                    self.assertIn("3 active suggestions", json.loads(response.body)["detail"])
                    validate.assert_not_awaited()
                else:
                    self.assertEqual(json.loads(response.body)["status"], "success")
                    validate.assert_awaited_once()

    async def test_a_request_is_stored_as_pending_whatever_status_the_client_sends(self):
        # The downloader fetches every request that says "approved"; only an admin may make one say so.
        for sent in ("approved", "downloading", "downloaded", "pending"):
            with self.subTest(sent=sent):
                suggestion = backend.addLoraSuggestion(
                    lora_version_id=12345, name="Example LoRA", version="v1", status=sent,
                    is_nsfw=False, is_minor=False, preview_image="",
                )
                cursor = MagicMock()
                cursor.__aenter__ = AsyncMock(return_value=cursor)
                cursor.__aexit__ = AsyncMock(return_value=None)
                cursor.execute = AsyncMock()
                cursor.fetchone = AsyncMock(side_effect=[None, (0,)])
                connection = MagicMock()
                connection.__aenter__ = AsyncMock(return_value=connection)
                connection.__aexit__ = AsyncMock(return_value=None)
                connection.cursor.return_value = cursor
                pool = MagicMock()
                pool.connection.return_value = connection
                with (
                    patch.object(backend, "db_pool", pool),
                    patch.object(backend, "validate_lora_suggestion_version", AsyncMock(return_value="Illustrious")),
                ):
                    response = await backend.add_lora_suggestion(suggestion, {"user_id": "user-1"})
                self.assertEqual(response.status_code, 200)
                query, parameters = cursor.execute.await_args_list[-1].args
                self.assertIn("INSERT INTO lora_suggestions", query)
                self.assertEqual(parameters[3], "pending")
                self.assertEqual([value for value in parameters if value == sent and sent != "pending"], [])


if __name__ == "__main__":
    unittest.main()
