"""Connecting a second sign-in method to the signed-in account, and the Discord join reward. Fakes only."""
import os
import unittest
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException

import account_linking
import backend
from account_linking import bot_auth_headers, claim_join_reward, claim_join_reward_without_linking, link_provider
from test_checkout_cors import request

ME = "11111111-1111-4111-8111-111111111111"
OTHER = "99999999-9999-4999-8999-999999999999"
GUILD = "1095514548112461924"


def account(**changes):
    return {"user_id": ME, "discord_user_id": None, "google_user_id": "g-me", "email": "me@example.test", "username": "me@example.test",
            "display_name": "Me", "avatar_url": None, "credits": 200, "last_daily_bonus": None, "daily_bonus_streak": 0,
            "is_banned": False, **changes}


class UniqueViolation(Exception):
    pass


class Cursor:
    def __init__(self, fetchone=None, fail_on=None, error=None):
        self.calls, self._one, self.fail_on, self.error = [], list(fetchone or []), fail_on, error

    async def __aenter__(self): return self
    async def __aexit__(self, *args): return False

    async def execute(self, sql, params=None):
        self.calls.append((" ".join(sql.split()), params))
        if self.fail_on and self.fail_on in sql:
            raise self.error or RuntimeError("failed")

    async def fetchone(self): return self._one.pop(0) if self._one else None

    def statements(self, fragment):
        return [(sql, params) for sql, params in self.calls if fragment in sql]


class Connection:
    def __init__(self, cursor):
        self._cursor, self.commits, self.rollbacks = cursor, 0, 0

    def connection(self, *args, **kwargs): return self
    async def __aenter__(self): return self
    async def __aexit__(self, *args): return False
    def cursor(self): return self._cursor
    async def commit(self): self.commits += 1
    async def rollback(self): self.rollbacks += 1


class LinkProviderTests(unittest.IsolatedAsyncioTestCase):
    async def link(self, cursor, user, provider="discord", provider_id="d-1", **options):
        connection = Connection(cursor)
        return await link_provider(connection, cursor, user, provider, provider_id, **options), connection

    async def refused(self, cursor, user, provider="discord", provider_id="d-1"):
        connection = Connection(cursor)
        with self.assertRaises(HTTPException) as error:
            await link_provider(connection, cursor, user, provider, provider_id)
        return error.exception, connection

    async def test_the_sign_in_method_is_attached_to_the_signed_in_account(self):
        cursor = Cursor(fetchone=[None, (ME,)])
        linked, connection = await self.link(cursor, account())
        self.assertEqual(linked["discord_user_id"], "d-1")
        self.assertEqual(linked["user_id"], ME)
        self.assertEqual(linked["google_user_id"], "g-me")            # the existing method is untouched
        (sql, params), = cursor.statements("UPDATE users")
        self.assertIn("SET discord_user_id = %s WHERE id = %s AND discord_user_id IS NULL", sql)
        self.assertEqual(params, ("d-1", ME))
        self.assertEqual(connection.commits, 1)
        self.assertEqual(cursor.statements("INSERT"), [])              # no new account, no bonus, no session
        self.assertEqual(cursor.statements("credit"), [])

    async def test_connecting_google_also_fills_in_a_missing_email(self):
        cursor = Cursor(fetchone=[None, (ME,)])
        linked, _ = await self.link(cursor, account(google_user_id=None, discord_user_id="d-me", email=None),
                                    provider="google", provider_id="g-9", email="new@example.test")
        self.assertEqual((linked["google_user_id"], linked["email"]), ("g-9", "new@example.test"))
        self.assertIn("email = COALESCE(email, %s)", cursor.statements("UPDATE users")[0][0])

    async def test_nobody_signed_in_means_no_link(self):
        error, connection = await self.refused(Cursor(), None)
        self.assertEqual(error.status_code, 401)
        self.assertIn("Sign in first", error.detail)
        self.assertEqual(connection.commits, 0)

    async def test_a_banned_account_cannot_link(self):
        error, _ = await self.refused(Cursor(), account(is_banned=True))
        self.assertEqual(error.status_code, 403)

    async def test_an_account_that_belongs_to_someone_else_is_refused_and_nothing_changes(self):
        cursor = Cursor(fetchone=[(OTHER,)])
        error, connection = await self.refused(cursor, account())
        self.assertEqual(error.status_code, 409)
        self.assertIn("already has its own Mobians account", error.detail)
        self.assertIn("can't be merged", error.detail)
        self.assertEqual(cursor.statements("UPDATE"), [])
        self.assertEqual(connection.commits, 0)

    async def test_a_second_different_account_of_the_same_kind_is_refused(self):
        cursor = Cursor()
        error, _ = await self.refused(cursor, account(discord_user_id="d-already"))
        self.assertEqual(error.status_code, 409)
        self.assertIn("already has a different Discord account connected", error.detail)
        self.assertEqual(error.reason, "different_connected")
        self.assertEqual(cursor.calls, [])

    async def test_connecting_the_same_account_again_changes_nothing(self):
        cursor = Cursor()
        linked, connection = await self.link(cursor, account(discord_user_id="d-1"))
        self.assertEqual(linked["discord_user_id"], "d-1")
        self.assertEqual((cursor.calls, connection.commits), ([], 0))

    async def test_losing_a_race_for_the_same_account_is_reported_not_crashed(self):
        cursor = Cursor(fetchone=[None], fail_on="UPDATE users", error=UniqueViolation("duplicate key value violates unique constraint"))
        error, connection = await self.refused(cursor, account())
        self.assertEqual(error.status_code, 409)
        self.assertIn("already has its own Mobians account", error.detail)
        self.assertEqual(error.reason, "has_own_account")
        self.assertEqual(connection.rollbacks, 1)

    async def test_an_update_that_matches_nothing_is_refused(self):
        error, connection = await self.refused(Cursor(fetchone=[None, None]), account())
        self.assertEqual(error.status_code, 409)
        self.assertEqual((connection.commits, connection.rollbacks), (0, 1))

    async def test_a_missing_provider_id_is_refused(self):
        error, _ = await self.refused(Cursor(), account(), provider_id=None)
        self.assertEqual(error.status_code, 400)


class JoinRewardTests(unittest.IsolatedAsyncioTestCase):
    async def test_someone_not_in_the_server_gets_nothing_and_the_database_is_not_asked(self):
        cursor = Cursor()
        result = await claim_join_reward(Connection(cursor), cursor, ME, "d-1", False, "login")
        self.assertEqual(result, {"status": "not_member", "credits": 100})
        self.assertEqual(cursor.calls, [])

    async def test_a_member_is_paid_once_through_the_database_function(self):
        cursor = Cursor(fetchone=[(True, 100, 300)])
        connection = Connection(cursor)
        result = await claim_join_reward(connection, cursor, ME, 12345, True, "link")
        self.assertEqual(result, {"status": "granted", "credits": 100, "new_balance": 300})
        self.assertEqual(cursor.calls[0], ("SELECT * FROM claim_discord_join_reward(%s, %s, %s)", (ME, "12345", "link")))
        self.assertEqual(connection.commits, 1)

    async def test_a_second_time_is_reported_as_already_claimed(self):
        cursor = Cursor(fetchone=[(False, 0, 300)])
        result = await claim_join_reward(Connection(cursor), cursor, ME, "d-1", True, "login")
        self.assertEqual(result, {"status": "already_claimed", "credits": 100, "new_balance": 300})

    async def test_a_missing_function_never_breaks_a_sign_in(self):
        cursor = Cursor(fail_on="claim_discord_join_reward")
        connection = Connection(cursor)
        with self.assertLogs(account_linking.logger, level="WARNING"):
            result = await claim_join_reward(connection, cursor, ME, "d-1", True, "login")
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(connection.rollbacks, 1)

    async def test_two_accounts_one_person_is_paid_on_the_account_in_use_in_one_all_or_nothing_statement(self):
        cursor = Cursor(fetchone=[(100, 300)])
        connection = Connection(cursor)
        self.assertEqual(await claim_join_reward_without_linking(connection, cursor, ME, 4242, True),
                         {"status": "granted", "credits": 100, "new_balance": 300})
        (sql, params), = cursor.calls                                  # exactly one statement
        self.assertEqual(params, {"user_id": ME, "discord_user_id": "4242", "credits": 100, "source": "other_account"})
        for rule in ["INSERT INTO discord_join_rewards", "ON CONFLICT DO NOTHING",        # never a second reward
                     "me.id = %(user_id)s::uuid AND me.discord_user_id = %(discord_user_id)s::varchar",   # never this account's own Discord
                     "UPDATE users SET credits = users.credits + reward.credits FROM reward",   # paid only if the row went in
                     "'discord_join_bonus', 'Joined the Mobians Discord' FROM paid"]:           # and recorded like any other
            self.assertIn(rule, sql)
        self.assertEqual(connection.commits, 1)

    async def test_without_linking_nothing_is_paid_when_a_reward_already_exists_or_they_are_not_in_the_server(self):
        cursor = Cursor(fetchone=[None])                               # the insert was skipped: a row already exists
        self.assertEqual((await claim_join_reward_without_linking(Connection(cursor), cursor, ME, "4242", True))["status"], "already_claimed")
        untouched = Cursor()
        self.assertEqual((await claim_join_reward_without_linking(Connection(untouched), untouched, ME, "4242", False))["status"], "not_member")
        self.assertEqual(untouched.calls, [])
        broken = Cursor(fail_on="discord_join_rewards", error=RuntimeError("down"))
        connection = Connection(broken)
        with self.assertLogs(account_linking.logger, level="WARNING"):
            self.assertEqual((await claim_join_reward_without_linking(connection, broken, ME, "4242", True))["status"], "unavailable")
        self.assertEqual((connection.commits, connection.rollbacks), (0, 1))

    def test_the_amount_paid_without_linking_is_the_amount_the_database_function_pays(self):
        import re
        from pathlib import Path
        migration = (Path(account_linking.__file__).parent / "migrations" / "067_discord_join_reward.sql").read_text(encoding="utf-8")
        in_function = int(re.search(r"v_amount CONSTANT INTEGER := (\d+);", migration).group(1))
        self.assertEqual(account_linking.DISCORD_JOIN_REWARD_CREDITS, in_function)

    def test_the_bot_gets_the_shared_secret_once_one_is_configured(self):
        with patch.dict(os.environ, {"DISCORD_BOT_SHARED_SECRET": "s3cret"}):
            self.assertEqual(bot_auth_headers(), {"Authorization": "Bearer s3cret"})
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DISCORD_BOT_SHARED_SECRET", None)
            self.assertEqual(bot_auth_headers(), {"Authorization": "YourSecretToken"})   # unchanged for an older bot


class EndpointTests(unittest.IsolatedAsyncioTestCase):
    """The real sign-in endpoints with the provider, the session lookup and the database replaced."""

    def setUp(self):
        self.identity = ({"id": "d-1", "username": "disc", "global_name": "Disc Name", "avatar": "abc"}, [{"id": GUILD}])
        self.upsert = AsyncMock()
        for name, value in [("_fetch_discord_identity", AsyncMock(side_effect=lambda code: self.identity)),
                            ("_fetch_google_identity", AsyncMock(return_value={"sub": "g-9", "email": "new@example.test", "name": "New"})),
                            ("upsert_user", self.upsert)]:
            patcher = patch.object(backend, name, value)
            patcher.start(); self.addCleanup(patcher.stop)
        env = patch.dict(os.environ, {}, clear=False)
        env.start(); self.addCleanup(env.stop)
        os.environ.pop("DISCORD_BOT_IP", None)             # no role lookup in these tests

    def use(self, cursor, current_user):
        connection = Connection(cursor)
        for name, value in [("db_connection", connection.connection), ("get_current_user", AsyncMock(return_value=current_user))]:
            patcher = patch.object(backend, name, value)
            patcher.start(); self.addCleanup(patcher.stop)
        return connection

    async def test_linking_discord_keeps_the_session_adds_no_account_and_pays_the_join_reward(self):
        cursor = Cursor(fetchone=[None, (ME,), (True, 100, 300)])
        self.use(cursor, account())
        status, _, body = await request("POST", "/discord_auth/", {"code": "c", "link": True}, token="my-session")
        self.assertEqual(status, 200)
        self.assertEqual((body["user_id"], body["token"], body["linked"], body["is_new_user"]), (ME, "my-session", True, False))
        self.assertEqual((body["discord_user_id"], body["google_user_id"]), ("d-1", "g-me"))
        self.assertEqual(body["discord_reward"], {"status": "granted", "credits": 100, "new_balance": 300, "discord_name": "Disc Name"})
        self.assertEqual(body["credits"], 300)
        self.assertTrue(body["is_member_of_your_guild"])
        self.upsert.assert_not_awaited()                    # never the create-or-sign-in path
        self.assertEqual(cursor.statements("claim_discord_join_reward")[0][1], (ME, "d-1", "link"))

    async def test_linking_while_not_in_the_server_links_and_says_what_is_missing(self):
        self.identity = (self.identity[0], [{"id": "some-other-server"}])
        cursor = Cursor(fetchone=[None, (ME,)])
        self.use(cursor, account())
        status, _, body = await request("POST", "/discord_auth/", {"code": "c", "link": True}, token="my-session")
        self.assertEqual((status, body["discord_user_id"]), (200, "d-1"))
        self.assertEqual(body["discord_reward"]["status"], "not_member")
        self.assertEqual(body["credits"], 200)
        self.assertEqual(cursor.statements("claim_discord_join_reward"), [])

    async def test_a_link_request_without_a_session_is_refused_before_anything_is_written(self):
        cursor = Cursor()
        self.use(cursor, None)
        status, _, body = await request("POST", "/discord_auth/", {"code": "c", "link": True})
        self.assertEqual(status, 401)
        self.assertIn("Sign in first", body["detail"])
        self.assertEqual(cursor.calls, [])
        self.upsert.assert_not_awaited()

    async def test_a_discord_account_with_its_own_account_is_not_connected_but_the_reward_is_paid_here(self):
        cursor = Cursor(fetchone=[(OTHER,), (100, 300)])              # owned by someone else's row; then the reward goes in
        self.use(cursor, account())
        status, _, body = await request("POST", "/discord_auth/", {"code": "c", "link": True}, token="my-session")
        self.assertEqual(status, 200)
        self.assertEqual(body["discord_reward"], {"status": "granted", "credits": 100, "new_balance": 300, "discord_name": "Disc Name"})
        self.assertEqual((body["credits"], body["user_id"], body["token"]), (300, ME, "my-session"))
        # Nothing was connected, and this account takes nothing else from that Discord account.
        self.assertEqual((body["linked"], body["discord_user_id"], body["google_user_id"]), (False, None, "g-me"))
        self.assertNotIn("has_required_role", body)
        self.assertEqual(cursor.statements("UPDATE users SET discord_user_id"), [])
        self.assertEqual(cursor.statements("claim_discord_join_reward"), [])
        (_, params), = cursor.statements("INSERT INTO discord_join_rewards")
        self.assertEqual(params, {"user_id": ME, "discord_user_id": "d-1", "credits": 100, "source": "other_account"})
        self.assertEqual(body["not_connected_reason"], "has_own_account")
        self.upsert.assert_not_awaited()

    async def test_that_reward_is_never_paid_twice(self):
        cursor = Cursor(fetchone=[(OTHER,), None])                    # the database skipped the insert: already rewarded
        self.use(cursor, account())
        status, _, body = await request("POST", "/discord_auth/", {"code": "c", "link": True}, token="my-session")
        self.assertEqual(status, 409)
        self.assertIn("can't be merged", body["detail"])
        self.assertIn("already been paid", body["detail"])
        self.assertEqual(cursor.statements("UPDATE users SET discord_user_id"), [])

    async def test_with_their_own_account_elsewhere_and_not_in_the_server_they_are_told_to_join(self):
        self.identity = (self.identity[0], [{"id": "some-other-server"}])
        cursor = Cursor(fetchone=[(OTHER,)])
        self.use(cursor, account())
        status, _, body = await request("POST", "/discord_auth/", {"code": "c", "link": True}, token="my-session")
        self.assertEqual((status, body["linked"], body["discord_user_id"], body["credits"]), (200, False, None, 200))
        self.assertEqual(body["discord_reward"]["status"], "not_member")
        self.assertEqual(cursor.statements("INSERT INTO discord_join_rewards"), [])

    async def test_if_the_reward_cannot_be_checked_the_original_refusal_stands(self):
        cursor = Cursor(fetchone=[(OTHER,)], fail_on="discord_join_rewards", error=RuntimeError("down"))
        self.use(cursor, account())
        with self.assertLogs(account_linking.logger, level="WARNING"):
            status, _, body = await request("POST", "/discord_auth/", {"code": "c", "link": True}, token="my-session")
        self.assertEqual(status, 409)
        self.assertIn("Sign out and sign in with Discord", body["detail"])

    async def test_an_account_with_a_different_discord_connected_is_paid_for_a_second_discord_in_the_server(self):
        cursor = Cursor(fetchone=[(100, 300)])                         # no ownership lookup: this account already has one
        self.use(cursor, account(discord_user_id="d-old"))
        with self.assertLogs(level="INFO") as logs:
            status, _, body = await request("POST", "/discord_auth/", {"code": "c", "link": True}, token="my-session")
        self.assertEqual(status, 200)
        self.assertEqual(body["discord_reward"]["status"], "granted")
        self.assertEqual((body["credits"], body["linked"], body["not_connected_reason"], body["discord_user_id"]),
                         (300, False, "different_connected", "d-old"))  # keeps the Discord it had
        (_, params), = cursor.statements("INSERT INTO discord_join_rewards")
        self.assertEqual(params, {"user_id": ME, "discord_user_id": "d-1", "credits": 100, "source": "second_discord"})
        self.assertEqual(cursor.statements("UPDATE users SET discord_user_id"), [])
        self.assertTrue(any("discord_connect_refused reason=different_connected reward=granted" in line for line in logs.output))

    async def test_a_second_discord_is_not_paid_when_the_account_already_had_its_reward(self):
        cursor = Cursor(fetchone=[None])
        self.use(cursor, account(discord_user_id="d-old"))
        status, _, body = await request("POST", "/discord_auth/", {"code": "c", "link": True}, token="my-session")
        self.assertEqual(status, 409)
        self.assertIn("already has a different Discord account connected", body["detail"])
        self.assertIn("already been paid", body["detail"])

    async def test_not_in_the_server_names_the_discord_account_that_was_checked(self):
        self.identity = (self.identity[0], [{"id": "some-other-server"}])
        cursor = Cursor()
        self.use(cursor, account(discord_user_id="d-old"))
        status, _, body = await request("POST", "/discord_auth/", {"code": "c", "link": True}, token="my-session")
        self.assertEqual((status, body["discord_reward"]["status"], body["discord_reward"]["discord_name"]), (200, "not_member", "Disc Name"))
        self.assertEqual(cursor.statements("INSERT INTO discord_join_rewards"), [])

    async def test_a_google_account_with_its_own_account_is_still_simply_refused(self):
        cursor = Cursor(fetchone=[(OTHER,)])
        self.use(cursor, account(google_user_id=None, discord_user_id="d-me"))
        status, _, body = await request("POST", "/google_auth/", {"code": "c", "link": True}, token="my-session")
        self.assertEqual(status, 409)
        self.assertIn("can't be merged", body["detail"])
        self.assertEqual(len(cursor.calls), 1)                        # the ownership check, and nothing after it

    async def test_linking_google_attaches_it_to_the_signed_in_account(self):
        cursor = Cursor(fetchone=[None, (ME,)])
        self.use(cursor, account(google_user_id=None, discord_user_id="d-me", email=None))
        status, _, body = await request("POST", "/google_auth/", {"code": "c", "link": True}, token="my-session")
        self.assertEqual(status, 200)
        self.assertEqual((body["google_user_id"], body["discord_user_id"], body["email"], body["token"]),
                         ("g-9", "d-me", "new@example.test", "my-session"))
        self.assertTrue(body["linked"])
        self.upsert.assert_not_awaited()

    async def test_an_ordinary_discord_sign_in_reports_both_methods_and_pays_a_member_once(self):
        self.upsert.return_value = {"user_id": ME, "discord_user_id": "d-1", "google_user_id": "g-me", "email": "me@example.test",
                                    "credits": 200, "token": "new-session", "last_daily_bonus": None, "daily_bonus_streak": 0, "is_new_user": False}
        cursor = Cursor(fetchone=[(True, 100, 300)])
        self.use(cursor, None)
        status, _, body = await request("POST", "/discord_auth/", {"code": "c", "attribution": {"utm_source": "x"}})
        self.assertEqual(status, 200)
        self.assertEqual((body["token"], body["google_user_id"], body["credits"]), ("new-session", "g-me", 300))
        self.assertEqual(body["discord_reward"]["status"], "granted")
        self.assertEqual(self.upsert.await_args.kwargs["signup_attribution"], {"utm_source": "x"})
        self.assertEqual(cursor.statements("claim_discord_join_reward")[0][1], (ME, "d-1", "login"))

    async def test_a_reward_problem_never_fails_an_ordinary_sign_in(self):
        self.upsert.return_value = {"user_id": ME, "discord_user_id": "d-1", "google_user_id": None, "email": None, "credits": 200,
                                    "token": "new-session", "last_daily_bonus": None, "daily_bonus_streak": 0, "is_new_user": True}
        self.use(Cursor(fail_on="claim_discord_join_reward"), None)
        with self.assertLogs(account_linking.logger, level="WARNING"):
            status, _, body = await request("POST", "/discord_auth/", {"code": "c"})
        self.assertEqual((status, body["token"], body["credits"], body["is_new_user"]), (200, "new-session", 200, True))
        self.assertEqual(body["discord_reward"]["status"], "unavailable")

    async def test_an_ordinary_google_sign_in_reports_a_connected_discord_account(self):
        self.upsert.return_value = {"user_id": ME, "discord_user_id": "d-me", "google_user_id": "g-9", "email": "new@example.test",
                                    "credits": 200, "token": "new-session", "last_daily_bonus": None, "daily_bonus_streak": 0, "is_new_user": False}
        self.use(Cursor(), None)
        status, _, body = await request("POST", "/google_auth/", {"code": "c"})
        self.assertEqual((status, body["discord_user_id"], body["google_user_id"]), (200, "d-me", "g-9"))


if __name__ == "__main__":
    unittest.main()
