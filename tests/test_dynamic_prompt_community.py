import unittest
import json
from unittest.mock import patch

from fastapi import HTTPException

from backend import (
    _allowed_dynamic_prompt_wildcard_ids,
    _community_template_response,
    _extract_dynamic_prompt_template_ids,
    _custom_category_namespace_for_user,
    _custom_category_namespace_slug,
    _custom_category_slug,
    _custom_category_token,
    _extract_dynamic_prompt_wildcard_ids,
    _prepare_dynamic_prompt_template_for_expansion,
    _has_dynamic_prompt_syntax,
    _normalize_custom_category_entries,
    _normalize_community_template_tags,
    _resolve_updated_custom_category_token,
    _resolve_dynamic_prompt_request,
    _validate_community_dynamic_prompt_template,
    _validate_custom_dynamic_prompt_category,
    admin_hide_dynamic_prompt_category,
    admin_list_dynamic_prompt_categories,
    admin_list_dynamic_prompt_templates,
    admin_restore_dynamic_prompt_category,
    admin_restore_dynamic_prompt_template,
    delete_user_dynamic_prompt_category,
    delete_user_dynamic_prompt_template,
    import_dynamic_prompt_category,
    import_dynamic_prompt_template,
    share_user_dynamic_prompt_category,
    share_user_dynamic_prompt_template,
    upvote_dynamic_prompt_category,
    upvote_dynamic_prompt_template,
    update_user_dynamic_prompt_template,
    DynamicPromptingConfig,
)
from dynamic_prompts import public_library, wildcard_root_map


async def fake_dynamic_prompt_assets(*args, **kwargs):
    return {
        "library": public_library(),
        "root_map": wildcard_root_map(),
    }


class FakeNamespaceCursor:
    def __init__(self, existing_token=None, conflicting_namespaces=None, conflicting_tokens=None):
        self.existing_token = existing_token
        self.conflicting_namespaces = set(conflicting_namespaces or [])
        self.conflicting_tokens = set(conflicting_tokens or [])
        self.last_query = ""
        self.last_params = ()

    async def execute(self, query, params):
        self.last_query = str(query)
        self.last_params = params

    async def fetchone(self):
        if "SELECT token" in self.last_query:
            return (self.existing_token,) if self.existing_token else None

        if "FROM dynamic_prompt.custom_categories" in self.last_query and "token = %s" in self.last_query:
            candidate = str(self.last_params[-1]) if self.last_params else ""
            return (1,) if candidate in self.conflicting_tokens else None

        token_pattern = str(self.last_params[1]) if len(self.last_params) > 1 else ""
        namespace = token_pattern.replace("\\_", "_").removeprefix("_").removesuffix("/%")
        return (1,) if namespace in self.conflicting_namespaces else None


class FakeAsyncCursor:
    def __init__(self, fetchone_results=None, fetchall_result=None):
        self.fetchone_results = list(fetchone_results or [])
        self.fetchall_result = list(fetchall_result or [])
        self.last_query = ""
        self.last_params = ()
        self.executed_queries = []
        self.executed_params = []

    async def execute(self, query, params=()):
        self.last_query = str(query)
        self.last_params = params
        self.executed_queries.append(self.last_query)
        self.executed_params.append(params)

    async def fetchone(self):
        if self.fetchone_results:
            return self.fetchone_results.pop(0)
        return None

    async def fetchall(self):
        return list(self.fetchall_result)

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


class FakeAsyncConnection:
    def __init__(self, cursor):
        self.cursor_obj = cursor
        self.committed = False

    def cursor(self):
        return self.cursor_obj

    async def commit(self):
        self.committed = True

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


class FakeAsyncPool:
    def __init__(self, cursor):
        self.connection_obj = FakeAsyncConnection(cursor)

    def connection(self):
        return self.connection_obj


class CommunityDynamicPromptTests(unittest.IsolatedAsyncioTestCase):
    def test_detects_dynamic_prompt_syntax(self):
        self.assertTrue(_has_dynamic_prompt_syntax("_mobian/characters_, {heroic|playful}"))
        self.assertTrue(_has_dynamic_prompt_syntax("A {heroic|playful} pose"))
        self.assertTrue(_has_dynamic_prompt_syntax("__mobian/character-spotlight__"))
        self.assertFalse(_has_dynamic_prompt_syntax("A normal static prompt"))

        allowed_wildcards = {category["id"] for category in public_library()["categories"]}
        self.assertTrue(_has_dynamic_prompt_syntax("_mobian/characters_", allowed_wildcards))
        self.assertFalse(_has_dynamic_prompt_syntax("_mobian/not-real_", allowed_wildcards))

    def test_extracts_wildcard_ids(self):
        self.assertEqual(
            _extract_dynamic_prompt_wildcard_ids("_mobian/scenes_, _mobian/characters_, _mobian/scenes_"),
            ["mobian/characters", "mobian/scenes"],
        )
        self.assertEqual(
            _extract_dynamic_prompt_template_ids("__mobian/character-spotlight__, _mobian/scenes_"),
            ["mobian/character-spotlight"],
        )

    def test_resolves_typed_dynamic_syntax_without_enabled_config(self):
        result = _resolve_dynamic_prompt_request(
            "A {heroic|playful} Sonic-style portrait",
            DynamicPromptingConfig(enabled=False),
        )

        self.assertIsNotNone(result)
        template, config = result
        self.assertEqual(template, "A {heroic|playful} Sonic-style portrait")
        self.assertTrue(config.enabled)
        self.assertEqual(config.template, "A {heroic|playful} Sonic-style portrait")

    def test_does_not_resolve_bare_wildcard_paths(self):
        result = _resolve_dynamic_prompt_request(
            "mobian/characters, mobian/poses, mobian/scenes",
            DynamicPromptingConfig(enabled=False),
        )

        self.assertIsNone(result)

    def test_resolves_known_wildcard_tokens(self):
        allowed_wildcards = {category["id"] for category in public_library()["categories"]}
        result = _resolve_dynamic_prompt_request(
            "A portrait of _mobian/characters_",
            DynamicPromptingConfig(enabled=False),
            allowed_wildcards,
        )

        self.assertIsNotNone(result)
        template, config = result
        self.assertEqual(template, "A portrait of _mobian/characters_")
        self.assertTrue(config.enabled)

    def test_does_not_auto_resolve_unknown_wildcard_tokens(self):
        allowed_wildcards = {category["id"] for category in public_library()["categories"]}
        result = _resolve_dynamic_prompt_request(
            "A portrait of _mobian/not-real_",
            DynamicPromptingConfig(enabled=False),
            allowed_wildcards,
        )

        self.assertIsNone(result)

    def test_normalizes_tags(self):
        self.assertEqual(
            _normalize_community_template_tags([" Hero Pose ", "hero pose", "Scene!", ""]),
            ["hero-pose", "scene"],
        )

    def test_normalizes_custom_category_entries(self):
        self.assertEqual(
            _normalize_custom_category_entries([" heroic pose ", "heroic   pose", "neon city", ""]),
            ["heroic pose", "neon city"],
        )

    def test_creates_friendly_custom_category_tokens(self):
        self.assertEqual(_custom_category_slug("Mood Ideas!"), "mood-ideas")
        self.assertEqual(
            _custom_category_namespace_slug(
                {
                    "user_id": "bffde430-c3d5-4f9f-9560-0b1049c9e143",
                    "username": "sonic.fan@gmail.com",
                    "display_name": "Sonic Fan!!!",
                }
            ),
            "sonicfan",
        )
        self.assertEqual(
            _custom_category_token("bffde430-c3d5-4f9f-9560-0b1049c9e143", "Mood Ideas!", "sonicfan"),
            "_sonicfan/mood-ideas_",
        )
        self.assertEqual(
            _custom_category_token("bffde430-c3d5-4f9f-9560-0b1049c9e143"),
            "_custom/bffde430-c3d5-4f9f-9560-0b1049c9e143_",
        )

    def test_reserved_custom_namespace_uses_user_id_fallback(self):
        self.assertEqual(
            _custom_category_namespace_slug(
                {
                    "user_id": "bffde430-c3d5-4f9f-9560-0b1049c9e143",
                    "username": "custom",
                }
            ),
            "user-bffde430",
        )

    def test_email_username_uses_local_part_namespace(self):
        self.assertEqual(
            _custom_category_namespace_slug(
                {
                    "user_id": "bffde430-c3d5-4f9f-9560-0b1049c9e143",
                    "username": "hussamadem8@gmail.com",
                    "email": "private@example.com",
                    "display_name": "private@example.com",
                }
            ),
            "hussamadem8",
        )

    async def test_display_name_conflict_falls_back_to_username_namespace(self):
        namespace = await _custom_category_namespace_for_user(
            FakeNamespaceCursor(conflicting_namespaces={"hussamadem"}),
            {
                "user_id": "bffde430-c3d5-4f9f-9560-0b1049c9e143",
                "display_name": "Hussam Adem",
                "username": "hussamadem8@gmail.com",
            },
        )

        self.assertEqual(namespace, "hussamadem8")

    async def test_display_and_username_conflicts_fall_back_to_user_id_namespace(self):
        namespace = await _custom_category_namespace_for_user(
            FakeNamespaceCursor(conflicting_namespaces={"hussamadem", "hussamadem8"}),
            {
                "user_id": "bffde430-c3d5-4f9f-9560-0b1049c9e143",
                "display_name": "Hussam Adem",
                "username": "hussamadem8@gmail.com",
            },
        )

        self.assertEqual(namespace, "user-bffde430")

    def test_allowed_wildcards_ignore_custom_category_aliases(self):
        allowed = _allowed_dynamic_prompt_wildcard_ids(
            {
                "library": {
                    "categories": [
                        {
                            "id": "sonicfan/mood-ideas",
                            "aliases": ["custom/bffde430-c3d5-4f9f-9560-0b1049c9e143"],
                        }
                    ]
                }
            }
        )

        self.assertIn("sonicfan/mood-ideas", allowed)
        self.assertNotIn("custom/bffde430-c3d5-4f9f-9560-0b1049c9e143", allowed)

    def test_validates_custom_category_payload(self):
        result = _validate_custom_dynamic_prompt_category(
            "Mood Ideas",
            "Reusable moods.",
            ["confident smile", "focused stare"],
            [" Mood ", "SFW"],
        )

        self.assertEqual(result["title"], "Mood Ideas")
        self.assertEqual(result["entries"], ["confident smile", "focused stare"])
        self.assertEqual(result["tags"], ["mood", "sfw"])

    async def test_updated_custom_category_token_tracks_renamed_title(self):
        token = await _resolve_updated_custom_category_token(
            FakeNamespaceCursor(existing_token="_metal/quality-tags_"),
            {
                "user_id": "bffde430-c3d5-4f9f-9560-0b1049c9e143",
                "display_name": "Metal",
                "username": "metal@example.com",
            },
            "bffde430-c3d5-4f9f-9560-0b1049c9e143",
            "Quality",
            "_metal/quality-tags_",
        )

        self.assertEqual(token, "_metal/quality_")

    async def test_updated_custom_category_token_reuses_current_token_without_self_collision(self):
        token = await _resolve_updated_custom_category_token(
            FakeNamespaceCursor(existing_token="_metal/quality-tags_"),
            {
                "user_id": "bffde430-c3d5-4f9f-9560-0b1049c9e143",
                "display_name": "Metal",
                "username": "metal@example.com",
            },
            "bffde430-c3d5-4f9f-9560-0b1049c9e143",
            "Quality Tags",
            "_metal/quality-tags_",
        )

        self.assertEqual(token, "_metal/quality-tags_")

    async def test_validates_known_wildcards(self):
        with patch("backend._load_dynamic_prompt_assets", fake_dynamic_prompt_assets):
            result = await _validate_community_dynamic_prompt_template(
                "Character Spotlight",
                "A solid community starter.",
                "_mobian/characters_, _mobian/scenes_, {heroic|playful}",
                ["Spotlight"],
            )

        self.assertEqual(result["title"], "Character Spotlight")
        self.assertEqual(result["tags"], ["spotlight"])
        self.assertGreaterEqual(len(result["preview_samples"]), 1)

    async def test_preserves_bare_paths_as_literal_text(self):
        with patch("backend._load_dynamic_prompt_assets", fake_dynamic_prompt_assets):
            result = await _validate_community_dynamic_prompt_template(
                "Bare Token Starter",
                "A solid community starter.",
                "mobian/characters, mobian/scenes, {heroic|playful}",
                ["Spotlight"],
            )

        self.assertEqual(result["template"], "mobian/characters, mobian/scenes, {heroic|playful}")
        self.assertGreaterEqual(len(result["preview_samples"]), 1)

    async def test_rejects_bare_paths_without_actual_syntax(self):
        with patch("backend._load_dynamic_prompt_assets", fake_dynamic_prompt_assets):
            with self.assertRaises(HTTPException) as context:
                await _validate_community_dynamic_prompt_template(
                    "Bare Token Starter",
                    "A solid community starter.",
                    "mobian/characters, mobian/scenes",
                    ["Spotlight"],
                )

        self.assertEqual(context.exception.status_code, 400)
        self.assertIn("Template must include dynamic prompt syntax", context.exception.detail)

    async def test_rejects_unknown_wildcards(self):
        with patch("backend._load_dynamic_prompt_assets", fake_dynamic_prompt_assets):
            with self.assertRaises(HTTPException) as context:
                await _validate_community_dynamic_prompt_template(
                    "Bad Token",
                    "",
                    "_not/allowed_, {heroic|playful}",
                    [],
                )

        self.assertEqual(context.exception.status_code, 400)
        self.assertIn("Unknown category token", context.exception.detail)

    async def test_template_token_inlines_starter_before_expansion(self):
        assets = await fake_dynamic_prompt_assets()

        result = await _prepare_dynamic_prompt_template_for_expansion(
            "__mobian/character-spotlight__",
            None,
            assets,
        )

        self.assertIn("__mobian/characters__", result)
        self.assertNotIn("mobian/character-spotlight", result)
        self.assertEqual(_extract_dynamic_prompt_wildcard_ids(result), [])

    async def test_saved_template_rejects_nested_template_token(self):
        with patch("backend._load_dynamic_prompt_assets", fake_dynamic_prompt_assets):
            with self.assertRaises(HTTPException) as context:
                await _validate_community_dynamic_prompt_template(
                    "Nested Starter",
                    "",
                    "__mobian/character-spotlight__",
                    [],
                )

        self.assertEqual(context.exception.status_code, 400)
        self.assertIn("not other template tokens", context.exception.detail)

    async def test_admin_template_list_all_excludes_private_status(self):
        cursor = FakeAsyncCursor(fetchall_result=[])

        with patch("backend.db_pool", FakeAsyncPool(cursor)):
            response = await admin_list_dynamic_prompt_templates(status="all", user={"user_id": "admin"})

        payload = json.loads(response.body)
        self.assertEqual(payload["status"], "all")
        self.assertIn("t.status <> 'private'", cursor.last_query)

    async def test_admin_category_list_all_excludes_private_status(self):
        cursor = FakeAsyncCursor(fetchall_result=[])

        with patch("backend.db_pool", FakeAsyncPool(cursor)):
            response = await admin_list_dynamic_prompt_categories(status="all", user={"user_id": "admin"})

        payload = json.loads(response.body)
        self.assertEqual(payload["status"], "all")
        self.assertIn("c.status <> 'private'", cursor.last_query)

    async def test_admin_restore_template_unhides_previous_state(self):
        cursor = FakeAsyncCursor(fetchone_results=[("template-1",)])
        hidden = {
            "id": "template-1",
            "title": "Heroic Starter",
            "status": "hidden",
            "approved_at": "2026-05-16T12:00:00Z",
            "rejection_reason": None,
        }
        restored = {**hidden, "status": "approved"}

        with patch("backend.db_pool", FakeAsyncPool(cursor)), patch(
            "backend._fetch_community_template",
            side_effect=[hidden, restored],
        ):
            response = await admin_restore_dynamic_prompt_template("template-1", user={"user_id": "admin"})

        payload = json.loads(response.body)
        self.assertEqual(payload["template"]["status"], "approved")
        self.assertIn("WHEN approved_at IS NOT NULL THEN 'approved'", cursor.last_query)

    async def test_admin_hide_category_rejects_private_rows(self):
        with patch("backend._fetch_custom_category", return_value={"id": "cat-1", "status": "private", "title": "Private"}):
            with self.assertRaises(HTTPException) as context:
                await admin_hide_dynamic_prompt_category("cat-1", user={"user_id": "admin"})

        self.assertEqual(context.exception.status_code, 409)
        self.assertIn("Private categories cannot be moderated", context.exception.detail)

    async def test_admin_restore_category_makes_hidden_category_public(self):
        cursor = FakeAsyncCursor(fetchone_results=[("cat-1",)])
        pool = FakeAsyncPool(cursor)
        hidden = {
            "id": "cat-1",
            "title": "Mood Ideas",
            "status": "hidden",
        }
        restored = {**hidden, "status": "public"}

        with patch("backend.db_pool", pool), patch(
            "backend._fetch_custom_category",
            side_effect=[hidden, restored],
        ):
            response = await admin_restore_dynamic_prompt_category("cat-1", user={"user_id": "admin"})

        payload = json.loads(response.body)
        self.assertEqual(payload["category"]["status"], "public")
        self.assertTrue(pool.connection_obj.committed)

    async def test_user_delete_template_removes_row(self):
        cursor = FakeAsyncCursor()
        pool = FakeAsyncPool(cursor)

        with patch("backend.db_pool", pool), patch(
            "backend._fetch_community_template",
            return_value={"id": "template-1", "status": "private", "title": "Saved Starter"},
        ):
            response = await delete_user_dynamic_prompt_template("template-1", user={"user_id": "user-1"})

        payload = json.loads(response.body)
        self.assertTrue(payload["success"])
        self.assertIn("DELETE FROM dynamic_prompt.templates", cursor.last_query)
        self.assertNotIn("SET status = 'hidden'", cursor.last_query)
        self.assertEqual(cursor.last_params, ("template-1", "user-1"))
        self.assertTrue(pool.connection_obj.committed)

    async def test_user_delete_category_removes_row(self):
        cursor = FakeAsyncCursor()
        pool = FakeAsyncPool(cursor)

        with patch("backend.db_pool", pool), patch(
            "backend._fetch_custom_category",
            return_value={"id": "cat-1", "status": "private", "title": "Mood Ideas"},
        ):
            response = await delete_user_dynamic_prompt_category("cat-1", user={"user_id": "user-1"})

        payload = json.loads(response.body)
        self.assertTrue(payload["success"])
        self.assertIn("DELETE FROM dynamic_prompt.custom_categories", cursor.last_query)
        self.assertNotIn("SET status = 'hidden'", cursor.last_query)
        self.assertEqual(cursor.last_params, ("cat-1", "user-1"))
        self.assertTrue(pool.connection_obj.committed)

    async def test_user_import_template_rejects_own_template(self):
        with patch(
            "backend._fetch_community_template",
            return_value={"id": "template-1", "user_id": "user-1", "source_template_id": None},
        ):
            with self.assertRaises(HTTPException) as context:
                await import_dynamic_prompt_template("template-1", user={"user_id": "user-1"})

        self.assertEqual(context.exception.status_code, 400)
        self.assertIn("cannot import your own template", context.exception.detail.lower())

    async def test_user_import_template_rejects_imported_community_copy(self):
        with patch(
            "backend._fetch_community_template",
            return_value={"id": "template-1", "user_id": "user-2", "source_template_id": "template-source-1"},
        ):
            with self.assertRaises(HTTPException) as context:
                await import_dynamic_prompt_template("template-1", user={"user_id": "user-1"})

        self.assertEqual(context.exception.status_code, 400)
        self.assertIn("cannot be imported again", context.exception.detail.lower())

    async def test_user_import_category_rejects_own_category(self):
        with patch(
            "backend._fetch_custom_category",
            return_value={"id": "cat-1", "user_id": "user-1", "source_category_id": None},
        ):
            with self.assertRaises(HTTPException) as context:
                await import_dynamic_prompt_category("cat-1", user={"user_id": "user-1"})

        self.assertEqual(context.exception.status_code, 400)
        self.assertIn("cannot import your own category", context.exception.detail.lower())

    async def test_user_import_category_rejects_imported_community_copy(self):
        with patch(
            "backend._fetch_custom_category",
            return_value={"id": "cat-1", "user_id": "user-2", "source_category_id": "cat-source-1"},
        ):
            with self.assertRaises(HTTPException) as context:
                await import_dynamic_prompt_category("cat-1", user={"user_id": "user-1"})

        self.assertEqual(context.exception.status_code, 400)
        self.assertIn("cannot be imported again", context.exception.detail.lower())

    async def test_user_share_template_rejects_imported_private_copy(self):
        with patch(
            "backend._fetch_community_template",
            return_value={
                "id": "template-1",
                "status": "private",
                "source_template_id": "template-source-1",
                "title": "Imported Template",
                "description": "",
                "template": "A {heroic|playful} hero",
                "tags": [],
            },
        ):
            with self.assertRaises(HTTPException) as context:
                await share_user_dynamic_prompt_template("template-1", user={"user_id": "user-1"})

        self.assertEqual(context.exception.status_code, 400)
        self.assertIn("cannot be shared", context.exception.detail.lower())

    async def test_user_share_category_rejects_imported_private_copy(self):
        with patch(
            "backend._fetch_custom_category",
            return_value={
                "id": "cat-1",
                "status": "private",
                "source_category_id": "cat-source-1",
                "title": "Imported Category",
                "entries": ["heroic", "playful"],
            },
        ):
            with self.assertRaises(HTTPException) as context:
                await share_user_dynamic_prompt_category("cat-1", user={"user_id": "user-1"})

        self.assertEqual(context.exception.status_code, 400)
        self.assertIn("cannot be shared", context.exception.detail.lower())

    async def test_template_upvote_awards_creator_and_voter_credits(self):
        cursor = FakeAsyncCursor(fetchone_results=[
            (1,),
            ("reward-1",),
            ("creator-user",),
            ("voter-user",),
            (500,),
            ("creator-tx",),
            (0,),
            (115,),
            ("voter-tx",),
        ])
        pool = FakeAsyncPool(cursor)
        template = {
            "id": "template-1",
            "user_id": "creator-user",
            "title": "Hero Starter",
            "upvote_count": 0,
        }
        updated = {**template, "upvote_count": 1, "has_upvoted": True}

        with patch("backend.db_pool", pool), patch(
            "backend._fetch_community_template",
            side_effect=[template, updated],
        ):
            response = await upvote_dynamic_prompt_template("template-1", user={"user_id": "voter-user"})

        payload = json.loads(response.body)
        self.assertEqual(payload["template"]["upvote_count"], 1)
        self.assertEqual(payload["vote_reward"]["creator_credits_awarded"], 100)
        self.assertEqual(payload["vote_reward"]["voter_credits_awarded"], 15)
        self.assertEqual(payload["vote_reward"]["voter_balance_after"], 115)
        self.assertTrue(pool.connection_obj.committed)
        self.assertTrue(any("dynamic_prompt.vote_credit_rewards" in query for query in cursor.executed_queries))
        credit_transactions = [params for params in cursor.executed_params if len(params) >= 4 and params[3] in {
            "dynamic_template_vote_received",
            "dynamic_template_vote_given",
        }]
        self.assertEqual(len(credit_transactions), 2)
        self.assertEqual(credit_transactions[0][:4], ("creator-user", 100, 500, "dynamic_template_vote_received"))
        self.assertEqual(credit_transactions[1][:4], ("voter-user", 15, 115, "dynamic_template_vote_given"))

    async def test_category_upvote_awards_creator_and_voter_credits(self):
        cursor = FakeAsyncCursor(fetchone_results=[
            (1,),
            ("reward-1",),
            ("creator-user",),
            ("voter-user",),
            (900,),
            ("creator-tx",),
            (0,),
            (215,),
            ("voter-tx",),
        ])
        category = {
            "id": "cat-1",
            "user_id": "creator-user",
            "title": "Mood Ideas",
            "upvote_count": 0,
        }
        updated = {**category, "upvote_count": 1, "has_upvoted": True}

        with patch("backend.db_pool", FakeAsyncPool(cursor)), patch(
            "backend._fetch_custom_category",
            side_effect=[category, updated],
        ):
            response = await upvote_dynamic_prompt_category("cat-1", user={"user_id": "voter-user"})

        payload = json.loads(response.body)
        self.assertEqual(payload["category"]["upvote_count"], 1)
        self.assertEqual(payload["vote_reward"]["creator_credits_awarded"], 100)
        self.assertEqual(payload["vote_reward"]["voter_credits_awarded"], 15)
        self.assertEqual(payload["vote_reward"]["voter_balance_after"], 215)
        self.assertIn("dynamic_category_vote_given", [params[1] for params in cursor.executed_params if len(params) == 2])
        credit_transactions = [params for params in cursor.executed_params if len(params) >= 4 and params[3] in {
            "dynamic_category_vote_received",
            "dynamic_category_vote_given",
        }]
        self.assertEqual(len(credit_transactions), 2)

    async def test_template_revote_does_not_award_again_after_ledger_conflict(self):
        cursor = FakeAsyncCursor(fetchone_results=[(1,), None])
        template = {
            "id": "template-1",
            "user_id": "creator-user",
            "title": "Hero Starter",
            "upvote_count": 0,
        }
        updated = {**template, "upvote_count": 1, "has_upvoted": True}

        with patch("backend.db_pool", FakeAsyncPool(cursor)), patch(
            "backend._fetch_community_template",
            side_effect=[template, updated],
        ):
            response = await upvote_dynamic_prompt_template("template-1", user={"user_id": "voter-user"})

        payload = json.loads(response.body)
        self.assertEqual(payload["vote_reward"]["creator_credits_awarded"], 0)
        self.assertEqual(payload["vote_reward"]["voter_credits_awarded"], 0)
        self.assertEqual(payload["vote_reward"]["voter_reward_skipped_reason"], "already_rewarded")
        self.assertFalse(any("INSERT INTO public.credit_transactions" in query for query in cursor.executed_queries))

    async def test_duplicate_template_upvote_does_not_attempt_reward(self):
        cursor = FakeAsyncCursor(fetchone_results=[None])
        template = {
            "id": "template-1",
            "user_id": "creator-user",
            "title": "Hero Starter",
            "upvote_count": 1,
        }

        with patch("backend.db_pool", FakeAsyncPool(cursor)), patch(
            "backend._fetch_community_template",
            side_effect=[template, template],
        ):
            response = await upvote_dynamic_prompt_template("template-1", user={"user_id": "voter-user"})

        payload = json.loads(response.body)
        self.assertNotIn("vote_reward", payload)
        self.assertFalse(any("dynamic_prompt.vote_credit_rewards" in query for query in cursor.executed_queries))
        self.assertFalse(any("INSERT INTO public.credit_transactions" in query for query in cursor.executed_queries))

    async def test_template_voter_daily_cap_skips_voter_but_pays_creator(self):
        cursor = FakeAsyncCursor(fetchone_results=[
            (1,),
            ("reward-1",),
            ("creator-user",),
            ("voter-user",),
            (500,),
            ("creator-tx",),
            (3,),
        ])
        template = {
            "id": "template-1",
            "user_id": "creator-user",
            "title": "Hero Starter",
            "upvote_count": 0,
        }
        updated = {**template, "upvote_count": 1, "has_upvoted": True}

        with patch("backend.db_pool", FakeAsyncPool(cursor)), patch(
            "backend._fetch_community_template",
            side_effect=[template, updated],
        ):
            response = await upvote_dynamic_prompt_template("template-1", user={"user_id": "voter-user"})

        payload = json.loads(response.body)
        self.assertEqual(payload["vote_reward"]["creator_credits_awarded"], 100)
        self.assertEqual(payload["vote_reward"]["voter_credits_awarded"], 0)
        self.assertIsNone(payload["vote_reward"]["voter_balance_after"])
        self.assertEqual(payload["vote_reward"]["voter_reward_skipped_reason"], "daily_cap_reached")
        credit_transactions = [params for params in cursor.executed_params if len(params) >= 4 and params[3].startswith("dynamic_template_vote")]
        self.assertEqual(len(credit_transactions), 1)
        self.assertEqual(credit_transactions[0][:4], ("creator-user", 100, 500, "dynamic_template_vote_received"))

    async def test_self_upvote_rejects_before_credit_work(self):
        with patch(
            "backend._fetch_community_template",
            return_value={"id": "template-1", "user_id": "user-1", "title": "Hero Starter"},
        ):
            with self.assertRaises(HTTPException) as context:
                await upvote_dynamic_prompt_template("template-1", user={"user_id": "user-1"})

        self.assertEqual(context.exception.status_code, 400)
        self.assertIn("cannot upvote your own template", context.exception.detail.lower())

    async def test_update_imported_template_detaches_it_after_real_edit(self):
        cursor = FakeAsyncCursor(fetchone_results=[("template-source-1",)])
        pool = FakeAsyncPool(cursor)
        existing = {
            "id": "template-1",
            "user_id": "user-1",
            "title": "Imported Template",
            "description": "Old description",
            "template": "A hero",
            "token": "__user/imported-template__",
            "tags": ["hero"],
            "status": "private",
            "source_template_id": "template-source-1",
            "source_snapshot_updated_at": "2026-05-22T00:00:00Z",
        }
        detached = {
            **existing,
            "title": "Remixed Template",
            "description": "New description",
            "template": "A {heroic|playful} hero",
            "tags": ["hero", "remix"],
            "source_template_id": None,
            "source_snapshot_updated_at": None,
            "source_author_display_name": None,
        }

        with patch("backend.db_pool", pool), patch(
            "backend._fetch_community_template",
            side_effect=[existing, detached],
        ), patch(
            "backend._validate_community_dynamic_prompt_template",
            return_value={
                "title": "Remixed Template",
                "description": "New description",
                "template": "A {heroic|playful} hero",
                "tags": ["hero", "remix"],
                "preview_samples": ["A heroic hero"],
            },
        ):
            response = await update_user_dynamic_prompt_template(
                "template-1",
                request=type("Request", (), {
                    "title": "Remixed Template",
                    "description": "New description",
                    "template": "A {heroic|playful} hero",
                    "tags": ["hero", "remix"],
                })(),
                user={"user_id": "user-1"},
            )

        payload = json.loads(response.body)
        self.assertIsNone(payload["template"]["source_template_id"])
        self.assertTrue(any("DELETE FROM dynamic_prompt.template_imports" in query for query in cursor.executed_queries))
        self.assertTrue(any("SET import_count = GREATEST(import_count - 1, 0)" in query for query in cursor.executed_queries))
        self.assertTrue(any("source_template_id = %s" in query for query in cursor.executed_queries))
        self.assertTrue(pool.connection_obj.committed)

    def test_community_template_response_includes_source_author(self):
        response = _community_template_response((
            "template-1",
            "user-1",
            "Hero Starter",
            "",
            "A hero",
            ["hero"],
            "private",
            None,
            "source-template-1",
            None,
            0,
            0,
            None,
            None,
            None,
            None,
            None,
            "Current User",
            False,
            False,
            None,
            "Original Creator",
        ))

        self.assertEqual(response["source_author_display_name"], "Original Creator")


if __name__ == "__main__":
    unittest.main()
