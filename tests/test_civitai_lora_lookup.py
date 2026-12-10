import json
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, call, patch

from fastapi import HTTPException

import backend


AFFECTED_MODELS = (
    {
        "model_id": 2719239,
        "version_id": 3055690,
        "name": "Gwen Tennyson (Ben 10 ~ Classic Series)",
        "version_name": "IL",
        "creator": "yohasakura4110",
        "nsfw_level": 2,
    },
    {
        "model_id": 1052666,
        "version_id": 1181189,
        "name": "Gwen Tennyson [ Ben 10 : Classic ] by Leaf",
        "version_name": "v1.0 : illustrious",
        "creator": "The_LeafMakerGod",
        "nsfw_level": 1,
    },
)


def _model_page_html(case: dict, *, nsfw: bool = False, nsfw_level: int | None = None) -> str:
    model = {
        "id": case["model_id"],
        "name": case["name"],
        "description": "Public test model",
        "type": "LORA",
        "status": "Published",
        "availability": "Public",
        "minor": True,
        "nsfw": nsfw,
        "poi": False,
        "user": {"username": case["creator"], "image": None},
        "tagsOnModels": [{"tag": {"name": "character"}}, {"tag": {"name": "illustrious"}}],
        "modelVersions": [
            {
                "id": case["version_id"],
                "name": case["version_name"],
                "status": "Published",
                "availability": "Public",
                "baseModel": "Illustrious",
                "nsfwLevel": nsfw_level if nsfw_level is not None else case["nsfw_level"],
            }
        ],
    }
    next_data = {
        "props": {
            "pageProps": {
                "trpcState": {
                    "json": {
                        "queries": [
                            {
                                "queryKey": [["model", "getById"], {"input": {"id": case["model_id"]}}],
                                "state": {"status": "success", "data": model},
                            }
                        ]
                    }
                }
            }
        }
    }
    return (
        "<!doctype html><html><body>"
        '<script type="application/json" id="__NEXT_DATA__">'
        f"{json.dumps(next_data)}"
        "</script></body></html>"
    )


def _version_payload(case: dict) -> dict:
    return {
        "id": case["version_id"],
        "modelId": case["model_id"],
        "name": case["version_name"],
        "status": "Published",
        "baseModel": "Illustrious",
        "nsfwLevel": case["nsfw_level"],
        "publishedAt": "2026-06-22T09:12:59.911Z",
        "trainedWords": ["gwen_tennyson"],
        "stats": {"downloadCount": 10, "thumbsUpCount": 2},
        "files": [{"id": 1, "name": "gwen.safetensors"}],
        "images": [
            {
                "url": "https://image.civitai.com/test.jpeg",
                "nsfwLevel": case["nsfw_level"],
            }
        ],
        "downloadUrl": f'https://civitai.com/api/download/models/{case["version_id"]}',
        "model": {"name": case["name"], "type": "LORA", "nsfw": False, "poi": False},
    }


class CivitaiLoraLookupTests(unittest.IsolatedAsyncioTestCase):
    async def test_known_404_models_are_recovered_from_their_public_versions(self):
        for case in AFFECTED_MODELS:
            with self.subTest(model_id=case["model_id"]):
                api_get = AsyncMock(
                    side_effect=[
                        (404, {"error": f'No model with id {case["model_id"]}'}, "missing model"),
                        (200, _version_payload(case), "version payload"),
                    ]
                )
                with (
                    patch.object(backend, "_civitai_get_json", api_get),
                    patch.object(
                        backend,
                        "_civitai_get_model_page",
                        AsyncMock(return_value=_model_page_html(case)),
                    ),
                ):
                    model = await backend._fetch_civitai_model_by_id(case["model_id"])

                self.assertEqual(model["id"], case["model_id"])
                self.assertEqual(model["creator"]["username"], case["creator"])
                self.assertEqual(model["tags"], ["character", "illustrious"])
                self.assertEqual(model["modelVersions"][0]["id"], case["version_id"])
                self.assertEqual(len(model["modelVersions"][0]["images"]), 1)
                self.assertEqual(
                    api_get.await_args_list,
                    [
                        call(f'https://civitai.com/api/v1/models/{case["model_id"]}'),
                        call(f'https://civitai.com/api/v1/model-versions/{case["version_id"]}'),
                    ],
                )

    async def test_successful_model_api_lookup_does_not_load_the_html_page(self):
        case = AFFECTED_MODELS[0]
        model_payload = {"id": case["model_id"], "modelVersions": [_version_payload(case)]}
        page_get = AsyncMock()

        with (
            patch.object(
                backend,
                "_civitai_get_json",
                AsyncMock(return_value=(200, model_payload, "model payload")),
            ),
            patch.object(backend, "_civitai_get_model_page", page_get),
        ):
            model = await backend._fetch_civitai_model_by_id(case["model_id"])

        self.assertIs(model, model_payload)
        page_get.assert_not_awaited()

    async def test_minor_fallback_rejects_nsfw_models(self):
        case = AFFECTED_MODELS[0]
        with (
            patch.object(
                backend,
                "_civitai_get_json",
                AsyncMock(return_value=(404, {"error": "missing"}, "missing model")),
            ),
            patch.object(
                backend,
                "_civitai_get_model_page",
                AsyncMock(return_value=_model_page_html(case, nsfw=True)),
            ),
        ):
            with self.assertRaises(HTTPException) as raised:
                await backend._fetch_civitai_model_by_id(case["model_id"])

        self.assertEqual(raised.exception.status_code, 404)
        self.assertIn("no eligible public version", raised.exception.detail.lower())

    async def test_request_lora_endpoint_maps_recovered_version(self):
        case = AFFECTED_MODELS[1]
        recovered_model = {
            "id": case["model_id"],
            "name": case["name"],
            "description": "Public test model",
            "minor": True,
            "poi": False,
            "nsfw": False,
            "type": "LORA",
            "creator": {"username": case["creator"], "image": None},
            "tags": ["character", "illustrious"],
            "modelVersions": [_version_payload(case)],
        }

        with (
            patch.object(
                backend,
                "_fetch_civitai_model_by_id",
                AsyncMock(return_value=recovered_model),
            ),
            patch.object(
                backend,
                "get_supported_lora_base_models",
                AsyncMock(return_value={"Illustrious"}),
            ),
        ):
            response = await backend.search_civitAi_loras_by_id(str(case["model_id"]), True)

        results = json.loads(response.body)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["model_page_id"], case["model_id"])
        self.assertEqual(results[0]["model_version_id"], case["version_id"])
        self.assertEqual(results[0]["base_model"], "Illustrious")
        self.assertEqual(results[0]["creator"]["username"], case["creator"])

    async def test_model_id_search_returns_all_available_site_model_types(self):
        case = AFFECTED_MODELS[0]
        illustrious = _version_payload(case)
        anima = {**_version_payload(case), "id": 3059248, "name": "Anima", "baseModel": "Anima"}
        unsupported = {
            **_version_payload(case),
            "id": 9999999,
            "name": "Flux",
            "baseModel": "Flux.1 D",
        }
        model = {
            "id": case["model_id"],
            "name": case["name"],
            "type": "LORA",
            "nsfw": False,
            "minor": True,
            "creator": {"username": case["creator"]},
            "modelVersions": [illustrious, anima, unsupported],
        }

        with (
            patch.object(
                backend,
                "_fetch_civitai_model_by_id",
                AsyncMock(return_value=model),
            ),
            patch.object(
                backend,
                "get_supported_lora_base_models",
                AsyncMock(return_value={"Anima", "Illustrious"}),
            ),
        ):
            response = await backend.search_civitAi_loras_by_id(str(case["model_id"]), True)

        results = json.loads(response.body)
        self.assertEqual({result["base_model"] for result in results}, {"Anima", "Illustrious"})
        self.assertNotIn("Flux.1 D", {result["base_model"] for result in results})

    async def test_suggestion_validation_accepts_any_active_site_base_model(self):
        case = AFFECTED_MODELS[0]
        payload = _version_payload(case)
        payload["status"] = "Published"
        payload["model"] = {"name": case["name"], "type": "LORA", "nsfw": False}

        with (
            patch.object(
                backend,
                "_civitai_get_json",
                AsyncMock(return_value=(200, payload, "version payload")),
            ),
            patch.object(
                backend,
                "get_supported_lora_base_models",
                AsyncMock(return_value={"Anima", "Illustrious"}),
            ),
        ):
            base_model = await backend.validate_lora_suggestion_version(
                case["version_id"],
                "Illustrious",
            )

        self.assertEqual(base_model, "Illustrious")

    async def test_suggestion_validation_rejects_unavailable_base_model(self):
        case = AFFECTED_MODELS[0]
        payload = _version_payload(case)
        payload.update({"status": "Published", "baseModel": "Flux.1 D"})
        payload["model"] = {"name": case["name"], "type": "LORA", "nsfw": False}

        with (
            patch.object(
                backend,
                "_civitai_get_json",
                AsyncMock(return_value=(200, payload, "version payload")),
            ),
            patch.object(
                backend,
                "get_supported_lora_base_models",
                AsyncMock(return_value={"Anima", "Illustrious"}),
            ),
        ):
            with self.assertRaises(backend.HTTPException) as raised:
                await backend.validate_lora_suggestion_version(
                    case["version_id"],
                    "Flux.1 D",
                )

        self.assertEqual(raised.exception.status_code, 422)
        self.assertIn("not currently supported", raised.exception.detail)


PERMANENT_PAID_ACCESS = {"permanent": True, "endsAt": None}


def _early_access(days_from_now: int) -> dict:
    ends_at = datetime.now(timezone.utc) + timedelta(days=days_from_now)
    return {"permanent": False, "endsAt": ends_at.strftime("%Y-%m-%dT%H:%M:%S.000Z")}


def _model_with_versions(case: dict, versions: list) -> dict:
    return {
        "id": case["model_id"],
        "name": case["name"],
        "type": "LORA",
        "nsfw": False,
        "minor": False,
        "creator": {"username": case["creator"]},
        "modelVersions": versions,
    }


class _FakeCivitaiResponse:
    status = 200

    def __init__(self, payload):
        self._payload = payload

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False

    async def json(self):
        return self._payload


class _FakeCivitaiSession:
    def __init__(self, payload):
        self._payload = payload

    def get(self, *args, **kwargs):
        return _FakeCivitaiResponse(self._payload)


class CivitaiPaidAccessTests(unittest.IsolatedAsyncioTestCase):
    """Paid and early-access versions answer downloads with HTTP 403."""

    def test_notice_distinguishes_free_paid_and_early_access(self):
        notice = backend._civitai_paid_access_notice

        self.assertIsNone(notice({"paidAccess": None}))
        self.assertIsNone(notice({}))
        self.assertIsNone(notice({"paidAccess": _early_access(-1)}))

        self.assertIn("requires paid access", notice({"paidAccess": PERMANENT_PAID_ACCESS}))
        self.assertIn("requires paid access", notice({"paidAccess": {"permanent": False, "endsAt": None}}))

        ends_at = datetime.now(timezone.utc) + timedelta(days=7)
        early_access_notice = notice({"paidAccess": _early_access(7)})
        self.assertIn("early access", early_access_notice)
        self.assertIn(f"{ends_at:%b} {ends_at.day}, {ends_at.year}", early_access_notice)

    async def test_model_id_search_hides_paid_versions_and_keeps_free_ones(self):
        case = AFFECTED_MODELS[0]
        free = _version_payload(case)
        paid = {**_version_payload(case), "id": 3448190, "paidAccess": PERMANENT_PAID_ACCESS}
        early = {**_version_payload(case), "id": 3463114, "paidAccess": _early_access(7)}
        ended = {**_version_payload(case), "id": 3440611, "paidAccess": _early_access(-1)}

        with (
            patch.object(
                backend,
                "_fetch_civitai_model_by_id",
                AsyncMock(return_value=_model_with_versions(case, [paid, early, ended, free])),
            ),
            patch.object(
                backend,
                "get_supported_lora_base_models",
                AsyncMock(return_value={"Illustrious"}),
            ),
        ):
            response = await backend.search_civitAi_loras_by_id(str(case["model_id"]), True)

        results = json.loads(response.body)
        self.assertEqual(
            [result["model_version_id"] for result in results],
            [3440611, case["version_id"]],
        )

    async def test_model_id_search_explains_when_every_version_is_paid(self):
        case = AFFECTED_MODELS[0]
        paid = {**_version_payload(case), "paidAccess": PERMANENT_PAID_ACCESS}

        with (
            patch.object(
                backend,
                "_fetch_civitai_model_by_id",
                AsyncMock(return_value=_model_with_versions(case, [paid])),
            ),
            patch.object(
                backend,
                "get_supported_lora_base_models",
                AsyncMock(return_value={"Illustrious"}),
            ),
        ):
            with self.assertRaises(HTTPException) as raised:
                await backend.search_civitAi_loras_by_id(str(case["model_id"]), True)

        self.assertEqual(raised.exception.status_code, 422)
        self.assertIn("requires paid access", raised.exception.detail)

    async def test_name_and_creator_searches_hide_paid_versions(self):
        case = AFFECTED_MODELS[0]
        free = _version_payload(case)
        paid = {**_version_payload(case), "id": 3448190, "paidAccess": PERMANENT_PAID_ACCESS}
        early = {**_version_payload(case), "id": 3463114, "paidAccess": _early_access(7)}
        search_payload = {"items": [_model_with_versions(case, [paid, early, free])]}

        searches = (
            backend.search_civitAi_loras_by_query,
            backend.search_civitAi_loras_by_user,
        )
        for search in searches:
            with self.subTest(search=search.__name__):
                with (
                    patch.object(backend, "session", _FakeCivitaiSession(search_payload)),
                    patch.object(
                        backend,
                        "get_supported_lora_base_models",
                        AsyncMock(return_value={"Illustrious"}),
                    ),
                ):
                    response = await search("gwen", True)

                results = json.loads(response.body)
                self.assertEqual(
                    [result["model_version_id"] for result in results],
                    [case["version_id"]],
                )

    async def test_suggestion_validation_rejects_paid_versions(self):
        case = AFFECTED_MODELS[0]
        expected_details = (
            (PERMANENT_PAID_ACCESS, "requires paid access"),
            (_early_access(7), "early access"),
        )
        for paid_access, expected_detail in expected_details:
            with self.subTest(paid_access=paid_access):
                payload = {**_version_payload(case), "paidAccess": paid_access}
                with (
                    patch.object(
                        backend,
                        "_civitai_get_json",
                        AsyncMock(return_value=(200, payload, "version payload")),
                    ),
                    patch.object(
                        backend,
                        "get_supported_lora_base_models",
                        AsyncMock(return_value={"Illustrious"}),
                    ),
                ):
                    with self.assertRaises(HTTPException) as raised:
                        await backend.validate_lora_suggestion_version(
                            case["version_id"],
                            "Illustrious",
                        )

                self.assertEqual(raised.exception.status_code, 422)
                self.assertIn(expected_detail, raised.exception.detail)

    async def test_suggestion_validation_accepts_version_once_early_access_ended(self):
        case = AFFECTED_MODELS[0]
        payload = {**_version_payload(case), "paidAccess": _early_access(-1)}

        with (
            patch.object(
                backend,
                "_civitai_get_json",
                AsyncMock(return_value=(200, payload, "version payload")),
            ),
            patch.object(
                backend,
                "get_supported_lora_base_models",
                AsyncMock(return_value={"Illustrious"}),
            ),
        ):
            base_model = await backend.validate_lora_suggestion_version(
                case["version_id"],
                "Illustrious",
            )

        self.assertEqual(base_model, "Illustrious")


if __name__ == "__main__":
    unittest.main()
