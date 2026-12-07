import unittest
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException
from pydantic import ValidationError

from backend.schemas.search import EnhanceQueryRequest
from backend.services.translation import (
    PAD_TRANSLATE_FALLBACK_URL,
    PAD_TRANSLATE_URL,
    pad_translate_text,
)


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self.payload = payload
        self.status_code = status_code

    @property
    def is_success(self):
        return 200 <= self.status_code < 300

    def json(self):
        return self.payload


class FakeClient:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    async def post(self, url, **kwargs):
        self.requests.append((url, kwargs))
        return self.responses.pop(0)


class PadTranslationTests(unittest.IsolatedAsyncioTestCase):
    async def test_primary_translates_and_returns_did_you_mean(self):
        spelling = ["<b><i>người</i></b> đang chạy", None, None, None, None, False]
        payload = [[["a person running", "người đnag chạy"]], None, "vi", None, None, None, None, spelling]
        client = FakeClient(FakeResponse(payload))

        translated, suggested = await pad_translate_text(client, "người đnag chạy")

        self.assertEqual(translated, "a person running")
        self.assertEqual(suggested, "người đang chạy")
        self.assertEqual(client.requests[0][0], PAD_TRANSLATE_URL)
        self.assertEqual(client.requests[0][1]["data"], {"q": "người đnag chạy"})

    async def test_auto_corrected_translation_does_not_become_suggestion(self):
        spelling = ["<b><i>người</i></b> đang chạy", None, None, None, None, True]
        payload = [[["a person running", "người đnag chạy"]], None, "vi", None, None, None, None, spelling]
        client = FakeClient(FakeResponse(payload))

        translated, suggested = await pad_translate_text(client, "người đnag chạy")

        self.assertEqual(translated, "a person running")
        self.assertIsNone(suggested)

    async def test_invalid_primary_falls_back_to_clients5(self):
        client = FakeClient(
            FakeResponse({"unexpected": True}),
            FakeResponse([["A red car", "vi"]]),
        )

        translated, suggested = await pad_translate_text(client, "một chiếc xe màu đỏ")

        self.assertEqual((translated, suggested), ("A red car", None))
        self.assertEqual(client.requests[1][0], PAD_TRANSLATE_FALLBACK_URL)
        self.assertEqual(client.requests[1][1]["data"], {"q": "một chiếc xe màu đỏ"})

    async def test_rate_limit_is_reported_after_primary_failure(self):
        client = FakeClient(
            FakeResponse(None, status_code=500),
            FakeResponse(None, status_code=429),
        )

        with self.assertRaisesRegex(HTTPException, "rate limited"):
            await pad_translate_text(client, "xin chào")

    async def test_both_invalid_responses_are_rejected(self):
        client = FakeClient(
            FakeResponse({"unexpected": True}),
            FakeResponse({"unexpected": True}),
        )

        with self.assertRaisesRegex(HTTPException, "invalid response"):
            await pad_translate_text(client, "xin chào")

    def test_provider_schema_rejects_unknown_values(self):
        with self.assertRaises(ValidationError):
            EnhanceQueryRequest(query="xin chào", literal_translate=True, translation_provider="other")


class TranslationProviderRoutingTests(unittest.IsolatedAsyncioTestCase):
    async def test_pad_provider_returns_translation_suggestion(self):
        from backend.api import search as api

        translator = AsyncMock(return_value=("hello", "xin chào bạn"))
        request = EnhanceQueryRequest(
            query="xin chào",
            literal_translate=True,
            translation_provider="pad",
        )

        with patch.object(api, "pad_translate_text", translator):
            response = await api.enhance_query(request)

        self.assertEqual(response, {
            "enhanced_query": "hello",
            "suggested_query": "xin chào bạn",
        })
        translator.assert_awaited_once_with(api.runtime.http_client, "xin chào")

    async def test_llm_provider_keeps_existing_translator(self):
        from backend.api import search as api

        translator = AsyncMock(return_value="hello")
        request = EnhanceQueryRequest(
            query="xin chào",
            literal_translate=True,
            translation_provider="llm",
        )

        with patch.object(api, "llm_translate_text", translator):
            response = await api.enhance_query(request)

        self.assertEqual(response, {"enhanced_query": "hello"})
        translator.assert_awaited_once_with(api.runtime.llm_translate, "xin chào")


if __name__ == "__main__":
    unittest.main()
