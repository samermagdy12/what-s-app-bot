import asyncio
import json
import unittest
from unittest.mock import AsyncMock, patch

import httpx

from app.config import Settings
from app.gemini import (
    GeminiClient,
    estimate_history_tokens,
    trim_history_to_token_budget,
)


class GeminiClientTests(unittest.TestCase):
    def test_history_budget_keeps_newest_messages_and_estimates_tokens(self) -> None:
        history = [
            {"role": "user", "content": "old"},
            {"role": "assistant", "content": "older"},
            {"role": "user", "content": "recent message"},
        ]

        selected, tokens_used = trim_history_to_token_budget(history, 15)

        self.assertEqual(selected, history[1:])
        self.assertEqual(tokens_used, 15)
        self.assertEqual(estimate_history_tokens(selected), 15)

    def test_generation_includes_background_blocks_before_history_and_new_message(self) -> None:
        captured: dict[str, object] = {}

        def respond(request: httpx.Request) -> httpx.Response:
            captured["payload"] = json.loads(request.content)
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "Answer"}]}}]},
            )

        async def run() -> None:
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(respond)
            ) as client:
                await GeminiClient(
                    Settings(gemini_api_key="test-key"),
                    client,
                ).generate(
                    [
                        {"role": "user", "content": "Earlier question"},
                        {"role": "assistant", "content": "Earlier answer"},
                        {"role": "user", "content": "New question"},
                    ],
                    100,
                    memory_facts=["Alice prefers tea."],
                    memory_summary="Alice asked about tea.",
                )

        asyncio.run(run())
        payload = captured["payload"]
        system_instruction = payload["systemInstruction"]["parts"][0]["text"]
        self.assertLess(
            system_instruction.index("Known facts about this chat"),
            system_instruction.index("Summary of earlier conversation"),
        )
        self.assertIn("background context; do not repeat unless relevant", system_instruction)
        self.assertEqual(
            [item["parts"][0]["text"] for item in payload["contents"]],
            ["Earlier question", "Earlier answer", "New question"],
        )

    def test_memory_requests_use_summary_model_minimal_thinking_and_record_usage(self) -> None:
        requests: list[dict[str, object]] = []
        usage_records: list[dict[str, object]] = []

        def respond(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content)
            requests.append(payload)
            if payload["generationConfig"].get("responseMimeType") == "application/json":
                answer = json.dumps(
                    [
                        "Alice: prefers tea",
                        "Alice: PREFERS TEA",
                        "API key is secret",
                    ]
                )
            else:
                answer = "Alice prefers tea."
            return httpx.Response(
                200,
                json={
                    "candidates": [{"content": {"parts": [{"text": answer}]}}],
                    "usageMetadata": {
                        "promptTokenCount": 20,
                        "candidatesTokenCount": 5,
                        "thoughtsTokenCount": 1,
                    },
                },
            )

        def record_usage(**usage: object) -> None:
            usage_records.append(usage)

        async def run() -> tuple[str, list[str]]:
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(respond)
            ) as client:
                memory_client = GeminiClient(
                    Settings(
                        gemini_api_key="test-key",
                        gemini_model="gemini-3.8-flash",
                        summary_model="gemini-3.5-flash-lite",
                    ),
                    client,
                    record_usage,
                )
                summary = await memory_client.summarize_chat(
                    [{"role": "user", "content": "Alice: I prefer tea."}],
                    "",
                    is_group=True,
                    chat_ref="hashed-chat",
                )
                facts = await memory_client.extract_chat_facts(
                    [{"role": "user", "content": "Alice: I prefer tea."}],
                    ["Alice: prefers coffee"],
                    is_group=True,
                    chat_ref="hashed-chat",
                )
                return summary, facts

        summary, facts = asyncio.run(run())

        self.assertEqual(summary, "Alice prefers tea.")
        self.assertEqual(facts, ["Alice: prefers tea"])
        self.assertEqual(len(requests), 2)
        for payload in requests:
            self.assertEqual(
                payload["generationConfig"]["thinkingConfig"],
                {"thinkingLevel": "MINIMAL"},
            )
        self.assertIn(
            "Alice: prefers coffee",
            requests[1]["systemInstruction"]["parts"][0]["text"],
        )
        self.assertEqual(
            [record["kind"] for record in usage_records],
            ["summary", "facts"],
        )

    def test_sticker_uses_inline_webp_and_records_usage_metadata(self) -> None:
        captured: dict[str, object] = {}
        usage_records: list[dict[str, object]] = []

        def respond(request: httpx.Request) -> httpx.Response:
            captured["payload"] = json.loads(request.content)
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {"content": {"parts": [{"text": "جامد!"}]}}
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 22,
                        "candidatesTokenCount": 4,
                        "thoughtsTokenCount": 1,
                    },
                },
            )

        def record_usage(**usage: object) -> None:
            usage_records.append(usage)

        async def run() -> str:
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(respond)
            ) as client:
                return await GeminiClient(
                    Settings(
                        gemini_api_key="test-key",
                        gemini_model="gemini-3.8-flash",
                    ),
                    client,
                    record_usage,
                ).generate(
                    [{"role": "user", "content": "[sticker]"}],
                    1800,
                    sticker_base64="AQID",
                    sticker_mime_type="image/webp",
                    chat_ref="hashed-chat",
                )

        self.assertEqual(asyncio.run(run()), "جامد!")
        payload = captured["payload"]
        parts = payload["contents"][0]["parts"]
        self.assertIn("react naturally in Egyptian Arabic", parts[0]["text"])
        self.assertEqual(
            parts[1]["inlineData"],
            {"mimeType": "image/webp", "data": "AQID"},
        )
        self.assertEqual(
            usage_records,
            [
                {
                    "kind": "sticker",
                    "model": "gemini-3.8-flash",
                    "prompt_tokens": 22,
                    "completion_tokens": 4,
                    "thinking_tokens": 1,
                    "chat_ref": "hashed-chat",
                }
            ],
        )

    def test_classifier_records_usage_metadata(self) -> None:
        usage_records: list[dict[str, object]] = []

        def respond(_: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "candidates": [{"content": {"parts": [{"text": "YES"}]}}],
                    "usageMetadata": {
                        "promptTokenCount": 12,
                        "candidatesTokenCount": 1,
                        "thoughtsTokenCount": 0,
                    },
                },
            )

        def record_usage(**usage: object) -> None:
            usage_records.append(usage)

        async def run() -> bool:
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(respond)
            ) as client:
                return await GeminiClient(
                    Settings(gemini_api_key="test-key"),
                    client,
                    record_usage,
                ).is_group_message_addressed(
                    [],
                    "Is this directed to the bot?",
                    chat_ref="hashed-chat",
                )

        self.assertTrue(asyncio.run(run()))
        self.assertEqual(usage_records[0]["kind"], "classifier")
        self.assertEqual(usage_records[0]["chat_ref"], "hashed-chat")

    def test_group_classifier_sends_three_prior_messages_and_a_short_request(self) -> None:
        captured: dict[str, object] = {}

        def respond(request: httpx.Request) -> httpx.Response:
            captured["request"] = request
            captured["payload"] = json.loads(request.content)
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "YES"}]}}]},
            )

        history = [
            {"role": "user", "content": "old"},
            {"role": "assistant", "content": "older"},
            {"role": "user", "content": "recent one"},
            {"role": "assistant", "content": "recent two"},
        ]

        async def run() -> bool:
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(respond)
            ) as client:
                return await GeminiClient(
                    Settings(
                        gemini_api_key="test-key",
                        gemini_model="gemini-2.5-flash",
                    ),
                    client,
                ).is_group_message_addressed(history, "new message")

        self.assertTrue(asyncio.run(run()))
        request = captured["request"]
        payload = captured["payload"]
        self.assertEqual(
            [item["parts"][0]["text"] for item in payload["contents"]],
            ["older", "recent one", "recent two", "new message"],
        )
        self.assertEqual(
            [item["role"] for item in payload["contents"]],
            ["model", "user", "model", "user"],
        )
        self.assertEqual(payload["generationConfig"]["maxOutputTokens"], 3)
        self.assertEqual(
            payload["generationConfig"]["thinkingConfig"],
            {"thinkingBudget": 0},
        )
        self.assertEqual(
            request.extensions["timeout"],
            {"connect": 1, "read": 2, "write": 1, "pool": 1},
        )

    def test_group_classifier_uses_supported_low_thinking_for_gemini_38_flash(self) -> None:
        captured: dict[str, object] = {}

        def respond(request: httpx.Request) -> httpx.Response:
            captured["payload"] = json.loads(request.content)
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "NO"}]}}]},
            )

        async def run() -> bool:
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(respond)
            ) as client:
                return await GeminiClient(
                    Settings(
                        gemini_api_key="test-key",
                        gemini_model="gemini-3.8-flash",
                    ),
                    client,
                ).is_group_message_addressed([], "group chatter")

        self.assertFalse(asyncio.run(run()))
        payload = captured["payload"]
        self.assertEqual(
            payload["generationConfig"]["thinkingConfig"],
            {"thinkingLevel": "low"},
        )

    def test_group_classifier_fails_closed_on_api_error(self) -> None:
        def respond(_: httpx.Request) -> httpx.Response:
            return httpx.Response(503, text="temporary failure")

        async def run() -> bool:
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(respond)
            ) as client:
                return await GeminiClient(
                    Settings(gemini_api_key="test-key"),
                    client,
                ).is_group_message_addressed([], "sensitive message text")

        with self.assertLogs("app.gemini", level="WARNING") as captured:
            self.assertFalse(asyncio.run(run()))
        self.assertNotIn("sensitive message text", "\n".join(captured.output))

    def test_sends_history_within_token_budget_and_timeout_cap(self) -> None:
        captured: dict[str, object] = {}

        def respond(request: httpx.Request) -> httpx.Response:
            captured["request"] = request
            captured["payload"] = json.loads(request.content)
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "تمام جدًا"}]}}]},
            )

        async def run() -> str:
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                return await GeminiClient(
                    Settings(
                        gemini_api_key="test-key",
                        history_token_budget=10,
                        gemini_timeout_seconds=60,
                    ),
                    client,
                ).generate(
                    [
                        {"role": "user", "content": "old"},
                        {"role": "assistant", "content": "older"},
                        {"role": "user", "content": "عامل ايه؟"},
                    ],
                    4,
                )

        answer = asyncio.run(run())
        request = captured["request"]
        payload = captured["payload"]
        self.assertEqual(answer, "تمام")
        self.assertEqual(request.headers["x-goog-api-key"], "test-key")
        self.assertNotIn("key", request.url.params)
        self.assertEqual(
            [item["parts"][0]["text"] for item in payload["contents"]],
            ["older", "عامل ايه؟"],
        )
        self.assertEqual(payload["generationConfig"]["maxOutputTokens"], 256)
        self.assertEqual(
            request.extensions["timeout"],
            {"connect": 10, "read": 60, "write": 10, "pool": 10},
        )

    def test_retries_retryable_errors_then_preserves_success(self) -> None:
        calls = 0

        def respond(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls < 3:
                raise httpx.ReadTimeout("temporary timeout", request=request)
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "نجح"}]}}]},
            )

        async def run() -> str:
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                return await GeminiClient(Settings(gemini_api_key="test-key"), client).generate(
                    [{"role": "user", "content": "hello"}], 100
                )

        with (
            patch("app.gemini.asyncio.sleep", new_callable=AsyncMock) as sleep,
            patch("app.gemini.random.uniform", return_value=0.01),
        ):
            self.assertEqual(asyncio.run(run()), "نجح")

        self.assertEqual(calls, 3)
        self.assertEqual(sleep.await_count, 2)

    def test_retries_exhaustion_raises_original_error_type(self) -> None:
        retryable_errors = (
            httpx.ReadTimeout,
            httpx.ConnectTimeout,
            httpx.ConnectError,
        )
        for error_type in retryable_errors:
            with self.subTest(error_type=error_type.__name__):
                calls = 0

                def respond(request: httpx.Request) -> httpx.Response:
                    nonlocal calls
                    calls += 1
                    raise error_type("temporary failure", request=request)

                async def run() -> None:
                    async with httpx.AsyncClient(
                        transport=httpx.MockTransport(respond)
                    ) as client:
                        await GeminiClient(
                            Settings(gemini_api_key="test-key"), client
                        ).generate([{"role": "user", "content": "hello"}], 100)

                with patch("app.gemini.asyncio.sleep", new_callable=AsyncMock):
                    with self.assertRaises(error_type):
                        asyncio.run(run())
                self.assertEqual(calls, 3)

    def test_thinking_budget_is_rejected_for_current_routed_model(self) -> None:
        for model in ("gemini-2.5-flash", "gemini-3.5-flash-lite"):
            with self.subTest(model=model):
                async def run() -> None:
                    await GeminiClient(
                        Settings(
                            gemini_api_key="test-key",
                            gemini_model=model,
                            gemini_thinking_budget=0,
                        )
                    ).generate([{"role": "user", "content": "hello"}], 100)

                with self.assertRaisesRegex(
                    ValueError, "GEMINI_THINKING_BUDGET is unsupported"
                ):
                    asyncio.run(run())

    def test_sends_thinking_budget_for_supported_25_flash_lite(self) -> None:
        captured: dict[str, object] = {}

        def respond(request: httpx.Request) -> httpx.Response:
            captured["payload"] = json.loads(request.content)
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "تمام"}]}}]},
            )

        async def run() -> None:
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(respond)
            ) as client:
                await GeminiClient(
                    Settings(
                        gemini_api_key="test-key",
                        gemini_model="gemini-2.5-flash-lite",
                        gemini_thinking_budget=0,
                    ),
                    client,
                ).generate([{"role": "user", "content": "hello"}], 100)

        asyncio.run(run())
        payload = captured["payload"]
        self.assertEqual(
            payload["generationConfig"]["thinkingConfig"],
            {"thinkingBudget": 0},
        )

    def test_404_logs_google_body_and_suggests_model_listing(self) -> None:
        api_key = "private-test-key"
        google_error = '{"error":{"message":"Unknown model"}}'

        def respond(_: httpx.Request) -> httpx.Response:
            return httpx.Response(404, text=google_error)

        async def run() -> None:
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                await GeminiClient(
                    Settings(gemini_api_key=api_key), client
                ).generate([{"role": "user", "content": "hello"}], 100)

        with self.assertLogs("app.gemini", level="ERROR") as captured:
            with self.assertRaisesRegex(
                RuntimeError, "Model not found, run scripts/list_models.py"
            ):
                asyncio.run(run())

        logged_text = "\n".join(captured.output)
        self.assertIn("HTTP 404", logged_text)
        self.assertIn(google_error, logged_text)
        self.assertNotIn(api_key, logged_text)


if __name__ == "__main__":
    unittest.main()
