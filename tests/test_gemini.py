import asyncio
import json
import unittest

import httpx

from app.config import Settings
from app.gemini import GeminiClient


class GeminiClientTests(unittest.TestCase):
    def test_sends_history_with_key_header_and_limits_response(self) -> None:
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
                    Settings(gemini_api_key="test-key"), client
                ).generate([{"role": "user", "content": "عامل ايه؟"}], 4)

        answer = asyncio.run(run())
        request = captured["request"]
        payload = captured["payload"]
        self.assertEqual(answer, "تمام")
        self.assertEqual(request.headers["x-goog-api-key"], "test-key")
        self.assertNotIn("key", request.url.params)
        self.assertEqual(payload["contents"][0]["role"], "user")
        self.assertEqual(payload["contents"][0]["parts"][0]["text"], "عامل ايه؟")


if __name__ == "__main__":
    unittest.main()
