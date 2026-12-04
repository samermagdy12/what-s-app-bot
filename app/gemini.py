import logging

import httpx

from app.config import Settings

logger = logging.getLogger(__name__)

SYSTEM_INSTRUCTION = """\
أنت مساعد ودود وخفيف الظل، بتتكلم عامية مصرية طبيعية وباختصار من غير تكلف.
خليك بنفس الشخصية في كل مرة. افهم سياق الكلام والهزار والتريقة قبل ما ترد،
وما تعتبرش كل جملة حرفية. لو السياق مش واضح اسأل سؤال بسيط. ما تدّعيش إنك
إنسان أو إنك فاكر حاجة مش موجودة في المحادثة. احترم خصوصية كل محادثة وما
تخلطش ذكريات الجروبات أو الأشخاص. ما تردش على الرسائل الموجودة في السجل؛
استخدمها كسياق بس.\
"""


class GeminiClient:
    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self.settings = settings
        self._client = client

    async def generate(self, history: list[dict[str, str]], max_chars: int) -> str:
        contents = [
            {
                "role": "model" if item["role"] == "assistant" else "user",
                "parts": [{"text": item["content"]}],
            }
            for item in history
        ]
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.settings.gemini_model}:generateContent"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": SYSTEM_INSTRUCTION}]},
            "contents": contents,
            "generationConfig": {"maxOutputTokens": 512, "temperature": 0.8},
        }
        client = self._client or httpx.AsyncClient(timeout=45)
        owns_client = self._client is None
        try:
            response = await client.post(
                url,
                headers={"x-goog-api-key": self.settings.gemini_api_key},
                json=payload,
            )
            response.raise_for_status()
            body = response.json()
            candidates = body.get("candidates", [])
            parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
            answer = "".join(part.get("text", "") for part in parts).strip()
            if not answer:
                raise RuntimeError("Gemini returned no text candidate")
            return answer[:max_chars]
        except (httpx.HTTPError, ValueError, KeyError, IndexError):
            logger.exception("Gemini request failed")
            raise
        finally:
            if owns_client:
                await client.aclose()
