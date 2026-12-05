import sys
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.config import Settings  # noqa: E402

MODELS_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models"


def main() -> int:
    settings = Settings(_env_file=PROJECT_ROOT / ".env")
    if not settings.gemini_api_key.strip():
        print("GEMINI_API_KEY is missing from .env", file=sys.stderr)
        return 1

    page_token: str | None = None
    available_models: set[str] = set()

    try:
        with httpx.Client(timeout=30) as client:
            while True:
                params = {"pageToken": page_token} if page_token else {}
                response = client.get(
                    MODELS_ENDPOINT,
                    headers={"x-goog-api-key": settings.gemini_api_key},
                    params=params,
                )
                if response.is_error:
                    print(
                        f"Google Models API returned HTTP {response.status_code}: "
                        f"{response.text}",
                        file=sys.stderr,
                    )
                    return 1

                payload = response.json()
                for model in payload.get("models", []):
                    methods = model.get("supportedGenerationMethods", [])
                    name = model.get("name", "")
                    if "generateContent" in methods and name:
                        available_models.add(name.removeprefix("models/"))

                page_token = payload.get("nextPageToken")
                if not page_token:
                    break
    except httpx.RequestError as exc:
        print(f"Google Models API request failed: {type(exc).__name__}", file=sys.stderr)
        return 1
    except ValueError:
        print("Google Models API returned invalid JSON", file=sys.stderr)
        return 1

    for model_name in sorted(available_models):
        print(model_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
