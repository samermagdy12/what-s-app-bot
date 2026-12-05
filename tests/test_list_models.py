import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import httpx

from app.config import Settings
from scripts import list_models


class ListModelsTests(unittest.TestCase):
    def test_paginates_and_prints_only_generate_content_model_names(self) -> None:
        pages = [
            httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "models/gemini-flash",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                        {
                            "name": "models/embedding-only",
                            "supportedGenerationMethods": ["embedContent"],
                        },
                    ],
                    "nextPageToken": "next-page",
                },
            ),
            httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "models/gemini-flash-lite",
                            "supportedGenerationMethods": ["generateContent"],
                        }
                    ]
                },
            ),
        ]
        output = io.StringIO()

        with (
            patch(
                "scripts.list_models.Settings",
                return_value=Settings(gemini_api_key="test-key"),
            ),
            patch("scripts.list_models.httpx.Client") as client_factory,
            redirect_stdout(output),
        ):
            client = client_factory.return_value.__enter__.return_value
            client.get.side_effect = pages
            result = list_models.main()

        self.assertEqual(result, 0)
        self.assertEqual(output.getvalue().splitlines(), ["gemini-flash", "gemini-flash-lite"])
        self.assertEqual(client.get.call_count, 2)
        self.assertEqual(client.get.call_args_list[0].kwargs["params"], {})
        self.assertEqual(
            client.get.call_args_list[1].kwargs["params"],
            {"pageToken": "next-page"},
        )
        self.assertEqual(
            client.get.call_args_list[0].kwargs["headers"]["x-goog-api-key"],
            "test-key",
        )


if __name__ == "__main__":
    unittest.main()
