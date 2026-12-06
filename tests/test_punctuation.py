import unittest

from app.punctuation import clean_punctuation


class PunctuationCleanupTests(unittest.TestCase):
    def test_sentence_periods_become_newlines_and_line_end_periods_are_removed(self) -> None:
        self.assertEqual(
            clean_punctuation("First sentence. Second one."),
            "First sentence\nSecond one",
        )
        self.assertEqual(
            clean_punctuation("First line.\nSecond line."),
            "First line\nSecond line",
        )

    def test_periods_inside_numbers_urls_and_abbreviations_are_preserved(self) -> None:
        self.assertEqual(
            clean_punctuation(
                "The value is 3.14. Dr. Smith used example.com/path.v1."
            ),
            "The value is 3.14\nDr. Smith used example.com/path.v1.",
        )

    def test_repeated_marks_collapse_except_intentional_emphasis(self) -> None:
        self.assertEqual(clean_punctuation("Really??"), "Really?")
        self.assertEqual(clean_punctuation("What؟"), "What؟")
        self.assertEqual(clean_punctuation("Amazing!!!"), "Amazing!!!")
        self.assertEqual(clean_punctuation("Why؟؟؟"), "Why؟؟؟")

    def test_trailing_mark_stripping_is_caller_controlled_and_pure(self) -> None:
        self.assertEqual(
            clean_punctuation("Are you sure?", strip_trailing_mark=False),
            "Are you sure?",
        )
        cleaned = clean_punctuation("Are you sure?", strip_trailing_mark=True)
        self.assertEqual(cleaned, "Are you sure")
        self.assertEqual(
            clean_punctuation("Are you sure?", strip_trailing_mark=True),
            cleaned,
        )

    def test_code_blocks_urls_and_quoted_text_are_unchanged(self) -> None:
        original = (
            'Quoted: "Keep. These? Marks!" and https://example.com/a.b. '
            "```py\nprint('keep.')\n``` Outside."
        )
        cleaned = clean_punctuation(original)
        self.assertIn('"Keep. These? Marks!"', cleaned)
        self.assertIn("https://example.com/a.b.", cleaned)
        self.assertIn("```py\nprint('keep.')\n```", cleaned)
        self.assertTrue(cleaned.endswith("Outside"))


if __name__ == "__main__":
    unittest.main()
