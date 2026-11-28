import unittest
from unittest.mock import patch

import pymupdf
from streamlit.testing.v1 import AppTest

from config import BASE_DIR
from rag.pdf_qa import Passage, answer_question, extract_passages


class PdfQaTest(unittest.TestCase):
    def test_extracts_text_with_page_numbers(self):
        with pymupdf.open() as document:
            document.new_page()
            page = document.new_page()
            page.insert_text((50, 50), "Transformer architecture")
            pdf_bytes = document.tobytes()
        self.assertEqual(extract_passages(pdf_bytes), [Passage(2, "Transformer architecture")])

    def test_rejects_pdf_without_text(self):
        with pymupdf.open() as document:
            document.new_page()
            pdf_bytes = document.tobytes()
        with self.assertRaisesRegex(ValueError, "texte extractible"):
            extract_passages(pdf_bytes)

    @patch("rag.pdf_qa.ollama_client.generate")
    def test_no_match_skips_generation(self, generate):
        _, sources = answer_question("volcano", [Passage(1, "Transformer")])
        self.assertEqual(sources, [])
        generate.assert_not_called()

    @patch("rag.pdf_qa.ollama_client.generate", return_value="Attention [p. 1].")
    def test_submitting_question_shows_answer_and_sources(self, generate):
        app = AppTest.from_file(str(BASE_DIR / "ui" / "app.py")).run()
        app.button[0].click().run()
        self.assertTrue(app.warning)
        app.text_input[0].set_value("Transformer attention")
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertIn("Attention [p. 1].", [item.value for item in app.text])
        self.assertEqual(app.expander[0].label, "Extraits consultés")
        self.assertIn("[p. ", generate.call_args.args[0])
