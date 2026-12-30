import tempfile
import unittest
from pathlib import Path

import pymupdf

from config import settings
from ingestion.pdf_reader import MaintiDocPDFReader

SAMPLE = settings.DOCUMENTS_DIR / "Attention is all you need.pdf"


class PdfReaderTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def read(self, document):
        path = self.folder / "test.pdf"
        document.save(path)
        document.close()
        return MaintiDocPDFReader().load_data(path, self.folder / "images")

    def test_sample_text_tables_and_images(self):
        documents = MaintiDocPDFReader().load_data(SAMPLE, self.folder / "images")
        pages = lambda kind: [d.metadata["page"] for d in documents if d.metadata["kind"] == kind]
        self.assertEqual(pages("text"), list(range(1, 12)))
        self.assertEqual(pages("table"), [6, 8, 9])
        self.assertEqual(pages("image"), [3, 4, 4])
        bleu = next(d for d in documents if d.metadata["kind"] == "table" and d.metadata["page"] == 8)
        self.assertIn("| Transformer (big) | 28.4 | 41.0 | 2.3·10^19 |", bleu.text)
        captions = [d.metadata["caption"] for d in documents if d.metadata["kind"] == "image"]
        self.assertIn("Figure 2 (left): Scaled Dot-Product Attention.", captions)
        self.assertTrue(any(c.startswith("Figure 2 (right): Multi-Head Attention") for c in captions))
        for document in documents:
            if document.metadata["kind"] == "image":
                self.assertTrue(Path(document.metadata["image_path"]).is_file())
                self.assertTrue(document.metadata["caption"].startswith("Figure"))

    def test_vector_figure_is_rendered(self):
        document = pymupdf.open()
        page = document.new_page()
        page.draw_rect(pymupdf.Rect(100, 100, 300, 250))
        page.draw_line((100, 100), (300, 250))
        page.insert_text((100, 280), "Figure 1: Hydraulic circuit")
        images = [d for d in self.read(document) if d.metadata["kind"] == "image"]
        self.assertEqual(len(images), 1)
        self.assertEqual(images[0].metadata["caption"], "Figure 1: Hydraulic circuit")

    def test_rejects_pdf_without_text(self):
        document = pymupdf.open()
        document.new_page()
        with self.assertRaisesRegex(ValueError, "texte extractible"):
            self.read(document)


if __name__ == "__main__":
    unittest.main()
