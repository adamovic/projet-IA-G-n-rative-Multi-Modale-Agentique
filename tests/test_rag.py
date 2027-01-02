import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.runnables import RunnableLambda
from streamlit.testing.v1 import AppTest

from agents.document_agent import ToolChoice, ask_agent
from config import BASE_DIR
from maintenance import accounts
from rag.pipeline import NOT_COVERED, Answer, answer_question, warnings
from retrieval.search import Source, local_image, search_images

SOURCE = Source("text", 3, "The encoder has N = 6 layers.", 0.9)
IMAGES = [Source("image", page, f"Figure {page}", 0.5, f"p{page}.png") for page in (3, 4)]


class FakeModel(GenericFakeChatModel):
    def with_structured_output(self, schema, **kwargs):
        return RunnableLambda(lambda messages: ToolChoice(outil="rechercher_texte", requete="layers"))


class RagTest(unittest.TestCase):
    @patch("rag.pipeline.ollama_client.generate", return_value="6 couches [p. 3].")
    @patch("rag.pipeline.is_covered", return_value=True)
    @patch("rag.pipeline.search", return_value=[SOURCE])
    def test_answer_uses_retrieved_context(self, search, covered, generate):
        answer = answer_question("Combien de couches ?", "hash")
        self.assertEqual(answer.sources, [SOURCE])
        self.assertIn("[p. 3] (texte) The encoder has N = 6 layers.", generate.call_args.args[0])

    @patch("rag.pipeline.ollama_client.generate")
    @patch("rag.pipeline.is_covered", return_value=False)
    def test_question_outside_document_skips_generation(self, covered, generate):
        self.assertEqual(answer_question("volcan", "hash").text, NOT_COVERED)
        generate.assert_not_called()

    def test_image_path_is_portable(self):
        for path in (r"C:\projet\data\extracted_images\abc\p3.png", "/app/data/extracted_images/abc/p3.png"):
            self.assertTrue(Path(local_image(path)).as_posix().endswith("data/extracted_images/abc/p3.png"))
        self.assertEqual(local_image(""), "")

    def test_warns_about_unsupported_pages_and_numbers(self):
        self.assertEqual(warnings(Answer("N = 6 [p. 3].", [SOURCE])), [])
        self.assertEqual(len(warnings(Answer("100 bar, voir page 9.", [SOURCE]))), 2)

    @patch("retrieval.search.search", return_value=[IMAGES[1], IMAGES[0]])
    @patch("retrieval.search._query", return_value=[IMAGES[1]])
    @patch("retrieval.search.clip_store")
    @patch("retrieval.search.to_english", return_value="attention")
    @patch("retrieval.search.embed_texts", return_value=[[0.0]])
    def test_image_search_merges_clip_and_descriptions(self, *mocks):
        self.assertEqual([s.page for s in search_images("attention", "hash")], [4, 3])


@patch("agents.document_agent.search", return_value=[SOURCE])
class AgentTest(unittest.TestCase):
    def ask(self, covered):
        model = FakeModel(messages=iter([AIMessage(content="6 [p. 3].")]))
        with (
            patch("agents.document_agent.ChatOllama", return_value=model),
            patch("agents.document_agent.is_covered", return_value=covered),
        ):
            return ask_agent("Combien de couches ?", "hash")

    def test_agent_calls_chosen_tool_and_keeps_sources(self, search):
        answer = self.ask(covered=True)
        self.assertEqual((answer.text, answer.sources), ("6 [p. 3].", [SOURCE]))
        self.assertEqual(answer.steps, ["rechercher_texte('layers')"])
        search.assert_called_once_with("layers", "hash")

    def test_unreadable_tool_choice_falls_back_to_text_search(self, search):
        broken = RunnableLambda(lambda messages: ToolChoice.model_validate_json('{"outil": "recher'))
        with patch.object(FakeModel, "with_structured_output", return_value=broken):
            self.assertEqual(self.ask(covered=True).steps, ["rechercher_texte('Combien de couches ?')"])

    def test_question_outside_document_is_refused(self, search):
        answer = self.ask(covered=False)
        self.assertEqual((answer.text, answer.sources), (NOT_COVERED, []))


class AppTestCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        environment = patch.dict(os.environ, {"MAINTENANCE_DB": str(Path(folder.name) / "test.db")})
        environment.start()
        self.addCleanup(environment.stop)
        accounts.create_first("chef", "mot-de-passe-de-test")

    @patch("ingestion.indexer.index_pdf", return_value="hash")
    def test_question_shows_answer_and_sources(self, index):
        with patch("agents.document_agent.ask_agent", return_value=Answer("6 [p. 3].", [SOURCE], ["x"])):
            app = AppTest.from_file(str(BASE_DIR / "ui" / "app.py"), default_timeout=60)
            app.session_state["login"] = ("chef", accounts.get("chef")["password_hash"])
            app.run()
            app.chat_input[0].set_value("Combien de couches ?").run()
        self.assertFalse(app.exception)
        self.assertIn("6 [p. 3].", [item.value for item in app.text])
        self.assertEqual(app.expander[0].label, "Extraits consultés")


if __name__ == "__main__":
    unittest.main()
