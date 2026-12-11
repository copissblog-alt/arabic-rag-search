import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, ".."))
import rag  # noqa: E402

DOCS = rag.read_docs(os.path.join(HERE, "docs"))
# colloquial questions, often with the English name written in Arabic letters
QUESTIONS = [
    ("موقعي انرفض في أدسنس وش السبب؟", "adsense.md"),
    ("ابل باي ما يشتغل عندي في المتجر والتحقق يفشل", "applepay.md"),
    ("كيف اكتب المبلغ بالحروف في الفاتوره", "tafqeet.md"),
    ("كيف اسوي نسخه احتياطيه للداتابيس بدون ما تخرب", "backup.md"),
    ("الشهاده المجانيه حقت الموقع ما تتجدد", "ssl.md"),
    ("موقعي ثقيل مره بسبب الصور", "speed.md"),
    ("كم مده صلاحية كود التفعيل اللي يوصل بالجوال", "otp.md"),
    ("التاريخ الهجري يطلع غلط بيوم في php", "hijri.md"),
]


def model_available():
    try:
        rag.Rag(":memory:").model
        return True
    except Exception:
        return False


class Basics(unittest.TestCase):
    def test_chunk(self):
        text = "\n\n".join(["فقرة " + "كلمة " * 60] * 6)
        parts = rag.chunk(text, size=900)
        self.assertGreater(len(parts), 1)
        self.assertTrue(all(len(p) < 900 * 1.7 for p in parts))

    def test_stems(self):
        self.assertEqual(rag.stems("والفاتورة بالحروف"), "فاتوره حروف")

    def test_prompt(self):
        p = rag.prompt("سؤال", [("a.md", "نص")])
        self.assertIn("[1] (a.md)", p)
        self.assertIn("لا تعرف", p)

    def test_fts_engine(self):
        r = rag.Rag(":memory:")
        r.index(DOCS, embed=False)
        hits = r.search("كيف اكتب المبلغ بالحروف في الفاتوره", engine="fts")
        self.assertEqual(hits[0][0], "tafqeet.md")
        self.assertEqual(r.search('OR NEAR( "', engine="fts"), [])


@unittest.skipUnless(model_available(), "EmbeddingGemma not downloaded (first run downloads ~1.2 GB)")
class Embeddings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.r = rag.Rag(os.path.join(cls.dir.name, "t.sqlite"))
        cls.r.index(DOCS)

    def test_first_hit(self):
        for q, want in QUESTIONS:
            self.assertEqual(self.r.search(q, engine="embed")[0][0], want, q)

    def test_hybrid_top3(self):
        for q, want in QUESTIONS:
            self.assertIn(want, [d for d, _ in self.r.search(q, k=3, engine="hybrid")], q)


if __name__ == "__main__":
    unittest.main()
