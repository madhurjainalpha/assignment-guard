"""Automated verification suite for AssignmentGuard backend and engine."""

from pathlib import Path
import tempfile
import unittest

from docx import Document

from backend.file_loader import load_from_folder, process_file_bytes
from engine.highlighter import highlight_matching_passages
from engine.similarity import compute_similarity_pairs

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"


class TestAssignmentGuardPipeline(unittest.TestCase):
    def test_sample_dataset_loads_and_ranks_correctly(self) -> None:
        records = load_from_folder(str(SAMPLE_DIR), min_words=30)
        self.assertGreaterEqual(len(records), 9)

        statuses = {r.filename: r.status for r in records}
        self.assertEqual(statuses["Empty_File.txt"], "skipped_empty")
        self.assertEqual(statuses["Very_Short_A.txt"], "skipped_short")
        self.assertEqual(statuses["Very_Short_B.txt"], "skipped_short")
        self.assertEqual(statuses["Rahul.txt"], "eligible")
        self.assertEqual(statuses["Priya.docx"], "eligible")

        ranked = compute_similarity_pairs(records, high_threshold=70.0)
        self.assertFalse(ranked.empty)

        # Identical/near-identical pair should rank higher than completely different pair
        top_score = ranked.iloc[0]["Similarity (%)"]
        bottom_score = ranked.iloc[-1]["Similarity (%)"]
        self.assertGreater(top_score, 80.0)
        self.assertLess(bottom_score, 25.0)

    def test_highlighting_finds_shared_passages(self) -> None:
        text_a = (
            "Machine learning is a subset of artificial intelligence that enables "
            "computers to learn from data without explicit programming. "
            "It is widely used in healthcare and finance."
        )
        text_b = (
            "Machine learning is a subset of artificial intelligence that enables "
            "computers to learn from data without explicit programming. "
            "Many modern applications rely on this technology."
        )
        hl = highlight_matching_passages(text_a, text_b, min_match_words=5)
        self.assertGreater(hl.matched_word_count, 10)
        self.assertIn('<mark class="ag-match">', hl.html_a)
        self.assertIn('<span class="ag-sr-only">Matched passage: </span>', hl.html_a)
        self.assertIn('<mark class="ag-match">', hl.html_b)
        self.assertTrue(len(hl.matched_passages) >= 1)

    def test_single_eligible_file_returns_empty_rankings(self) -> None:
        long_text = " ".join(["machine learning data science algorithm"] * 12)
        rec1 = process_file_bytes("Only_One.txt", long_text.encode("utf-8"), min_words=30)
        rec2 = process_file_bytes("Empty.txt", b"", min_words=30)
        ranked = compute_similarity_pairs([rec1, rec2])
        self.assertTrue(ranked.empty)

    def test_docx_extraction_and_corrupt_pdf_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            docx_path = Path(tmp) / "Student_Docx.docx"
            doc = Document()
            doc.add_paragraph(
                "Neural networks are computing systems inspired by biological neural "
                "networks that constitute animal brains and process complex patterns "
                "across multiple hidden layers of interconnected nodes."
            )
            doc.save(str(docx_path))

            bad_pdf = Path(tmp) / "Corrupt.pdf"
            bad_pdf.write_bytes(b"%PDF-1.4-corrupted-bytes")

            records = load_from_folder(tmp, min_words=10)
            by_name = {r.filename: r for r in records}
            self.assertEqual(by_name["Student_Docx.docx"].status, "eligible")
            self.assertEqual(by_name["Corrupt.pdf"].status, "skipped_unreadable")


if __name__ == "__main__":
    unittest.main()
