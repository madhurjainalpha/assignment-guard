# AssignmentGuard — Assignment Similarity Detector

A teacher-focused document similarity detection tool that reads student submissions from a folder (or file upload), compares every eligible pair using **TF-IDF + Cosine Similarity**, ranks pairs from highest to lowest similarity, highlights matching passages side by side, and safely handles edge cases like empty or very short files.

> **Important:** High similarity does not automatically prove plagiarism. AssignmentGuard surfaces shared passages to support fast, transparent human review.

## Features
- **Multi-Format Ingestion:** Supports `.txt`, `.pdf`, and `.docx` files from a local folder or direct upload.
- **Pairwise Similarity & Ranking:** Compares all $n(n-1)/2$ eligible pairs using TF-IDF (unigrams + bigrams, English stop-word removal) and Cosine Similarity.
- **Side-by-Side Passage Highlighting:** Uses word-boundary-aware `difflib.SequenceMatcher` to highlight matching passages in context.
- **Safe Edge-Case Handling:**
  - Empty files and image-only/scanned PDFs (no extractable text) are safely skipped with clear warnings.
  - Very short files below the configurable word threshold (default: 30 words) are excluded from ranking to avoid false alarms.
  - Corrupted or unsupported files are logged and skipped without crashing.
- **CSV Export:** Download ranked similarity reports for record-keeping.

## Project Structure
```text
assignment_guard/
├── app.py                  # Streamlit teacher dashboard
├── backend/
│   ├── file_loader.py      # Folder & upload ingestion (TXT, PDF, DOCX)
│   └── preprocessor.py     # Text normalization, word counting, edge-case validation
├── engine/
│   ├── similarity.py       # TF-IDF vectorization, cosine similarity, pair ranking
│   └── highlighter.py      # SequenceMatcher passage extraction & HTML highlighting
├── sample_data/            # Sample submissions covering normal & edge cases
├── tests/
│   └── test_pipeline.py    # Automated verification suite
├── requirements.txt
└── README.md
```

## Quick Start
```bash
# 1. Activate the virtual environment
source .venv/bin/activate

# 2. (If needed) Install dependencies
pip install -r requirements.txt

# 3. Run the Streamlit app
streamlit run app.py
```

## Run Tests
```bash
.venv/bin/python -m unittest discover -s tests -v
```

## Known Limitations
- **Scanned / Image-Only PDFs:** Without OCR, image-only PDFs contain no extractable text and are safely skipped with a clear notice.
- **Paraphrasing:** TF-IDF + SequenceMatcher detects shared vocabulary and matching phrases effectively, but heavy paraphrasing with completely different vocabulary will score lower.
