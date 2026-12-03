"""File ingestion and text extraction for TXT, PDF, and DOCX submissions."""

import io
from pathlib import Path
from typing import Iterable

from docx import Document
from pypdf import PdfReader

from backend.preprocessor import SubmissionRecord, derive_student_name, validate_submission

SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx"}


def _extract_txt(data: bytes) -> tuple[str, str | None]:
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return data.decode(encoding), None
        except UnicodeDecodeError:
            continue
    return "", "Unable to decode text file with supported encodings."


def _extract_pdf(data: bytes) -> tuple[str, str | None]:
    if not data:
        return "", None
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            return "", "PDF is encrypted/password-protected and cannot be read."
        pages_text: list[str] = []
        for page in reader.pages:
            extracted = page.extract_text() or ""
            if extracted.strip():
                pages_text.append(extracted)
        return "\n\n".join(pages_text), None
    except Exception as exc:  # noqa: BLE001
        return "", f"Failed to parse PDF: {exc}"


def _extract_docx(data: bytes) -> tuple[str, str | None]:
    if not data:
        return "", None
    try:
        doc = Document(io.BytesIO(data))
        chunks: list[str] = [p.text for p in doc.paragraphs if p.text and p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_text = " ".join(
                    cell.text.strip() for cell in row.cells if cell.text and cell.text.strip()
                )
                if row_text:
                    chunks.append(row_text)
        return "\n".join(chunks), None
    except Exception as exc:  # noqa: BLE001
        return "", f"Failed to parse DOCX: {exc}"


def extract_text_from_bytes(filename: str, data: bytes) -> tuple[str, str, str | None]:
    """Extract raw text from supported file bytes.

    Returns:
        (file_extension, extracted_text, read_error)
    """
    ext = Path(filename).suffix.lower()
    if ext == ".txt":
        text, err = _extract_txt(data)
        return ext, text, err
    if ext == ".pdf":
        text, err = _extract_pdf(data)
        return ext, text, err
    if ext == ".docx":
        text, err = _extract_docx(data)
        return ext, text, err
    return ext, "", f"Unsupported file format '{ext or 'none'}'. Supported: .txt, .pdf, .docx."


def process_file_bytes(filename: str, data: bytes, min_words: int = 30) -> SubmissionRecord:
    """Extract and validate a single submission from raw bytes."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return SubmissionRecord(
            filename=filename,
            student_name=derive_student_name(filename),
            file_type=ext or "unknown",
            raw_text="",
            normalized_text="",
            word_count=0,
            status="skipped_unsupported",
            skip_reason=f"Unsupported file type '{ext or 'none'}'. Supported: .txt, .pdf, .docx.",
        )

    file_type, raw_text, read_error = extract_text_from_bytes(filename, data)
    return validate_submission(
        filename=filename,
        file_type=file_type,
        raw_text=raw_text,
        min_words=min_words,
        read_error=read_error,
    )


def load_from_folder(folder_path: str, min_words: int = 30) -> list[SubmissionRecord]:
    """Scan a local folder (non-recursively) and load all files."""
    folder = Path(folder_path).expanduser()
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    records: list[SubmissionRecord] = []
    for path in sorted(folder.iterdir(), key=lambda p: p.name.lower()):
        if not path.is_file() or path.name.startswith("."):
            continue
        try:
            data = path.read_bytes()
            records.append(process_file_bytes(path.name, data, min_words=min_words))
        except Exception as exc:  # noqa: BLE001
            records.append(
                SubmissionRecord(
                    filename=path.name,
                    student_name=derive_student_name(path.name),
                    file_type=path.suffix.lower() or "unknown",
                    raw_text="",
                    normalized_text="",
                    word_count=0,
                    status="skipped_unreadable",
                    skip_reason=f"Could not read file: {exc}",
                )
            )
    return records


def load_from_uploaded_files(
    uploaded_files: Iterable, min_words: int = 30
) -> list[SubmissionRecord]:
    """Load and validate Streamlit UploadedFile objects."""
    records: list[SubmissionRecord] = []
    for uploaded in sorted(uploaded_files, key=lambda f: f.name.lower()):
        data = uploaded.getvalue()
        records.append(process_file_bytes(uploaded.name, data, min_words=min_words))
    return records
