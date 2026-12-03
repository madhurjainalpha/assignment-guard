"""Text normalization, word counting, and edge-case validation."""

from dataclasses import dataclass
import re


@dataclass
class SubmissionRecord:
    """Represents a single student submission and its validation state."""

    filename: str
    student_name: str
    file_type: str
    raw_text: str
    normalized_text: str
    word_count: int
    status: str  # eligible | skipped_empty | skipped_short | skipped_unreadable | skipped_unsupported
    skip_reason: str = ""

    @property
    def is_eligible(self) -> bool:
        return self.status == "eligible"


def derive_student_name(filename: str) -> str:
    """Derive a clean student/submission label from a filename."""
    stem = filename.rsplit(".", 1)[0] if "." in filename else filename
    cleaned = re.sub(r"[_\-]+", " ", stem).strip()
    return cleaned or filename


def normalize_text(text: str) -> str:
    """Normalize whitespace and line breaks while preserving paragraph structure."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse horizontal whitespace per line
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    joined = "\n".join(lines)
    # Collapse 3+ consecutive newlines into 2
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def count_words(text: str) -> int:
    """Count word tokens in normalized text."""
    if not text:
        return 0
    return len(re.findall(r"\b\w+\b", text))


def validate_submission(
    filename: str,
    file_type: str,
    raw_text: str,
    min_words: int = 30,
    read_error: str | None = None,
) -> SubmissionRecord:
    """Validate extracted text and classify edge cases safely."""
    student_name = derive_student_name(filename)

    if read_error is not None:
        return SubmissionRecord(
            filename=filename,
            student_name=student_name,
            file_type=file_type,
            raw_text="",
            normalized_text="",
            word_count=0,
            status="skipped_unreadable",
            skip_reason=read_error,
        )

    normalized = normalize_text(raw_text)
    words = count_words(normalized)

    if words == 0:
        reason = "No readable text found."
        if file_type.lower() == ".pdf":
            reason = (
                "No extractable text found (empty file or scanned/image-only PDF "
                "requiring OCR)."
            )
        return SubmissionRecord(
            filename=filename,
            student_name=student_name,
            file_type=file_type,
            raw_text=raw_text,
            normalized_text="",
            word_count=0,
            status="skipped_empty",
            skip_reason=reason,
        )

    if words < min_words:
        return SubmissionRecord(
            filename=filename,
            student_name=student_name,
            file_type=file_type,
            raw_text=raw_text,
            normalized_text=normalized,
            word_count=words,
            status="skipped_short",
            skip_reason=(
                f"Only {words} words found (minimum {min_words} required to avoid "
                "false-positive similarity alarms)."
            ),
        )

    return SubmissionRecord(
        filename=filename,
        student_name=student_name,
        file_type=file_type,
        raw_text=raw_text,
        normalized_text=normalized,
        word_count=words,
        status="eligible",
        skip_reason="",
    )
