
from io import BytesIO

from pypdf import PdfReader


def extract_text_from_pdf(pdf_file):
    """
    Extract PDF text page by page while preserving line breaks.

    Args:
        pdf_file: Uploaded PDF file or PDF bytes.

    Returns:
        List of dictionaries containing page numbers and extracted text.
    """

    if hasattr(pdf_file, "getvalue"):
        pdf_bytes = pdf_file.getvalue()

    elif isinstance(pdf_file, bytes):
        pdf_bytes = pdf_file

    else:
        raise TypeError(
            "Expected an uploaded PDF file or PDF bytes."
        )

    if not pdf_bytes:
        raise ValueError("The uploaded PDF is empty.")

    reader = PdfReader(BytesIO(pdf_bytes))

    if reader.is_encrypted:
        raise ValueError(
            "Encrypted PDFs are not supported."
        )

    pages = []

    for page_number, page in enumerate(
        reader.pages,
        start=1
    ):

        # Layout mode attempts to preserve the original
        # document's spatial arrangement and line structure.
        try:
            raw_text = page.extract_text(
                extraction_mode="layout"
            ) or ""

        except TypeError:
            # Fallback for versions without layout support.
            raw_text = page.extract_text() or ""

        # Normalize individual lines without flattening
        # the entire page into one continuous string.
        lines = [
            " ".join(line.split())
            for line in raw_text.splitlines()
        ]

        # Preserve meaningful line breaks.
        text = "\n".join(lines).strip()

        if text:
            pages.append({
                "page": page_number,
                "text": text
            })

    if not pages:
        raise ValueError(
            "No extractable text found. "
            "This may be a scanned PDF requiring OCR."
        )

    return pages
