
import pytest

from app.document_processor import extract_text_from_pdf


class FakePage:
    def __init__(self, text):
        self.text = text

    def extract_text(self):
        return self.text


class FakePdfReader:
    def __init__(self, pdf_stream):
        self.is_encrypted = False
        self.pages = [
            FakePage("This is page one."),
            FakePage("This is page two.")
        ]


def test_extract_text_from_pdf_bytes(monkeypatch):
    monkeypatch.setattr(
        "app.document_processor.PdfReader",
        FakePdfReader
    )

    result = extract_text_from_pdf(b"fake PDF bytes")

    assert len(result) == 2
    assert result[0] == {
        "page": 1,
        "text": "This is page one."
    }
    assert result[1] == {
        "page": 2,
        "text": "This is page two."
    }


def test_extract_text_from_uploaded_file(monkeypatch):
    monkeypatch.setattr(
        "app.document_processor.PdfReader",
        FakePdfReader
    )

    class FakeUpload:
        def getvalue(self):
            return b"fake PDF bytes"

    result = extract_text_from_pdf(FakeUpload())

    assert len(result) == 2


def test_empty_pdf_bytes():
    with pytest.raises(ValueError, match="empty"):
        extract_text_from_pdf(b"")


def test_invalid_input_type():
    with pytest.raises(TypeError):
        extract_text_from_pdf("invalid input")


def test_pdf_without_extractable_text(monkeypatch):
    class BlankPdfReader:
        def __init__(self, pdf_stream):
            self.is_encrypted = False
            self.pages = [FakePage(None), FakePage("")]

    monkeypatch.setattr(
        "app.document_processor.PdfReader",
        BlankPdfReader
    )

    with pytest.raises(ValueError, match="No extractable text"):
        extract_text_from_pdf(b"fake PDF bytes")


def test_encrypted_pdf(monkeypatch):
    class EncryptedPdfReader:
        def __init__(self, pdf_stream):
            self.is_encrypted = True
            self.pages = []

    monkeypatch.setattr(
        "app.document_processor.PdfReader",
        EncryptedPdfReader
    )

    with pytest.raises(ValueError, match="Encrypted"):
        extract_text_from_pdf(b"fake PDF bytes")
