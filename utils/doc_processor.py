import os
from langchain_text_splitters import RecursiveCharacterTextSplitter


def extract_document_text(file_path: str) -> str:
    """Extract plain text from .pdf, .docx, or plain-text (.txt, .md, .csv) files."""
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(file_path)
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(p.strip() for p in pages if p.strip())

    if ext == ".docx":
        from docx import Document

        doc = Document(file_path)
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        return "\n\n".join(paragraphs)

    if ext in {".txt", ".md", ".csv"}:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read().strip()

    raise ValueError(f"Unsupported document type: {ext}")


def process_document(file_path: str, chunk_size: int = 1500, chunk_overlap: int = 150) -> list[str]:
    """Extract text from a document and split it into chunks for storage and embedding."""
    text = extract_document_text(file_path)
    if not text:
        raise ValueError("Could not extract any text from the document.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return [c.strip() for c in splitter.split_text(text) if c.strip()]
