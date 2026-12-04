"""Lire un CV PDF ou DOCX et en sortir du texte brut."""
import io

import docx
import fitz  # PyMuPDF


def extract_text(filename: str, content: bytes) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        with fitz.open(stream=content, filetype="pdf") as pdf:
            return "\n".join(page.get_text() for page in pdf)
    if name.endswith(".docx"):
        d = docx.Document(io.BytesIO(content))
        return "\n".join(p.text for p in d.paragraphs)
    raise ValueError("Format non supporté : utilise PDF ou DOCX")
