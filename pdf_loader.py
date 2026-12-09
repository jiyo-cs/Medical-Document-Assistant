from pathlib import Path
from pypdf import PdfReader


def load_pdf(pdf_path):
    """Extract text page-by-page. Image-only/scanned pages need a separate OCR step."""
    path = Path(pdf_path)
    reader = PdfReader(str(path), strict=False)
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text(extraction_mode="layout") or ""
        except TypeError:  # Compatibility with older pypdf releases.
            text = page.extract_text() or ""
        pages.append({"text": text.strip(), "source": path.name, "page": page_number})
    return pages


if __name__ == "__main__":
    import json
    import sys

    if len(sys.argv) < 2:
        raise SystemExit("Usage: python pdf_loader.py <file.pdf>")
    pages = load_pdf(sys.argv[1])
    Path("pages.json").write_text(
        json.dumps(pages, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"PDF loaded: {len(pages)} pages, {sum(len(p['text']) for p in pages)} extracted characters")
