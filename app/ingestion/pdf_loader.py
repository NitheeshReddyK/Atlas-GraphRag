import pdfplumber
from langchain_core.documents import Document


class PDFProcessor:
    @staticmethod
    def extract_text_from_pdf(file_path: str) -> list[Document]:
        documents = []

        with pdfplumber.open(file_path) as pdf:
            for i, page in enumerate(pdf.pages):

                # 1. Try normal text extraction first
                text = page.extract_text(x_tolerance=2, y_tolerance=2)

                # 2. If page has tables, extract them as structured text
                #    and append below the page text so relations aren't lost
                tables = page.extract_tables()
                table_text = ""
                for table in tables:
                    for row in table:
                        clean_row = [cell.strip() if cell else "" for cell in row]
                        if any(clean_row):  # skip empty rows
                            table_text += " | ".join(clean_row) + "\n"

                combined = "\n".join(filter(None, [text, table_text])).strip()

                # 3. Clean common PDF artifacts
                combined = _clean_text(combined)

                if combined:
                    documents.append(Document(
                        page_content=combined,
                        metadata={"source": file_path, "page": i + 1}
                    ))

        return documents


def _clean_text(text: str) -> str:
    import re
    # Remove null bytes and non-printable chars (except newlines/tabs)
    text = re.sub(r'[^\x09\x0A\x20-\x7E\u00A0-\uFFFF]', ' ', text)
    # Collapse 3+ newlines into 2
    text = re.sub(r'\n{3,}', '\n\n', text)
    # Collapse multiple spaces
    text = re.sub(r'[ \t]{2,}', ' ', text)
    # Fix broken hyphenated words across lines (e.g. "devel-\noped" → "developed")
    text = re.sub(r'(\w)-\n(\w)', r'\1\2', text)
    return text.strip()