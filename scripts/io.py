import json
from pathlib import Path
from scripts.schema import OCRDocument

def save_ocr_document(doc: OCRDocument, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{"".join(doc.doc_id.split(".")[:-1])}.json"

    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "doc_id": doc.doc_id,
                "metadata": doc.metadata,
                "pages": [
                    {
                        "page_index": p.page_index,
                        "text": p.text,
                        "metadata": p.metadata,
                    }
                    for p in doc.pages
                ],
            },
            f,
            ensure_ascii=False,
            indent=4,
        )