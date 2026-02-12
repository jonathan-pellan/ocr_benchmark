import json
from pathlib import Path
from scripts.schema import OCRDocument, OCRPage

def load_ocr_document(path: Path) -> OCRDocument:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

        pages = [
            OCRPage(
                page_index=p["page_index"],
                text=p["text"],
                metadata=p.get("metadata", {}),
            )
            for p in data["pages"]
        ]

    return OCRDocument(doc_id=data["doc_id"], pages=pages)

def load_gt_document(path: Path) -> dict[int, str]:
    """
    Loads a ground truth document and returns it as a dict
    
    :param path: Path to ground truth file (JSON format)
    :type path: Path
    :return: Returns a dict like {page_index: text}
    :rtype: dict[int, str]
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    return {p["page_index"]: p["text"] for p in data["pages"]}