from dataclasses import dataclass, field
from typing import List, Dict, Any

@dataclass
class OCRPage:
    page_index: int
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class OCRDocument:
    doc_id: str
    pages: List[OCRPage]
    metadata: Dict[str, Any] = field(default_factory=dict)