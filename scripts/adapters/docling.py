import time
from scripts.schema import OCRDocument, OCRPage
from scripts.adapters.base import OCRAdapter

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

class DoclingAdapter(OCRAdapter):

    def __init__(self):
        self.name = "docling_pipeline"
        self.artifacts_path = "/home/jonathan/.cache/docling/models"
        self.raw_path = "../"
        pipeline_options = PdfPipelineOptions(artifacts_path=self.artifacts_path)
        pipeline_options.do_code_enrichment = True
        pipeline_options.do_formula_enrichment = True
        self.converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
            }
        )

    async def run(self, pdf_path: str) -> OCRDocument:
        start = time.time()

        docling_output = self._run_docling(pdf_path)

        duration_ms = int((time.time() - start) * 1000)

        pages = []
        docling_markdown = docling_output.export_to_markdown(page_break_placeholder="\n---\n")
        docling_pages = docling_markdown.split("\n---\n")
        for page_idx, page in enumerate(docling_pages):
            pages.append(
                OCRPage(
                    page_index=page_idx,
                    text=page or "",
                    metadata={
                        "source": self.name,
                        "page_processing_time_ms": duration_ms / len(docling_pages)
                    }
                )
            )

        return OCRDocument(
            doc_id=pdf_path.split("/")[-1],
            pages=pages,
            metadata={
                "source": self.name,
                "file_processing_time_ms": duration_ms
            }
        )
    
    def _run_docling(self, pdf_path: str):
        return self.converter.convert(pdf_path).document