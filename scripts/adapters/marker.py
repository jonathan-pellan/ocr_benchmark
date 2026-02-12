import time
import pypdfium2 as pdfium

from io import BytesIO

from marker.converters.pdf import PdfConverter
from marker.models import create_model_dict
from marker.config.parser import ConfigParser

from scripts.schema import OCRDocument, OCRPage
from scripts.adapters.base import OCRAdapter

class MarkerAdapter(OCRAdapter):
    """
    Adapter for Marker PDF pipeline
    """

    def __init__(
            self,
            output_format: str = "markdown",
            use_llm: bool = False,
            force_ocr: bool = False,
            disable_image_extraction: bool = True
        ):
        self.config = {
                "output_format": output_format,
                "output_dir": ".",
                "use_llm": use_llm,
                "force_ocr": force_ocr,
                "disable_image_extraction": disable_image_extraction
        }
        config_parser = ConfigParser(self.config)
        self.converter = PdfConverter(
                artifact_dict=create_model_dict(),
                processor_list=config_parser.get_processors(),
                renderer=config_parser.get_renderer(),
                llm_service=config_parser.get_llm_service(),
                config=config_parser.generate_config_dict()
        )

    async def run(self, pdf_path: str) -> OCRDocument:
        pdf = pdfium.PdfDocument(pdf_path)

        pages = []
        start = time.time()

        for idx, page in enumerate(pdf):
            print(f"---Recognizing page {idx}---")
            pil_image = page.render(2.77).to_pil()
            buffer = BytesIO()
            pil_image.save(buffer, format="PNG")
            page_start = time.time()
            marker_result = self._run_marker(buffer)
            page_duration_ms = int((time.time() - page_start) * 1000)
            pages.append(OCRPage(
                page_index=idx,
                text=marker_result.markdown,
                metadata={
                    "source": "marker",
                    "page_processing_time_ms": page_duration_ms
                })
            )

        duration_ms = int((time.time() - start) * 1000)

        return OCRDocument(
            doc_id=pdf_path.split("/")[-1],
            pages=pages,
            metadata={
                "source": "marker",
                "file_processing_time_ms": duration_ms
            }
        )
    
    def _run_marker(self, pdf_page: BytesIO):
        return self.converter(pdf_page)