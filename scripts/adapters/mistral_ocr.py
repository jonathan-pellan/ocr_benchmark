import time
from mistralai import Mistral

from scripts.schema import OCRDocument, OCRPage
from scripts.adapters.base import OCRAdapter


class MistralOCRAdapter(OCRAdapter):
    """
    Adapter for Mistral OCR 3
    """

    def __init__(
            self,
            api_key: str,
            model: str = "mistral-ocr-latest"
        ):
        self.client = Mistral(api_key=api_key)
        self.model = model

    async def run(self, pdf_path: str) -> OCRDocument:
        
        # Chargement du fichier sur l'API Mistral (upload)
        uploaded_file = self.client.files.upload(
            file={
                "file_name": pdf_path.split("/")[-1],
                "content": open(pdf_path, "rb")
            },
            purpose="ocr"
        )
        time.sleep(5)
        mistral_file_id = uploaded_file.id
        mistral_signed = self.client.files.get_signed_url(file_id=mistral_file_id)

        # OCR depuis le fichier uploadé sur l'API Mistral
        start = time.time()
        
        ocr_pages = self._run_mistral_ocr(mistral_signed.url)

        duration_ms = int((time.time() - start) * 1000)

        pages = [
            OCRPage(
                page_index=ocr_pages[i].index,
                text=ocr_pages[i].markdown,
                metadata={
                    "source": "mistral_ocr",
                    "page_processing_time_ms": duration_ms / len(ocr_pages)
                }
            )
            for i, text in enumerate(ocr_pages)
        ]

        return OCRDocument(
            doc_id=pdf_path.split("/")[-1],
            pages=pages,
            metadata={
                "source": "mistral_ocr",
                "file_processing_time_ms": duration_ms
            }
        )
    
    def _run_mistral_ocr(self, mistral_signed_url: str):
        try:
            ocr_result = self.client.ocr.process(
                model=self.model,
                document={
                    "type": "document_url",
                    "document_url": mistral_signed_url
                },
                include_image_base64=False
            )
        except Exception as e:
            print(f"[ERROR] Erreur lors de l'appel à l'API OCR de Mistral : {e}")
        return ocr_result.pages