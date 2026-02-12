import time
import base64
import asyncio
import re
from io import BytesIO
from scripts.schema import OCRDocument, OCRPage
from scripts.adapters.base import OCRAdapter

from openai import AsyncOpenAI
import pypdfium2 as pdfium

DOC_OCR_PROMPT = "Convert this page to docling."

class GraniteDoclingAdapter(OCRAdapter):

    def __init__(
            self,
            base_url: str, 
            model: str = "ibm-granite/granite-docling-258M",
            max_tokens: int = 3072,
            temperature: float = 0.6,
            top_p: float = 0.95,
            scale: float = 2.77,
            max_concurrency: int = 4
        ):
        self.name = "granite_docling_vlm"
        self.client = AsyncOpenAI(base_url=base_url, api_key="none")
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.scale = scale # 200 dpi multiplied by 1/72
        self.semaphore = asyncio.Semaphore(max_concurrency)

    @staticmethod
    def _img_to_base64(img) -> str:
        buffer = BytesIO()
        img.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode('utf-8')

    async def _ocr_page(self, page_index, image):
        async with self.semaphore:
            start = time.time()

            image_b64 = self._img_to_base64(image)

            resp = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": DOC_OCR_PROMPT},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{image_b64}"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p
            )
            resp_filtered = re.sub(r"(<loc_\d*>){4}", "\n", resp.choices[0].message.content)
            duration_ms = int((time.time() - start) * 1000)
            return OCRPage(
                page_index=page_index,
                text=resp_filtered,
                metadata={
                    "source": self.name,
                    "page_processing_time_ms": duration_ms
                }
            )

    async def run(self, pdf_path: str) -> OCRDocument:
        pdf = pdfium.PdfDocument(pdf_path)
        page_images = []
        for page in pdf:
            pil_image = page.render(self.scale).to_pil()
            page_images.append(pil_image)
        pdf.close()
        start = time.time()

        tasks = [self._ocr_page(i, img) for i, img in enumerate(page_images)]
        pages = await asyncio.gather(*tasks)
        
        duration_ms = int((time.time() - start) * 1000)

        return OCRDocument(
            doc_id=pdf_path.split("/")[-1],
            pages=sorted(pages, key=lambda p: p.page_index),
            metadata={
                "source": self.name,
                "file_processing_time_ms": duration_ms
            }
        )
    
    async def close(self):
        await self.client.close()