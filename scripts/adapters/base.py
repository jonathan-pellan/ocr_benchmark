from abc import ABC, abstractmethod
from scripts.schema import OCRDocument

class OCRAdapter(ABC):

    @abstractmethod
    async def run(self, pdf_path: str) -> OCRDocument:
        """
        Run OCR on a PDF and return canonical OCRDocument
        
        :param pdf_path: Path to PDF file
        :type pdf_path: str
        :return: Result of OCR in the form of OCRDocument object
        :rtype: OCRDocument
        """
        pass

    async def close(self):
        pass