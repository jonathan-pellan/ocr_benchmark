import argparse
import asyncio
from pathlib import Path

from scripts.io import save_ocr_document
from scripts.adapters.lightonocr import LightOnOCRAdapter
from scripts.adapters.docling import DoclingAdapter
from scripts.adapters.marker import MarkerAdapter
from scripts.adapters.mistral_ocr import MistralOCRAdapter
from scripts.adapters.granite_docling import GraniteDoclingAdapter

async def run_all(adapter, pdf_list, out_dir):
    try:
        for pdf in pdf_list:
            doc = await adapter.run(str(pdf))
            save_ocr_document(doc, out_dir)
    finally:
        await adapter.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--pdf_dir", default="data/raw")
    parser.add_argument("--output_dir", default="outputs/ocr")
    args = parser.parse_args()

    pdf_list = sorted(Path(args.pdf_dir).glob("*.pdf"))

    if args.adapter == "mistral":
        adapter = MistralOCRAdapter(api_key="sPXSWta7jm8FdeCRHVd1BnTUUkELAhwp")
        out_dir = Path(args.output_dir) / "mistral_ocr"

    elif args.adapter == "marker":
        adapter = MarkerAdapter()
        out_dir = Path(args.output_dir) / "marker"

    elif args.adapter == "lightonocr":
        adapter = LightOnOCRAdapter(base_url="http://localhost:8000/v1")
        out_dir = Path(args.output_dir) / "lightonocr"
        
    elif args.adapter == "docling":
        adapter = DoclingAdapter()
        out_dir = Path(args.output_dir) / "docling"

    elif args.adapter == "granite":
        adapter = GraniteDoclingAdapter(base_url="http://localhost:8000/v1")
        out_dir = Path(args.output_dir) / "granite_docling"

    else:
        raise ValueError("Unknown adapter/tool")
    
    asyncio.run(run_all(adapter, pdf_list, out_dir))

if __name__ == "__main__":
    main()

# Commandes à exec:
# python -m scripts.run_ocr --adapter mistral
# python -m scripts.run_ocr --adapter marker
# python -m scripts.run_ocr --adapter lightonocr