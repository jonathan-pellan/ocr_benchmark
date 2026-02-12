import json
from pathlib import Path

INPUT_DIR = Path("./outputs/ocr/mistral_ocr")
SUFFIX_FORBIDDEN = "_canonical"
OUTPUT_DIR = Path("./data/gt")

files = [
    f for f in INPUT_DIR.iterdir()
    if f.is_file() and not f.stem.endswith(SUFFIX_FORBIDDEN)
]

for file in files:
    new_folder_name = file.stem
    file_output_dir = OUTPUT_DIR / new_folder_name

    if file_output_dir.exists():
        print(f"Folder already exists : File {file.name} ignored")
        continue
    
    file_output_dir.mkdir(parents=True)
    print(f"Folder created : /data/gt/{file.stem}")

    with open(file, "r", encoding="utf-8") as f:
        data = json.load(f)
        print(type(data))

    for i, page in enumerate(data["pages"], start=1):
        md = page["text"].strip()

        out_path = file_output_dir / f"page_{i:03d}.md"
        out_path.write_text(md + "\n", encoding="utf-8")

    print(f"Created {len(data["pages"])} ground truth draft files.")