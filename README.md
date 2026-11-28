# PTM-OCR-Parse

Batch OCR Processing for Thai Documents using **Nemotron 3.5 Parse** based models
(e.g. [iapp/OpenThai2.2-OCR-Markdown](https://huggingface.co/iapp/OpenThai2.2-OCR-Markdown-20261127),
a Thai fine-tune of [nvidia/Nemotron-3.5-Parse](https://huggingface.co/nvidia/Nemotron-3.5-Parse))
served through any OpenAI-compatible endpoint.

## Installation

```bash
pip install ptm-ocr-parse
```

## Serving the Model (vLLM)

```bash
hf download iapp/OpenThai2.2-OCR-Markdown-20261127 --local-dir OpenThai2.2-OCR-Markdown
vllm serve ./OpenThai2.2-OCR-Markdown --served-model-name nemotron-parse --trust-remote-code
```

## Quick Start

### 1. Set Environment Variables

Create a `.env` file or export environment variables:

```bash
export OCR_BASE_URL=http://localhost:8000/v1
export OCR_API_KEY=EMPTY
export OCR_MODEL=nemotron-parse
```

### 2. Run OCR

**Command Line:**

```bash
# Basic usage (markdown output)
ptm-ocr data/pdfs

# With options
ptm-ocr data/pdfs -o output -w 8 -t plain
```

**Python API:**

```python
from ptm_ocr import process_folder, process_pdf_file

# Process entire folder
summary = process_folder(
    input_folder="data/pdfs",
    output_folder="output",
    task_type="markdown",
    max_workers=4
)

# Process single PDF
summary = process_pdf_file(
    pdf_path="document.pdf",
    output_path="document.jsonl"
)
```

## CLI Options

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--output` | `-o` | `output` | Output folder for JSONL files |
| `--task-type` | `-t` | `markdown` | OCR output type: `markdown` or `plain` |
| `--workers` | `-w` | `4` | Number of parallel workers |
| `--base-url` | | env | Override OCR_BASE_URL |
| `--api-key` | | env | Override OCR_API_KEY |
| `--model` | | env | Override OCR_MODEL |

## Output Format (JSONL)

Each line in the output file is a JSON object:

```json
{"page": 1, "text": "ข้อความที่ OCR ได้", "status": "success", "error": null}
{"page": 2, "text": "ข้อความหน้า 2", "status": "success", "error": null}
```

## Task Types

- **markdown**: Markdown output; tables are rendered as HTML (supports rowspan/colspan)
- **plain**: Plain text output

(Legacy task types `default` and `structure` from the Typhoon OCR version
are accepted as aliases of `markdown`.)

## How It Works

Each PDF page is rendered to a PNG (fitted to 1664×2048, the recommended
input resolution of Nemotron 3.5 Parse) and sent to the model with the
Nemotron Parse control-token prompt, e.g.:

```
</s><s><no_bbox><no_classes><output_markdown><predict_text_in_pic>
```

Generation uses `temperature=0`, `top_k=1`, `repetition_penalty=1.1`,
`max_tokens=8744` as recommended for Nemotron Parse.

## Reading Output

```python
import json

with open('output/document.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        page = json.loads(line)
        print(f"Page {page['page']}: {page['text'][:100]}...")
```

## License

MIT
