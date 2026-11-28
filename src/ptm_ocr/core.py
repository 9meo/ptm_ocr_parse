"""
Core OCR processing functions

OCR backend: Nemotron 3.5 Parse family (e.g. iapp/OpenThai2.2-OCR-Markdown,
a Thai fine-tune of nvidia/Nemotron-3.5-Parse), served through any
OpenAI-compatible endpoint such as `vllm serve ... --served-model-name nemotron-parse`.
"""

import base64
import json
import os
import re
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

from openai import OpenAI
from tqdm import tqdm
import pymupdf

# Nemotron Parse control-token prompts.
# <no_bbox><no_classes> → text-only output (no layout tokens to post-process).
TASK_PROMPTS = {
    # Markdown output (tables rendered as HTML) — recommended default
    "markdown": "</s><s><no_bbox><no_classes><output_markdown><predict_text_in_pic>",
    # Plain text output
    "plain": "</s><s><no_bbox><no_classes><output_plain><predict_text_in_pic>",
}

# Backward-compatible aliases for the old Typhoon OCR task types
TASK_ALIASES = {
    "default": "markdown",
    "structure": "markdown",
    "text": "plain",
}

# Max input resolution recommended for Nemotron 3.5 Parse (width, height)
MAX_IMAGE_SIZE = (1664, 2048)

DEFAULT_MODEL = "nemotron-parse"
MAX_OUTPUT_TOKENS = 8744

# Control/special tokens that may leak into the generated text
_SPECIAL_TOKEN_RE = re.compile(
    r"</?s>|<pad>|<no_bbox>|<no_classes>|<predict_bbox>|<predict_classes>"
    r"|<predict_text_in_pic>|<predict_no_text_in_pic>|<output_markdown>"
    r"|<output_plain>|<output_no_text>"
)


def get_client(base_url: Optional[str] = None, api_key: Optional[str] = None) -> OpenAI:
    """Get OpenAI client with configuration."""
    return OpenAI(
        base_url=base_url or os.getenv("OCR_BASE_URL"),
        api_key=api_key or os.getenv("OCR_API_KEY")
    )


def resolve_task_prompt(task_type: str) -> str:
    """Map a task type (or legacy alias) to a Nemotron Parse prompt."""
    task = TASK_ALIASES.get(task_type, task_type)
    if task not in TASK_PROMPTS:
        raise ValueError(
            f"Unknown task type '{task_type}'. "
            f"Choose from: {', '.join(TASK_PROMPTS)}"
        )
    return TASK_PROMPTS[task]


def get_pdf_page_count(pdf_path: str) -> int:
    """Get the number of pages in a PDF file."""
    try:
        doc = pymupdf.open(pdf_path)
        page_count = len(doc)
        doc.close()
        return page_count
    except Exception as e:
        print(f"Error getting page count for {pdf_path}: {e}")
        return 0


def render_page_to_data_url(pdf_path: str, page_num: int) -> str:
    """
    Render a PDF page to a base64 PNG data URL, fitted to MAX_IMAGE_SIZE.

    Args:
        pdf_path: Path to the PDF file
        page_num: Page number (1-indexed)

    Returns:
        A "data:image/png;base64,..." URL string
    """
    doc = pymupdf.open(pdf_path)
    try:
        page = doc[page_num - 1]
        rect = page.rect
        max_w, max_h = MAX_IMAGE_SIZE
        zoom = min(max_w / rect.width, max_h / rect.height)
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csRGB)
        png_bytes = pix.tobytes("png")
    finally:
        doc.close()

    b64 = base64.b64encode(png_bytes).decode("ascii")
    return f"data:image/png;base64,{b64}"


def clean_output(text: str) -> str:
    """
    Strip Nemotron Parse control tokens from model output and
    recombine Thai sara am: some vLLM builds emit it as two
    codepoints (U+0E4D nikhahit + U+0E32 sara aa) instead of U+0E33.
    """
    if not text:
        return ""
    text = _SPECIAL_TOKEN_RE.sub("", text)
    text = text.replace("ํา", "ำ")
    return text.strip()


def process_single_page(
    pdf_path: str,
    page_num: int,
    task_type: str = "markdown",
    client: Optional[OpenAI] = None,
    model: Optional[str] = None
) -> dict:
    """
    Process a single page of a PDF file with Nemotron Parse.

    Args:
        pdf_path: Path to the PDF file
        page_num: Page number (1-indexed)
        task_type: OCR task type ("markdown" or "plain")
        client: OpenAI client (optional, will create if not provided)
        model: Model name (optional, uses OCR_MODEL env var)

    Returns:
        dict with page_num, text, status, and error
    """
    if client is None:
        client = get_client()

    if model is None:
        model = os.getenv("OCR_MODEL", DEFAULT_MODEL)

    result = {
        "page": page_num,
        "text": "",
        "status": "success",
        "error": None
    }

    try:
        prompt = resolve_task_prompt(task_type)
        image_url = render_page_to_data_url(pdf_path, page_num)

        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                }
            ],
            max_tokens=MAX_OUTPUT_TOKENS,
            temperature=0,
            extra_body={
                "top_k": 1,
                "repetition_penalty": 1.1,
            },
        )

        result["text"] = clean_output(response.choices[0].message.content)

    except Exception as e:
        result["status"] = "error"
        result["error"] = str(e)

    return result


def process_pdf_file(
    pdf_path: str,
    output_path: str,
    task_type: str = "markdown",
    show_progress: bool = True,
    max_workers: int = 4,
    client: Optional[OpenAI] = None,
    model: Optional[str] = None
) -> dict:
    """
    Process all pages of a PDF file and save results to JSONL.

    Args:
        pdf_path: Path to input PDF file
        output_path: Path to output JSONL file
        task_type: OCR task type ("markdown" or "plain")
        show_progress: Whether to show progress bar
        max_workers: Number of parallel workers
        client: OpenAI client (optional)
        model: Model name (optional)

    Returns:
        dict with processing summary
    """
    if client is None:
        client = get_client()

    if model is None:
        model = os.getenv("OCR_MODEL", DEFAULT_MODEL)

    summary = {
        "input_file": pdf_path,
        "output_file": output_path,
        "total_pages": 0,
        "successful_pages": 0,
        "failed_pages": 0,
        "errors": []
    }

    page_count = get_pdf_page_count(pdf_path)
    if page_count == 0:
        summary["errors"].append("Could not read PDF or PDF has no pages")
        return summary

    summary["total_pages"] = page_count

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    results = [None] * page_count
    start_time = time.time()

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_page = {
            executor.submit(
                process_single_page, pdf_path, page_num, task_type, client, model
            ): page_num
            for page_num in range(1, page_count + 1)
        }

        completed_futures = as_completed(future_to_page)
        if show_progress:
            completed_futures = tqdm(
                completed_futures,
                total=page_count,
                desc=f"Processing {os.path.basename(pdf_path)}",
                unit="page"
            )

        for future in completed_futures:
            page_num = future_to_page[future]
            try:
                result = future.result()
                results[page_num - 1] = result

                if result["status"] == "success":
                    summary["successful_pages"] += 1
                else:
                    summary["failed_pages"] += 1
                    summary["errors"].append(f"Page {page_num}: {result['error']}")
            except Exception as e:
                summary["failed_pages"] += 1
                summary["errors"].append(f"Page {page_num}: {str(e)}")
                results[page_num - 1] = {
                    "page": page_num,
                    "text": "",
                    "status": "error",
                    "error": str(e)
                }

    elapsed = time.time() - start_time
    print(f"  Processed {page_count} pages in {elapsed:.1f}s ({elapsed/page_count:.1f}s/page)")

    with open(output_path, 'w', encoding='utf-8') as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + '\n')

    return summary


def find_pdf_files(input_folder: str) -> list:
    """Find all PDF files in a folder recursively."""
    pdf_files = []
    input_path = Path(input_folder)

    for pdf_file in input_path.rglob("*.pdf"):
        pdf_files.append(str(pdf_file))

    for pdf_file in input_path.rglob("*.PDF"):
        if str(pdf_file) not in pdf_files:
            pdf_files.append(str(pdf_file))

    return sorted(pdf_files)


def get_output_path(input_file: str, input_folder: str, output_folder: str) -> str:
    """Calculate output path maintaining folder structure."""
    input_path = Path(input_file)
    input_base = Path(input_folder)

    try:
        relative_path = input_path.relative_to(input_base)
    except ValueError:
        relative_path = input_path.name

    output_path = Path(output_folder) / relative_path
    output_path = output_path.with_suffix('.jsonl')

    return str(output_path)


def process_folder(
    input_folder: str,
    output_folder: str = "output",
    task_type: str = "markdown",
    max_workers: int = 4,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None
) -> dict:
    """
    Process all PDF files in a folder.

    Args:
        input_folder: Input folder containing PDF files
        output_folder: Output folder for JSONL files
        task_type: OCR task type ("markdown" or "plain")
        max_workers: Number of parallel workers
        base_url: API base URL (optional)
        api_key: API key (optional)
        model: Model name (optional)

    Returns:
        dict with overall processing summary
    """
    client = get_client(base_url, api_key)
    if model is None:
        model = os.getenv("OCR_MODEL", DEFAULT_MODEL)

    overall_summary = {
        "input_folder": input_folder,
        "output_folder": output_folder,
        "total_files": 0,
        "successful_files": 0,
        "failed_files": 0,
        "total_pages": 0,
        "successful_pages": 0,
        "file_summaries": []
    }

    pdf_files = find_pdf_files(input_folder)
    overall_summary["total_files"] = len(pdf_files)

    if not pdf_files:
        print(f"No PDF files found in {input_folder}")
        return overall_summary

    print(f"Found {len(pdf_files)} PDF file(s) to process")
    print(f"Output folder: {output_folder}")
    print(f"Task type: {task_type}")
    print(f"Model: {model}")
    print(f"Workers: {max_workers}")
    print("-" * 50)

    for pdf_file in pdf_files:
        output_path = get_output_path(pdf_file, input_folder, output_folder)

        print(f"\nProcessing: {pdf_file}")
        print(f"Output: {output_path}")

        summary = process_pdf_file(
            pdf_path=pdf_file,
            output_path=output_path,
            task_type=task_type,
            show_progress=True,
            max_workers=max_workers,
            client=client,
            model=model
        )

        overall_summary["file_summaries"].append(summary)
        overall_summary["total_pages"] += summary["total_pages"]
        overall_summary["successful_pages"] += summary["successful_pages"]

        if summary["failed_pages"] == 0 and summary["total_pages"] > 0:
            overall_summary["successful_files"] += 1
            print(f"✓ Completed: {summary['successful_pages']}/{summary['total_pages']} pages")
        else:
            if summary["successful_pages"] > 0:
                overall_summary["successful_files"] += 1
                print(f"⚠ Partially completed: {summary['successful_pages']}/{summary['total_pages']} pages")
            else:
                overall_summary["failed_files"] += 1
                print(f"✗ Failed: {summary['errors']}")

    return overall_summary
