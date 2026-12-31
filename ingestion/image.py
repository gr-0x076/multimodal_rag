import os
import shutil
from pathlib import Path
from PIL import Image
import pytesseract
from knowledge.schema import Evidence


def _configure_tesseract() -> None:
    """Locate the tesseract executable if it is not already on PATH."""
    if shutil.which("tesseract"):
        return

    common_paths = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
    ]
    for path in common_paths:
        if os.path.exists(path):
            pytesseract.pytesseract.tesseract_cmd = path
            return


def extract_image(image_path: str) -> Evidence:
    """
    Extract OCR text and metadata from an image file into an Evidence object.

    Distinguishes real OCR text from fallback diagnostics via
    `metadata["ocr_text"]` and `metadata["ocr_available"]`, so callers such as
    video-frame ingestion never accidentally mix error strings into searchable
    frame content.
    """
    path_obj = Path(image_path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Image file not found at: {image_path}")

    _configure_tesseract()

    with Image.open(path_obj) as image:
        width, height = image.size
        img_format = image.format or path_obj.suffix.lstrip(".").upper()
        ocr_text = ""
        ocr_available = True
        ocr_error = None
        try:
            ocr_text = pytesseract.image_to_string(image).strip()
        except Exception as e:
            ocr_available = False
            ocr_error = str(e)

    if ocr_text:
        content = ocr_text
    elif not ocr_available:
        content = f"[Image: {path_obj.name} ({width}x{height}) - OCR unavailable]"
    else:
        content = f"[Image: {path_obj.name} ({width}x{height}) - no extractable text]"

    metadata = {
        "width": width,
        "height": height,
        "format": img_format,
        "image_path": str(path_obj.resolve()),
        "ocr_text": ocr_text,
        "ocr_available": ocr_available,
    }
    if ocr_error:
        metadata["ocr_error"] = ocr_error

    return Evidence(
        id=f"{path_obj.stem}_image",
        content=content,
        modality="image",
        source=path_obj.name,
        confidence=0.85 if ocr_text else 0.3,
        metadata=metadata,
    )
