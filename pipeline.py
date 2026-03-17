"""
pipeline.py — Traffic Detour Location Pipeline
===============================================
Infers the geographic location of a traffic detour drawing (PDF/image) via:
  1. OCR        — EasyOCR extracts text from the image (pure pip, no system install)
  2. Geocoding  — Nominatim resolves extracted Dutch address tokens to coordinates
  3. Vision     — Vision model analyses the image when OCR confidence is insufficient
  4. Comparison — flags large coordinate discrepancies between the two methods

Usage:
    python pipeline.py drawing.pdf [drawing2.png ...]

Requirements:
    pip install easyocr pillow pypdf geopy transformers torch torchvision anthropic
"""

from __future__ import annotations

import dataclasses
import io
import json
import math
import os
import re
import sys
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from PIL import Image

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
DISCREPANCY_THRESHOLD_KM: float = 2.0
OCR_MIN_TOKENS: int = 2


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Coordinates:
    lat: float
    lng: float

    def __str__(self) -> str:
        return f"{self.lat:.6f}, {self.lng:.6f}"


@dataclass
class LocationResult:
    method: str  # "ocr" | "vision" | "combined"
    location: str = ""
    coordinates: Optional[Coordinates] = None
    confidence: str = "low"  # "high" | "medium" | "low"
    features: list[str] = field(default_factory=list)
    reasoning: str = ""
    alternatives: list[str] = field(default_factory=list)
    raw_ocr_text: str = ""


@dataclass
class PipelineResult:
    file: str
    ocr_result: Optional[LocationResult] = None
    vision_result: Optional[LocationResult] = None
    final_result: Optional[LocationResult] = None
    discrepancy_km: Optional[float] = None
    discrepancy_flagged: bool = False

    def summary(self) -> str:
        sep = "=" * 60
        lines = [f"\n{sep}", f"File        : {self.file}"]

        if self.final_result:
            r = self.final_result
            lines += [
                f"Method      : {r.method}",
                f"Location    : {r.location}",
                f"Coordinates : {r.coordinates}",
                f"Confidence  : {r.confidence}",
            ]
            if r.features:
                lines.append(f"Features    : {', '.join(r.features)}")
            if r.reasoning:
                lines.append(f"Reasoning   : {r.reasoning}")
            if r.alternatives:
                lines.append(f"Alternatives: {'; '.join(r.alternatives)}")

        if self.discrepancy_km is not None:
            flag = (
                " ⚠️  FLAGGED — large discrepancy!"
                if self.discrepancy_flagged
                else " ✓ within threshold"
            )
            lines.append(f"Discrepancy : {self.discrepancy_km:.2f} km{flag}")

        lines.append(sep)
        return "\n".join(lines)

    def to_dict(self) -> dict:
        def coords_dict(r: Optional[LocationResult]) -> Optional[dict]:
            return dataclasses.asdict(r.coordinates) if r and r.coordinates else None

        return {
            "file": self.file,
            "ocr": {
                "location": self.ocr_result.location,
                "coordinates": coords_dict(self.ocr_result),
                "confidence": self.ocr_result.confidence,
                "features": self.ocr_result.features,
            } if self.ocr_result else None,
            "vision": {
                "location": self.vision_result.location,
                "coordinates": coords_dict(self.vision_result),
                "confidence": self.vision_result.confidence,
                "features": self.vision_result.features,
            } if self.vision_result else None,
            "final": {
                "method": self.final_result.method,
                "location": self.final_result.location,
                "coordinates": coords_dict(self.final_result),
                "confidence": self.final_result.confidence,
                "reasoning": self.final_result.reasoning,
            } if self.final_result else None,
            "discrepancy_km": self.discrepancy_km,
            "discrepancy_flagged": self.discrepancy_flagged,
        }


# ---------------------------------------------------------------------------
# File loading
# ---------------------------------------------------------------------------

_IMAGE_MIMES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


def load_images(file_path: str) -> list[Image.Image]:
    """Load a PDF or image file and return a list of RGB PIL Images."""
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        return _pdf_to_images(path)
    if suffix in _IMAGE_MIMES:
        return [Image.open(path).convert("RGB")]

    raise ValueError(f"Unsupported file type: {suffix!r}")


def _pdf_to_images(pdf_path: Path) -> list[Image.Image]:
    """Extract raster images embedded in a PDF using pypdf."""
    import pypdf  # lazy import — not needed for image-only workflows

    images = [
        Image.open(io.BytesIO(img.data)).convert("RGB")
        for page in pypdf.PdfReader(str(pdf_path)).pages
        for img in page.images
    ]

    if not images:
        try:
            from pdf2image import convert_from_path
            images = convert_from_path(str(pdf_path))
        except ImportError:
            print(
                "  [warn] No embedded images found in PDF.\n"
                "         Install pdf2image + poppler for full raster support."
            )
    return images


# ---------------------------------------------------------------------------
# OCR — EasyOCR (pure pip, no system install required)
# ---------------------------------------------------------------------------

_ocr_reader = None  # module-level singleton to avoid reloading the model


def _get_ocr_reader():
    global _ocr_reader
    if _ocr_reader is None:
        import easyocr
        _ocr_reader = easyocr.Reader(["nl", "en"], gpu=False)
    return _ocr_reader


def run_ocr(images: list[Image.Image]) -> str:
    """Run EasyOCR on all images and return concatenated text."""
    reader = _get_ocr_reader()
    parts = []
    for img in images:
        detections = reader.readtext(np.array(img), detail=0, paragraph=True)
        parts.append(" ".join(detections))
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Address token extraction
# ---------------------------------------------------------------------------

_STREET_RE = re.compile(
    r"\b[A-Z][a-zéëïöüA-Z\-]+"
    r"(?:straat|weg|laan|plein|kade|dijk|singel|gracht|dreef|pad|steeg|"
    r"allee|boulevard|hof|ring|baan|dam)\b",
    re.IGNORECASE,
)
_POSTCODE_RE = re.compile(r"\b\d{4}\s?[A-Z]{2}\b")
_CITY_RE = re.compile(
    r"\b(?:Amsterdam|Rotterdam|Den Haag|Utrecht|Leiden|Delft|Haarlem|Almere|"
    r"Breda|Nijmegen|Eindhoven|Tilburg|Groningen|Maastricht|Arnhem|Dordrecht|"
    r"Zoetermeer|Zwolle|Amersfoort|Apeldoorn|Hazerswoude|Voorschoten|"
    r"Leidschendam|Voorburg|Wassenaar|Rijswijk|Pijnacker|Nootdorp)\b",
    re.IGNORECASE,
)


def extract_address_tokens(text: str) -> list[str]:
    """Return a deduplicated list of Dutch street names, postcodes, and cities."""
    raw = (
        _STREET_RE.findall(text)
        + _POSTCODE_RE.findall(text)
        + _CITY_RE.findall(text)
    )
    seen: set[str] = set()
    tokens = []
    for t in raw:
        key = t.strip().lower()
        if key not in seen:
            seen.add(key)
            tokens.append(t.strip())
    return tokens


# ---------------------------------------------------------------------------
# Geocoding — Nominatim (no API key required)
# ---------------------------------------------------------------------------

def geocode(tokens: list[str]) -> Optional[tuple[str, Coordinates]]:
    """
    Try progressively shorter Nominatim queries.
    Returns (display_name, Coordinates) or None.
    """
    from geopy.geocoders import Nominatim
    from geopy.exc import GeocoderTimedOut, GeocoderUnavailable

    geolocator = Nominatim(user_agent="vermeulen_detour_pipeline/2.0")
    queries = [
        ", ".join(tokens[:3]) + ", Nederland",
        ", ".join(tokens[:2]) + ", Nederland",
        tokens[0] + ", Nederland",
    ]

    for query in dict.fromkeys(queries):  # deduplicate while preserving order
        try:
            result = geolocator.geocode(query, timeout=10, country_codes="nl")
            if result:
                return result.address, Coordinates(result.latitude, result.longitude)
        except (GeocoderTimedOut, GeocoderUnavailable) as exc:
            print(f"  [geocoder] {exc} — skipping: {query!r}")

    return None


# ---------------------------------------------------------------------------
# OCR pipeline step
# ---------------------------------------------------------------------------

def ocr_locate(images: list[Image.Image]) -> Optional[LocationResult]:
    """Run OCR → geocoding. Returns None if insufficient address data is found."""
    print("  [1/3] Running OCR (EasyOCR)...")
    raw_text = run_ocr(images)
    tokens = extract_address_tokens(raw_text)
    print(f"        Tokens found: {tokens}")

    if len(tokens) < OCR_MIN_TOKENS:
        print(f"        Only {len(tokens)} token(s) — skipping geocoding.")
        return None

    print("  [2/3] Geocoding...")
    geo = geocode(tokens)
    if not geo:
        print("        Geocoder returned no result.")
        return None

    display_name, coords = geo
    confidence = "high" if len(tokens) >= 3 else "medium"
    reasoning = (
        f"EasyOCR extracted {len(tokens)} token(s): {', '.join(tokens)}. "
        f"Geocoded to: {display_name}."
    )
    return LocationResult(
        method="ocr",
        location=display_name,
        coordinates=coords,
        confidence=confidence,
        features=tokens,
        reasoning=reasoning,
        raw_ocr_text=raw_text,
    )


# ---------------------------------------------------------------------------
# Vision pipeline step — vision model (local, no API key)
# ---------------------------------------------------------------------------

_VISION_PROMPT = (
    "This is a Dutch traffic detour drawing overlaid on satellite imagery. "
    "Identify the geographic location. Look for street names, intersections, "
    "landmarks, road patterns, and any visible text. "
    "Reply in JSON only, no markdown:\n"
    '{"location": "address or intersection, City, Netherlands", '
    '"coordinates": {"lat": 0.0, "lng": 0.0}, '
    '"confidence": "high|medium|low", '
    '"detected_features": ["feature1"], '
    '"reasoning": "brief explanation", '
    '"alternatives": ["alt if uncertain"]}'
)

_vision_model = None  # module-level singleton

def _get_vision_model():
    global _vision_model, _vision_processor
    if _vision_model is None:
        from transformers import AutoProcessor, AutoModelForVision2Seq
        model_id = "HuggingFaceTB/SmolVLM-Instruct"
        _vision_processor = AutoProcessor.from_pretrained(model_id)
        _vision_model = AutoModelForVision2Seq.from_pretrained(
            model_id, torch_dtype="auto"
        )
    return _vision_model, _vision_processor

def _run_vision_model(image, prompt: str) -> str:
    model, processor = _get_vision_model()
    messages = [{"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": prompt},
    ]}]
    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=text, images=[image], return_tensors="pt")
    output = model.generate(**inputs, max_new_tokens=512)
    trimmed = output[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(trimmed, skip_special_tokens=True)[0]


def vision_locate(images: list[Image.Image]) -> Optional[LocationResult]:
    """
    Query vision model with the first image.
    Falls back to Claude if ANTHROPIC_API_KEY is set and vision model is unavailable.
    """
    print("  [3/3] Running vision model...")

    try:
        raw = _run_vision_model(images[0], _VISION_PROMPT)
    except Exception as exc:
        print(f"  [vision] Vision error: {exc}")
        if ANTHROPIC_API_KEY:
            print("         Falling back to Claude Sonnet...")
            return _claude_locate(images)
        else:
            print("         No fallback available — skipping vision step.")
            return None

    return _parse_vision_response(raw, method="vision")


def _claude_locate(images: list[Image.Image]) -> Optional[LocationResult]:
    """Send the first image to Claude Sonnet as a fallback vision model."""
    import base64
    import anthropic

    buf = io.BytesIO()
    images[0].save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()

    system = (
        "You are a geographic analyst for Dutch traffic management. "
        "Analyse traffic detour drawings on satellite imagery and infer the location. "
        "Reply ONLY with valid JSON — no markdown, no preamble:\n"
        '{"location":"...","coordinates":{"lat":0.0,"lng":0.0},'
        '"confidence":"high|medium|low","detected_features":[],'
        '"reasoning":"...","alternatives":[]}'
    )
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1000,
        system=system,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
                {"type": "text", "text": "Determine the location of this traffic detour drawing."},
            ],
        }],
    )
    raw = "".join(b.text for b in response.content if hasattr(b, "text"))
    return _parse_vision_response(raw, method="vision_claude")


def _parse_vision_response(raw: str, method: str) -> Optional[LocationResult]:
    """Parse a JSON string from a vision model into a LocationResult."""
    clean = raw.replace("```json", "").replace("```", "").strip()
    try:
        data = json.loads(clean)
    except json.JSONDecodeError as exc:
        print(f"  [vision] JSON parse error: {exc}\n  Raw: {clean[:200]}")
        return None

    coords_data = data.get("coordinates") or {}
    coords = (
        Coordinates(lat=float(coords_data["lat"]), lng=float(coords_data["lng"]))
        if coords_data.get("lat") and coords_data.get("lng")
        else None
    )
    return LocationResult(
        method=method,
        location=data.get("location", ""),
        coordinates=coords,
        confidence=data.get("confidence", "low"),
        features=data.get("detected_features", []),
        reasoning=data.get("reasoning", ""),
        alternatives=data.get("alternatives", []),
    )


# ---------------------------------------------------------------------------
# Comparison and result selection
# ---------------------------------------------------------------------------

def haversine_km(a: Coordinates, b: Coordinates) -> float:
    """Return the great-circle distance between two coordinates in kilometres."""
    r = 6371.0
    d_lat = math.radians(b.lat - a.lat)
    d_lng = math.radians(b.lng - a.lng)
    h = (
        math.sin(d_lat / 2) ** 2
        + math.cos(math.radians(a.lat))
        * math.cos(math.radians(b.lat))
        * math.sin(d_lng / 2) ** 2
    )
    return 2 * r * math.asin(math.sqrt(h))


def compare(
    ocr: Optional[LocationResult],
    vision: Optional[LocationResult],
) -> tuple[Optional[float], bool]:
    """Return (distance_km, flagged). flagged=True when distance > threshold."""
    if not (ocr and ocr.coordinates and vision and vision.coordinates):
        return None, False
    dist = haversine_km(ocr.coordinates, vision.coordinates)
    return dist, dist > DISCREPANCY_THRESHOLD_KM


def pick_final(
    ocr: Optional[LocationResult],
    vision: Optional[LocationResult],
    flagged: bool,
) -> Optional[LocationResult]:
    """
    Return the best result:
    - Single result available → use it.
    - Both available, agree → prefer OCR (free, fast).
    - Both available, disagree → prefer vision, annotate reasoning.
    """
    if not (ocr and vision):
        return ocr or vision

    winner = dataclasses.replace(vision, method="combined")
    if flagged:
        winner.reasoning = (
            f"⚠️ Discrepancy detected — vision result selected as primary.\n"
            f"  OCR:    {ocr.location} ({ocr.coordinates})\n"
            f"  Vision: {vision.location} ({vision.coordinates})\n"
            f"  {vision.reasoning}"
        )
    return winner


# ---------------------------------------------------------------------------
# Public pipeline API
# ---------------------------------------------------------------------------

def process_file(file_path: str, always_run_vision: bool = False) -> PipelineResult:
    """Run the full pipeline on a single file."""
    result = PipelineResult(file=file_path)
    print(f"\nProcessing: {file_path}")

    try:
        images = load_images(file_path)
    except Exception as exc:
        print(f"  [error] Could not load file: {exc}")
        return result

    ocr_result = ocr_locate(images)
    result.ocr_result = ocr_result

    needs_vision = always_run_vision or not ocr_result or ocr_result.confidence == "low"
    if needs_vision:
        result.vision_result = vision_locate(images)
    else:
        print("  [3/3] OCR confidence sufficient — skipping vision model.")

    dist, flagged = compare(ocr_result, result.vision_result)
    result.discrepancy_km = dist
    result.discrepancy_flagged = flagged
    result.final_result = pick_final(ocr_result, result.vision_result, flagged)

    return result


def process_batch(
    file_paths: list[str],
    always_run_vision: bool = False,
) -> list[PipelineResult]:
    return [process_file(fp, always_run_vision) for fp in file_paths]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python pipeline.py <file1.pdf> [file2.png ...]")
        sys.exit(1)

    results = process_batch(sys.argv[1:])

    for r in results:
        print(r.summary())

    out_path = Path("pipeline_results.json")
    out_path.write_text(
        json.dumps([r.to_dict() for r in results], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nResults saved to {out_path}")
