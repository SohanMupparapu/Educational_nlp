"""
Script 1: Image Preprocessor — Text-Preserving Watermark Removal
=================================================================

Problem:
  Textbook images (Telugu/Tamil, grades 1–10) contain translucent diagonal
  watermarks such as "SAMPLE", "TELANGANA", publisher stamps etc., overlaid on
  real content that includes printed text in Indic scripts, captions, labels,
  and line-art illustrations.

  Naive inpainting erases BOTH the watermark AND the real text underneath.

Solution — Text-Preserving Watermark Removal (v2):
  1. Detect watermark pixels using LOCAL MAX residual + achromatic filter.
       - Build local background estimate via morphological dilation (local max).
       - Watermark pixels = moderately darker than local background (8–80 levels)
         AND achromatic (near-zero chrominance in LAB A,B channels).
  2. Detect real TEXT / INK pixels (very dark, < 100 gray).
       - Dilate slightly to protect stroke edges.
  3. SUBTRACT protected ink pixels from watermark mask → safe inpaint mask.
  4. Shape filter: keep only elongated / large blobs (diagonal stamp-like shapes).
  5. Inpaint only the safe mask → watermark gone, real text preserved.
"""

import os
import cv2
import numpy as np
from pathlib import Path
import json
import zipfile
import argparse
import logging
from datetime import datetime

os.makedirs("output", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("output/image_preprocessing.log"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)


# ─── Watermark Detection (v2 — local max residual) ───────────────────────────

def detect_watermark_mask(image: np.ndarray) -> np.ndarray:
    """
    Detect translucent grey watermark pixels.

    Uses local-max (morphological dilation) as background estimate.
    Watermark pixels are moderately darker than their local neighbourhood
    AND achromatic (near-neutral chrominance).

    Returns binary mask (uint8, 0 or 255).
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Step 1: Local background via dilation (local maximum)
    kernel_bg    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    bg_local_max = cv2.dilate(gray.astype(np.float32), kernel_bg)

    # Step 2: Residual — how much darker is each pixel vs its local background?
    residual = bg_local_max - gray.astype(np.float32)

    # Step 3: Watermark range — moderate darkening (not as dark as real ink)
    wm_residual = ((residual > 8) & (residual < 80)).astype(np.uint8) * 255

    # Step 4: Achromatic test — watermarks are near-neutral grey in LAB
    lab  = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    A, B = lab[:, :, 1], lab[:, :, 2]
    achromatic = (
        (np.abs(A.astype(np.float32) - 128) < 12) &
        (np.abs(B.astype(np.float32) - 128) < 12)
    ).astype(np.uint8) * 255

    candidate = cv2.bitwise_and(wm_residual, achromatic)

    # Step 5: Morphological cleanup
    kernel  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(candidate, cv2.MORPH_OPEN,  kernel, iterations=1)
    cleaned = cv2.morphologyEx(cleaned,   cv2.MORPH_CLOSE, kernel, iterations=2)

    # Step 6: Shape filter — diagonal text stamps are elongated or large
    contours, _ = cv2.findContours(
        cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    final_mask = np.zeros_like(cleaned)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 80:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = w / (h + 1e-5)
        if aspect > 1.2 or area > 200:
            cv2.drawContours(final_mask, [cnt], -1, 255, -1)

    return final_mask


# ─── Real Text / Ink Protection ──────────────────────────────────────────────

def detect_ink_mask(image: np.ndarray) -> np.ndarray:
    """
    Detect real printed text / ink pixels (very dark content).

    These are the actual letters, strokes, and illustrations that must be
    kept intact. Dark pixels (gray < 100) plus a small dilation halo.

    Returns binary mask (uint8) — 255 where real ink is.
    """
    gray  = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ink   = (gray < 100).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.dilate(ink, kernel, iterations=2)


# ─── Text-Preserving Removal ─────────────────────────────────────────────────

def remove_watermark_text_preserving(
    image: np.ndarray
) -> tuple[np.ndarray, dict]:
    """
    Full watermark removal pipeline with real-ink preservation.

    Returns:
        (result_image, info_dict)
    """
    info = {
        "watermark_detected":    False,
        "watermark_pixels":      0,
        "ink_protected_pixels":  0,
        "inpainted_pixels":      0,
    }

    # 1. Detect watermark candidates
    wm_mask   = detect_watermark_mask(image)
    wm_pixels = cv2.countNonZero(wm_mask)

    if wm_pixels == 0:
        return image.copy(), info

    info["watermark_detected"] = True
    info["watermark_pixels"]   = int(wm_pixels)

    # 2. Detect real ink
    ink_mask           = detect_ink_mask(image)
    ink_pixels         = cv2.countNonZero(ink_mask)
    info["ink_protected_pixels"] = int(ink_pixels)

    # 3. Safe mask = watermark candidates minus ink pixels
    no_ink    = cv2.bitwise_not(ink_mask)
    safe_mask = cv2.bitwise_and(wm_mask, no_ink)
    safe_px   = cv2.countNonZero(safe_mask)
    info["inpainted_pixels"] = int(safe_px)

    if safe_px == 0:
        log.info(
            f"  Watermark detected ({wm_pixels}px) but all overlapping "
            f"with ink — skipping inpaint to protect content"
        )
        return image.copy(), info

    log.info(
        f"  Watermark: {wm_pixels}px detected | "
        f"{ink_pixels}px ink protected | "
        f"{safe_px}px to inpaint"
    )

    # 4. Slight dilation of safe mask, then re-protect ink
    k            = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    safe_dilated = cv2.dilate(safe_mask, k, iterations=1)
    safe_dilated = cv2.bitwise_and(safe_dilated, no_ink)   # re-protect ink

    # 5. Inpaint
    result = cv2.inpaint(image, safe_dilated, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
    return result, info


# ─── Image Enhancement ───────────────────────────────────────────────────────

def enhance_image(image: np.ndarray) -> np.ndarray:
    """CLAHE contrast + mild sharpening for better VLM readability."""
    lab      = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b  = cv2.split(lab)
    clahe    = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_clahe  = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge([l_clahe, a, b]), cv2.COLOR_LAB2BGR)
    kernel   = np.array([[0, -0.5, 0], [-0.5, 3, -0.5], [0, -0.5, 0]])
    return cv2.filter2D(enhanced, -1, kernel)


# ─── Batch Processing ────────────────────────────────────────────────────────

def process_image_zip(zip_path: str, output_dir: str) -> dict:
    """Extract, clean, and save all images from zip."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = output_dir / "raw"
    raw_dir.mkdir(exist_ok=True)

    log.info(f"Extracting images from {zip_path}")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(raw_dir)

    image_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
    all_images = [
        p for p in raw_dir.rglob("*")
        if p.suffix.lower() in image_extensions
    ]
    log.info(f"Found {len(all_images)} images")

    manifest = []
    stats = {
        "total":             len(all_images),
        "watermark_removed": 0,
        "ink_preserved":     0,
        "enhanced":          0,
        "errors":            0,
    }

    for idx, img_path in enumerate(all_images):
        log.info(f"[{idx+1}/{len(all_images)}] {img_path.name}")
        try:
            image = cv2.imread(str(img_path))
            if image is None:
                log.warning(f"  Cannot read {img_path.name}, skipping")
                stats["errors"] += 1
                continue

            original_size = image.shape[:2]

            # Text-preserving watermark removal
            cleaned, wm_info = remove_watermark_text_preserving(image)

            if wm_info["watermark_detected"]:
                stats["watermark_removed"] += 1
                if wm_info["ink_protected_pixels"] > 0:
                    stats["ink_preserved"] += 1

            # Enhance
            enhanced = enhance_image(cleaned)
            stats["enhanced"] += 1

            # Save
            lang     = "tamil" if "tamil" in str(img_path).lower() else "telugu"
            out_name = f"{lang}_{img_path.stem}_clean.png"
            out_path = output_dir / out_name
            cv2.imwrite(str(out_path), enhanced)

            manifest.append({
                "original":         img_path.name,
                "language":         lang,
                "cleaned":          out_name,
                "watermark_detected":wm_info["watermark_detected"],
                "watermark_pixels": wm_info["watermark_pixels"],
                "ink_protected_px": wm_info["ink_protected_pixels"],
                "inpainted_pixels": wm_info["inpainted_pixels"],
                "original_size":    list(original_size),
            })

        except Exception as e:
            log.error(f"  Error: {e}")
            stats["errors"] += 1

    manifest_path = output_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({"stats": stats, "images": manifest}, f, indent=2, ensure_ascii=False)

    log.info(f"\nDone! Stats: {stats}")
    log.info(f"Manifest saved to {manifest_path}")
    return stats


# ─── CLI ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Text-preserving watermark removal for Telugu/Tamil textbook images.\n"
            "Removes translucent watermarks (SAMPLE, TELANGANA, etc.)\n"
            "while keeping all real printed text and illustrations intact."
        )
    )
    parser.add_argument("--zip",    default="image_data.zip",         help="Input zip")
    parser.add_argument("--output", default="output/image_processed", help="Output dir")
    args = parser.parse_args()

    stats = process_image_zip(args.zip, args.output)
    print(f"\n✅ Preprocessing complete: {stats}")
