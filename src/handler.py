"""AWS Lambda handler: draw bounding boxes around faces in images uploaded to S3.

Flow
----
1. An S3 ``ObjectCreated:*`` notification invokes this function for the source bucket.
2. The uploaded image is downloaded, decoded with OpenCV, and scanned with
   YuNet, OpenCV's DNN face detector (``cv2.FaceDetectorYN``).
3. A green bounding box (with a small label) is drawn around every detected face.
4. The annotated image is uploaded to a *different* S3 bucket under ``OUTPUT_PREFIX``.

OpenCV and NumPy are provided by the Lambda layer built by
``scripts/build_layer.py``; the small YuNet ONNX model is bundled with this
function under ``models/``. If no face is found, the original bytes are copied to
the destination bucket unchanged so every uploaded image produces an output object.
"""

from __future__ import annotations

import logging
import math
import os
import urllib.parse
from functools import lru_cache
from typing import Any

import boto3
import cv2
import numpy as np

logger = logging.getLogger()
logger.setLevel(logging.INFO)

# Formats that OpenCV can both decode and encode in this project.
SUPPORTED_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp"})

CONTENT_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}

# OpenCV's JPEG encoder expects .jpg even when the source file is named .jpeg.
ENCODE_EXTENSIONS = {".jpeg": ".jpg"}

BOX_COLOR = (0, 255, 0)  # Green in BGR (OpenCV's channel order).
DEFAULT_MODEL_NAME = "face_detection_yunet_2023mar.onnx"
DEFAULT_OUTPUT_PREFIX = "processed/"
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

_s3_client: Any = None


def get_s3_client() -> Any:
    """Return a cached boto3 S3 client so connections are reused across invocations."""
    global _s3_client
    if _s3_client is None:
        _s3_client = boto3.client("s3")
    return _s3_client


def resolve_model_path() -> str:
    """Locate the YuNet ONNX model, preferring an explicit FACE_MODEL_PATH override."""
    custom_path = os.getenv("FACE_MODEL_PATH", "").strip()
    if custom_path:
        return custom_path

    model_name = os.getenv("FACE_MODEL_NAME", "").strip() or DEFAULT_MODEL_NAME
    return os.path.join(MODELS_DIR, model_name)


@lru_cache(maxsize=4)
def load_face_detector(
    model_path: str,
    score_threshold: float = 0.7,
    nms_threshold: float = 0.3,
    top_k: int = 5000,
) -> "cv2.FaceDetectorYN":
    """Load and cache an OpenCV YuNet DNN face detector."""
    if not os.path.isfile(model_path):
        raise RuntimeError(
            f"Could not find the YuNet face detection model at {model_path!r}. "
            "Check FACE_MODEL_PATH / FACE_MODEL_NAME and that models/ is deployed "
            "with the function."
        )
    try:
        detector = cv2.FaceDetectorYN_create(
            model_path, "", (320, 320), score_threshold, nms_threshold, top_k
        )
    except cv2.error as exc:
        raise RuntimeError(
            f"Could not load OpenCV YuNet face detector from {model_path!r}: {exc}"
        ) from exc
    return detector


def _rate_env(name: str, default: float) -> float:
    """Read a probability-like setting that must be in the interval (0, 1]."""
    raw = os.getenv(name, str(default)).strip()
    try:
        value = float(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be a number, got {raw!r}") from exc
    if not math.isfinite(value) or not 0.0 < value <= 1.0:
        raise RuntimeError(f"{name} must be a finite number in (0, 1], got {value}")
    return value


def _int_env(name: str, default: int, minimum: int) -> int:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer, got {raw!r}") from exc
    if value < minimum:
        raise RuntimeError(f"{name} must be >= {minimum}, got {value}")
    return value


def detect_faces(
    image: np.ndarray,
    detector: "cv2.FaceDetectorYN",
) -> list[tuple[int, int, int, int]]:
    """Detect faces with YuNet and return clamped ``(x, y, width, height)`` boxes.

    YuNet accepts a BGR image and its score/NMS thresholds are configured on the
    detector. Boxes are sorted top-to-bottom, then left-to-right.
    """
    height, width = image.shape[:2]
    if width == 0 or height == 0:
        return []

    # Images processed by one warm Lambda can have different sizes.
    detector.setInputSize((width, height))
    try:
        _, raw_faces = detector.detect(image)
    except cv2.error as exc:
        raise RuntimeError(f"OpenCV face detection failed: {exc}") from exc

    if raw_faces is None:
        return []

    faces: list[tuple[int, int, int, int]] = []
    for face in raw_faces:
        raw_x, raw_y, raw_w, raw_h = (float(v) for v in face[:4])
        right = raw_x + raw_w
        bottom = raw_y + raw_h
        # Drop boxes that do not overlap the image at all (YuNet can emit them).
        if right <= 0 or bottom <= 0 or raw_x >= width or raw_y >= height:
            continue
        x1 = max(0, min(width - 1, int(round(raw_x))))
        y1 = max(0, min(height - 1, int(round(raw_y))))
        x2 = max(0, min(width, int(round(right))))
        y2 = max(0, min(height, int(round(bottom))))
        if x2 <= x1 or y2 <= y1:
            continue
        faces.append((x1, y1, x2 - x1, y2 - y1))

    faces.sort(key=lambda box: (box[1], box[0]))
    return faces


def draw_bounding_boxes(
    image: np.ndarray, faces: list[tuple[int, int, int, int]]
) -> np.ndarray:
    """Return a copy of ``image`` with a green box and label for every face."""
    annotated = image.copy()
    height, width = annotated.shape[:2]
    short_side = min(height, width)

    box_thickness = max(2, min(8, round(short_side / 400)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.45, min(1.2, short_side / 800))
    font_thickness = max(1, box_thickness // 2)

    for index, (x, y, w, h) in enumerate(faces, start=1):
        x1 = max(0, int(x))
        y1 = max(0, int(y))
        x2 = min(width - 1, int(x + w))
        y2 = min(height - 1, int(y + h))
        if x2 <= x1 or y2 <= y1:
            continue

        cv2.rectangle(annotated, (x1, y1), (x2, y2), BOX_COLOR, box_thickness)

        label = f"Face {index}"
        (text_width, text_height), baseline = cv2.getTextSize(
            label, font, font_scale, font_thickness
        )

        # Prefer placing the label above the box; otherwise draw it inside the top-left.
        if y1 - text_height - 8 >= 0:
            bg_top = y1 - text_height - 8
            text_baseline = y1 - 6
        else:
            bg_top = y1
            text_baseline = y1 + text_height + 4

        bg_right = min(width - 1, x1 + text_width + 8)
        bg_bottom = min(height - 1, text_baseline + baseline)
        cv2.rectangle(annotated, (x1, bg_top), (bg_right, bg_bottom), BOX_COLOR, cv2.FILLED)
        cv2.putText(
            annotated,
            label,
            (x1 + 4, text_baseline),
            font,
            font_scale,
            (0, 0, 0),
            font_thickness,
            cv2.LINE_AA,
        )

    return annotated


def decode_image(image_bytes: bytes) -> np.ndarray:
    """Decode image bytes into a 3-channel BGR OpenCV image."""
    buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Uploaded object could not be decoded as an image")
    return image


def encode_image(image: np.ndarray, extension: str) -> bytes:
    """Encode a BGR image using the format implied by its original extension."""
    extension = extension.lower()
    encode_extension = ENCODE_EXTENSIONS.get(extension, extension)

    params: list[int] = []
    if encode_extension == ".jpg":
        params = [cv2.IMWRITE_JPEG_QUALITY, 95]
    elif encode_extension == ".png":
        params = [cv2.IMWRITE_PNG_COMPRESSION, 3]
    elif encode_extension == ".webp":
        params = [cv2.IMWRITE_WEBP_QUALITY, 95]

    success, encoded = cv2.imencode(encode_extension, image, params)
    if not success:
        raise RuntimeError(f"OpenCV could not encode the output image as {extension!r}")
    return encoded.tobytes()


def process_image(
    image_bytes: bytes,
    extension: str,
    detector: "cv2.FaceDetectorYN",
) -> tuple[bytes, list[tuple[int, int, int, int]]]:
    """Detect faces and return ``(output_bytes, faces)``.

    When no face is detected the original bytes are returned untouched.
    """
    image = decode_image(image_bytes)
    faces = detect_faces(image, detector)
    if not faces:
        return image_bytes, faces

    annotated = draw_bounding_boxes(image, faces)
    return encode_image(annotated, extension), faces


def build_output_key(source_key: str, prefix: str) -> str:
    """Build the destination key, e.g. ``photos/a.jpg`` -> ``processed/photos/a.jpg``."""
    clean_prefix = prefix.strip("/")
    if not clean_prefix:
        return source_key
    return f"{clean_prefix}/{source_key.lstrip('/')}"


def _extract_source(record: dict[str, Any]) -> tuple[str, str] | None:
    """Return ``(bucket, decoded_key)`` for an S3 ObjectCreated record, else ``None``."""
    if record.get("eventSource") != "aws:s3":
        logger.warning("Ignoring non-S3 record from event source %r", record.get("eventSource"))
        return None

    event_name = str(record.get("eventName", ""))
    if not event_name.startswith("ObjectCreated:"):
        logger.info("Ignoring S3 event %r", event_name)
        return None

    try:
        bucket = record["s3"]["bucket"]["name"]
        encoded_key = record["s3"]["object"]["key"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Malformed S3 event record: {record!r}") from exc

    if not bucket or not encoded_key:
        raise ValueError("S3 event record is missing the bucket name or object key")

    # S3 event keys are URL-encoded (spaces become '+', literal '+' becomes '%2B').
    return str(bucket), urllib.parse.unquote_plus(str(encoded_key))


def lambda_handler(
    event: dict[str, Any], context: Any, s3_client: Any = None
) -> dict[str, Any]:
    """Lambda entry point.

    ``s3_client`` is optional and exists so unit tests can inject a fake client.
    AWS always invokes the handler with ``(event, context)``.
    """
    output_bucket = os.getenv("OUTPUT_BUCKET", "").strip()
    if not output_bucket:
        raise RuntimeError("OUTPUT_BUCKET environment variable is required")

    output_prefix = os.getenv("OUTPUT_PREFIX", DEFAULT_OUTPUT_PREFIX)
    score_threshold = _rate_env("FACE_SCORE_THRESHOLD", 0.7)
    nms_threshold = _rate_env("FACE_NMS_THRESHOLD", 0.3)
    top_k = _int_env("FACE_TOP_K", 5000, minimum=1)

    detector = load_face_detector(
        resolve_model_path(),
        score_threshold=score_threshold,
        nms_threshold=nms_threshold,
        top_k=top_k,
    )
    client = s3_client if s3_client is not None else get_s3_client()

    processed: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    for record in event.get("Records", []):
        source = _extract_source(record)
        if source is None:
            continue

        source_bucket, source_key = source
        extension = os.path.splitext(source_key)[1].lower()

        if extension not in SUPPORTED_EXTENSIONS:
            logger.info("Skipping non-image object s3://%s/%s", source_bucket, source_key)
            skipped.append(
                {
                    "bucket": source_bucket,
                    "key": source_key,
                    "reason": "unsupported file extension",
                }
            )
            continue

        if source_bucket == output_bucket:
            raise ValueError(
                "OUTPUT_BUCKET must be different from the source bucket; "
                "writing back to the trigger bucket would cause an infinite loop"
            )

        response = client.get_object(Bucket=source_bucket, Key=source_key)
        body = response["Body"].read()
        if not body:
            raise ValueError(f"Source object is empty: s3://{source_bucket}/{source_key}")

        output_bytes, faces = process_image(body, extension, detector)

        output_key = build_output_key(source_key, output_prefix)
        client.put_object(
            Bucket=output_bucket,
            Key=output_key,
            Body=output_bytes,
            ContentType=CONTENT_TYPES[extension],
        )

        logger.info(
            "Processed s3://%s/%s -> s3://%s/%s (%d face(s) detected)",
            source_bucket,
            source_key,
            output_bucket,
            output_key,
            len(faces),
        )

        processed.append(
            {
                "source_bucket": source_bucket,
                "source_key": source_key,
                "output_bucket": output_bucket,
                "output_key": output_key,
                "faces_detected": len(faces),
                "bounding_boxes": [
                    {"x": x, "y": y, "width": w, "height": h} for x, y, w, h in faces
                ],
            }
        )

    return {"processed": processed, "skipped": skipped}
