from __future__ import annotations

import io
import os
import sys
import unittest
import urllib.parse
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import handler  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"
FACE_IMAGE = FIXTURES / "astronaut.jpg"
NO_FACE_IMAGE = FIXTURES / "no_face.png"

SOURCE_BUCKET = "demo-source-bucket"
DEST_BUCKET = "demo-processed-bucket"


class FakeS3Client:
    """In-memory stand-in for boto3's S3 client."""

    def __init__(self, objects: dict[tuple[str, str], bytes] | None = None):
        self.objects = dict(objects or {})
        self.put_calls: list[dict[str, object]] = []

    def get_object(self, Bucket: str, Key: str) -> dict[str, io.BytesIO]:
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

    def put_object(self, Bucket: str, Key: str, Body: bytes, ContentType: str | None = None) -> dict[str, str]:
        payload = bytes(Body)
        self.put_calls.append(
            {"Bucket": Bucket, "Key": Key, "Body": payload, "ContentType": ContentType}
        )
        self.objects[(Bucket, Key)] = payload
        return {"ETag": '"fake-etag"'}


def s3_event(
    bucket: str,
    key: str,
    *,
    encode_key: bool = True,
    event_name: str = "ObjectCreated:Put",
    event_source: str = "aws:s3",
) -> dict:
    stored_key = urllib.parse.quote_plus(key) if encode_key else key
    return {
        "Records": [
            {
                "eventSource": event_source,
                "eventName": event_name,
                "s3": {
                    "bucket": {"name": bucket},
                    "object": {"key": stored_key},
                },
            }
        ]
    }


class HandlerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.face_bytes = FACE_IMAGE.read_bytes()
        self.no_face_bytes = NO_FACE_IMAGE.read_bytes()

        env = patch.dict(
            os.environ,
            {
                "OUTPUT_BUCKET": DEST_BUCKET,
                "OUTPUT_PREFIX": "processed/",
                "FACE_MODEL_NAME": "face_detection_yunet_2023mar.onnx",
                "FACE_SCORE_THRESHOLD": "0.7",
                "FACE_NMS_THRESHOLD": "0.3",
                "FACE_TOP_K": "5000",
            },
            clear=True,
        )
        env.start()
        self.addCleanup(env.stop)

    def test_uploaded_face_image_is_annotated_and_saved(self) -> None:
        source_key = "photos/astronaut.jpg"
        s3 = FakeS3Client({(SOURCE_BUCKET, source_key): self.face_bytes})

        result = handler.lambda_handler(
            s3_event(SOURCE_BUCKET, source_key), None, s3_client=s3
        )

        self.assertEqual(result["skipped"], [])
        self.assertEqual(len(result["processed"]), 1)
        item = result["processed"][0]
        self.assertEqual(item["source_bucket"], SOURCE_BUCKET)
        self.assertEqual(item["source_key"], source_key)
        self.assertEqual(item["output_bucket"], DEST_BUCKET)
        self.assertEqual(item["output_key"], "processed/photos/astronaut.jpg")
        self.assertEqual(item["faces_detected"], 1)

        boxes = item["bounding_boxes"]
        self.assertEqual(len(boxes), 1)
        box = boxes[0]
        self.assertGreater(box["width"], 0)
        self.assertGreater(box["height"], 0)

        # Exactly one object was written, with the right key and content type.
        self.assertEqual(len(s3.put_calls), 1)
        put_call = s3.put_calls[0]
        self.assertEqual(put_call["Bucket"], DEST_BUCKET)
        self.assertEqual(put_call["Key"], "processed/photos/astronaut.jpg")
        self.assertEqual(put_call["ContentType"], "image/jpeg")

        output_bytes = s3.objects[(DEST_BUCKET, "processed/photos/astronaut.jpg")]
        self.assertNotEqual(output_bytes, self.face_bytes)

        original = cv2.imdecode(np.frombuffer(self.face_bytes, np.uint8), cv2.IMREAD_COLOR)
        annotated = cv2.imdecode(np.frombuffer(output_bytes, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(annotated.shape, original.shape)

        # The detected area now contains bright green box pixels...
        x, y, w, h = box["x"], box["y"], box["width"], box["height"]
        region = annotated[max(0, y - 2) : y + h + 3, max(0, x - 2) : x + w + 3]
        green = (
            (region[:, :, 1] > 160)
            & (region[:, :, 0] < 110)
            & (region[:, :, 2] < 110)
        )
        self.assertGreater(int(green.sum()), 50)

        # ...and the output image differs noticeably from the original.
        diff = cv2.absdiff(annotated, original)
        self.assertGreater(int((diff.max(axis=2) > 40).sum()), 100)

    def test_multiple_faces_are_all_detected_and_boxed(self) -> None:
        original = cv2.imread(str(FACE_IMAGE), cv2.IMREAD_COLOR)
        self.assertIsNotNone(original)
        tiled = np.hstack([original, original])  # Two identical faces side by side.
        ok, encoded = cv2.imencode(".jpg", tiled, [cv2.IMWRITE_JPEG_QUALITY, 90])
        self.assertTrue(ok)
        source_bytes = encoded.tobytes()

        s3 = FakeS3Client({(SOURCE_BUCKET, "duo.jpg"): source_bytes})
        result = handler.lambda_handler(
            s3_event(SOURCE_BUCKET, "duo.jpg"), None, s3_client=s3
        )

        item = result["processed"][0]
        self.assertEqual(item["faces_detected"], 2)
        boxes = item["bounding_boxes"]
        self.assertEqual(len(boxes), 2)
        self.assertLess(boxes[0]["x"], boxes[1]["x"])

        annotated = cv2.imdecode(
            np.frombuffer(s3.objects[(DEST_BUCKET, "processed/duo.jpg")], np.uint8),
            cv2.IMREAD_COLOR,
        )
        for box in boxes:
            x, y, w, h = box["x"], box["y"], box["width"], box["height"]
            mid_y = y + h // 2
            sample = annotated[mid_y - 4 : mid_y + 5, max(0, x - 4) : x + 6]
            green = (
                (sample[:, :, 1] > 150)
                & (sample[:, :, 0] < 120)
                & (sample[:, :, 2] < 120)
            )
            self.assertTrue(green.any(), f"No green box found near left edge of face {box}")

    def test_no_face_copies_original_bytes_unchanged(self) -> None:
        s3 = FakeS3Client({(SOURCE_BUCKET, "blank.png"): self.no_face_bytes})

        result = handler.lambda_handler(
            s3_event(SOURCE_BUCKET, "blank.png"), None, s3_client=s3
        )

        item = result["processed"][0]
        self.assertEqual(item["faces_detected"], 0)
        self.assertEqual(item["bounding_boxes"], [])
        self.assertEqual(item["output_key"], "processed/blank.png")
        self.assertEqual(len(s3.put_calls), 1)
        self.assertEqual(s3.put_calls[0]["Body"], self.no_face_bytes)
        self.assertEqual(s3.put_calls[0]["ContentType"], "image/png")

    def test_url_encoded_key_with_spaces_and_plus_is_handled(self) -> None:
        source_key = "my photos/astronaut + copy.jpg"
        s3 = FakeS3Client({(SOURCE_BUCKET, source_key): self.face_bytes})
        event = s3_event(SOURCE_BUCKET, source_key)
        self.assertIn("%2B", event["Records"][0]["s3"]["object"]["key"])

        result = handler.lambda_handler(event, None, s3_client=s3)

        item = result["processed"][0]
        self.assertEqual(item["source_key"], source_key)
        self.assertEqual(item["output_key"], f"processed/{source_key}")
        self.assertEqual(item["faces_detected"], 1)
        self.assertIn((DEST_BUCKET, f"processed/{source_key}"), s3.objects)

    def test_uppercase_extension_and_prefix_without_slash(self) -> None:
        os.environ["OUTPUT_PREFIX"] = "annotated/results"
        s3 = FakeS3Client({(SOURCE_BUCKET, "PORTRAIT.JPG"): self.face_bytes})

        result = handler.lambda_handler(
            s3_event(SOURCE_BUCKET, "PORTRAIT.JPG"), None, s3_client=s3
        )

        item = result["processed"][0]
        self.assertEqual(item["output_key"], "annotated/results/PORTRAIT.JPG")
        self.assertEqual(item["faces_detected"], 1)
        self.assertEqual(s3.put_calls[0]["ContentType"], "image/jpeg")

    def test_non_image_upload_is_skipped(self) -> None:
        s3 = FakeS3Client()  # get_object would raise KeyError if it were called.

        result = handler.lambda_handler(
            s3_event(SOURCE_BUCKET, "notes/readme.txt"), None, s3_client=s3
        )

        self.assertEqual(result["processed"], [])
        self.assertEqual(len(result["skipped"]), 1)
        self.assertEqual(result["skipped"][0]["key"], "notes/readme.txt")
        self.assertEqual(s3.put_calls, [])

    def test_non_create_and_non_s3_records_are_ignored(self) -> None:
        s3 = FakeS3Client()
        event = {
            "Records": [
                *s3_event(
                    SOURCE_BUCKET, "deleted.jpg", event_name="ObjectRemoved:Delete"
                )["Records"],
                *s3_event(
                    SOURCE_BUCKET, "other.jpg", event_source="aws:sqs"
                )["Records"],
            ]
        }

        result = handler.lambda_handler(event, None, s3_client=s3)

        self.assertEqual(result, {"processed": [], "skipped": []})
        self.assertEqual(s3.put_calls, [])

    def test_corrupt_image_raises_value_error(self) -> None:
        s3 = FakeS3Client({(SOURCE_BUCKET, "broken.jpg"): b"this is not an image"})

        with self.assertRaisesRegex(ValueError, "could not be decoded"):
            handler.lambda_handler(
                s3_event(SOURCE_BUCKET, "broken.jpg"), None, s3_client=s3
            )
        self.assertEqual(s3.put_calls, [])

    def test_empty_object_raises_value_error(self) -> None:
        s3 = FakeS3Client({(SOURCE_BUCKET, "empty.png"): b""})

        with self.assertRaisesRegex(ValueError, "empty"):
            handler.lambda_handler(
                s3_event(SOURCE_BUCKET, "empty.png"), None, s3_client=s3
            )
        self.assertEqual(s3.put_calls, [])

    def test_missing_output_bucket_raises_runtime_error(self) -> None:
        os.environ.pop("OUTPUT_BUCKET")
        s3 = FakeS3Client({(SOURCE_BUCKET, "a.jpg"): self.face_bytes})

        with self.assertRaisesRegex(RuntimeError, "OUTPUT_BUCKET"):
            handler.lambda_handler(s3_event(SOURCE_BUCKET, "a.jpg"), None, s3_client=s3)
        self.assertEqual(s3.put_calls, [])

    def test_same_bucket_for_source_and_destination_is_rejected(self) -> None:
        os.environ["OUTPUT_BUCKET"] = SOURCE_BUCKET
        s3 = FakeS3Client()

        with self.assertRaisesRegex(ValueError, "different"):
            handler.lambda_handler(
                s3_event(SOURCE_BUCKET, "photo.jpg"), None, s3_client=s3
            )
        self.assertEqual(s3.put_calls, [])

    def test_invalid_face_settings_are_rejected(self) -> None:
        s3 = FakeS3Client()

        os.environ["FACE_SCORE_THRESHOLD"] = "0"
        with self.assertRaisesRegex(RuntimeError, "FACE_SCORE_THRESHOLD"):
            handler.lambda_handler(
                s3_event(SOURCE_BUCKET, "photo.jpg"), None, s3_client=s3
            )
        os.environ["FACE_SCORE_THRESHOLD"] = "1.5"
        with self.assertRaisesRegex(RuntimeError, "FACE_SCORE_THRESHOLD"):
            handler.lambda_handler(
                s3_event(SOURCE_BUCKET, "photo.jpg"), None, s3_client=s3
            )

        os.environ["FACE_SCORE_THRESHOLD"] = "0.7"
        os.environ["FACE_NMS_THRESHOLD"] = "0"
        with self.assertRaisesRegex(RuntimeError, "FACE_NMS_THRESHOLD"):
            handler.lambda_handler(
                s3_event(SOURCE_BUCKET, "photo.jpg"), None, s3_client=s3
            )

        os.environ["FACE_NMS_THRESHOLD"] = "0.3"
        os.environ["FACE_TOP_K"] = "0"
        with self.assertRaisesRegex(RuntimeError, "FACE_TOP_K"):
            handler.lambda_handler(
                s3_event(SOURCE_BUCKET, "photo.jpg"), None, s3_client=s3
            )
        self.assertEqual(s3.put_calls, [])

    def test_missing_model_file_raises_runtime_error(self) -> None:
        os.environ["FACE_MODEL_PATH"] = str(FIXTURES / "does-not-exist.onnx")
        s3 = FakeS3Client({(SOURCE_BUCKET, "photo.jpg"): self.face_bytes})

        with self.assertRaisesRegex(RuntimeError, "YuNet face detection model"):
            handler.lambda_handler(
                s3_event(SOURCE_BUCKET, "photo.jpg"), None, s3_client=s3
            )
        self.assertEqual(s3.put_calls, [])

    def test_high_score_threshold_rejects_weak_detections(self) -> None:
        # The astronaut face scores about 0.93, so a threshold of 1.0 finds nothing.
        os.environ["FACE_SCORE_THRESHOLD"] = "1.0"
        s3 = FakeS3Client({(SOURCE_BUCKET, "astronaut.jpg"): self.face_bytes})

        result = handler.lambda_handler(
            s3_event(SOURCE_BUCKET, "astronaut.jpg"), None, s3_client=s3
        )

        item = result["processed"][0]
        self.assertEqual(item["faces_detected"], 0)
        self.assertEqual(s3.put_calls[0]["Body"], self.face_bytes)

    def test_build_output_key(self) -> None:
        self.assertEqual(
            handler.build_output_key("photos/a.jpg", "processed/"),
            "processed/photos/a.jpg",
        )
        self.assertEqual(
            handler.build_output_key("photos/a.jpg", "/processed"),
            "processed/photos/a.jpg",
        )
        self.assertEqual(
            handler.build_output_key("photos/a.jpg", "a/b/"),
            "a/b/photos/a.jpg",
        )
        self.assertEqual(handler.build_output_key("photos/a.jpg", ""), "photos/a.jpg")
        self.assertEqual(handler.build_output_key("photos/a.jpg", "/"), "photos/a.jpg")


class DetectionTests(unittest.TestCase):
    def test_bundled_yunet_model_is_used_by_default(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            model_path = handler.resolve_model_path()
        self.assertTrue(os.path.isfile(model_path), model_path)
        self.assertEqual(os.path.basename(model_path), handler.DEFAULT_MODEL_NAME)

    def test_boxes_are_clamped_to_image_and_sorted(self) -> None:
        class FakeDetector:
            def __init__(self) -> None:
                self.input_size = None

            def setInputSize(self, size: tuple[int, int]) -> None:
                self.input_size = size

            def detect(self, image: np.ndarray) -> tuple[int, np.ndarray]:
                return 1, np.array(
                    [
                        [90.0, 70.0, 40.0, 40.0],   # touches the right/bottom edge
                        [-10.0, -5.0, 50.0, 60.0],  # starts outside the top-left corner
                        [1000.0, 1000.0, 10.0, 10.0],  # completely outside
                    ],
                    dtype=np.float32,
                )

        detector = FakeDetector()
        image = np.zeros((100, 120, 3), dtype=np.uint8)

        faces = handler.detect_faces(image, detector)  # type: ignore[arg-type]

        self.assertEqual(detector.input_size, (120, 100))
        self.assertEqual(faces, [(0, 0, 40, 55), (90, 70, 30, 30)])

    def test_noise_and_tiny_images_return_no_faces(self) -> None:
        model_path = str(ROOT / "src" / "models" / handler.DEFAULT_MODEL_NAME)
        detector = handler.load_face_detector(model_path, 0.7, 0.3, 5000)
        rng = np.random.default_rng(7)
        for size in (1, 2, 8, 24):
            noise = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
            self.assertEqual(handler.detect_faces(noise, detector), [])

        blank = cv2.imread(str(NO_FACE_IMAGE), cv2.IMREAD_COLOR)
        self.assertEqual(handler.detect_faces(blank, detector), [])


class DrawingTests(unittest.TestCase):
    def test_draw_bounding_boxes_places_green_rectangles(self) -> None:
        canvas = np.zeros((240, 320, 3), dtype=np.uint8)
        faces = [(30, 60, 50, 60), (180, 80, 70, 80)]

        annotated = handler.draw_bounding_boxes(canvas, faces)

        # The input image must not be modified in place.
        self.assertTrue((canvas == 0).all())
        self.assertEqual(annotated.shape, canvas.shape)

        green = handler.BOX_COLOR
        for x, y, w, h in faces:
            self.assertEqual(tuple(int(v) for v in annotated[y + h // 2, x]), green)
            self.assertEqual(tuple(int(v) for v in annotated[y + h // 2, x + w]), green)
            self.assertEqual(tuple(int(v) for v in annotated[y, x + w // 2]), green)
            self.assertEqual(tuple(int(v) for v in annotated[y + h, x + w // 2]), green)
            # The middle of the face stays untouched.
            self.assertEqual(tuple(int(v) for v in annotated[y + h // 2, x + w // 2]), (0, 0, 0))

    def test_face_at_top_edge_does_not_draw_outside_image(self) -> None:
        canvas = np.zeros((80, 120, 3), dtype=np.uint8)
        annotated = handler.draw_bounding_boxes(canvas, [(0, 0, 40, 40), (200, 100, 50, 50)])

        self.assertEqual(annotated.shape, canvas.shape)
        self.assertEqual(tuple(int(v) for v in annotated[20, 0]), handler.BOX_COLOR)
        # The out-of-bounds box is ignored entirely.
        self.assertTrue((annotated[40:, 80:] == 0).all())


if __name__ == "__main__":
    unittest.main()
