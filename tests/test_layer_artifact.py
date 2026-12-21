from __future__ import annotations

import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAYER_ZIP = ROOT / "layers" / "opencv-layer.zip"
SITE_PACKAGES = "python/lib/python3.12/site-packages/"
MAX_UNCOMPRESSED_BYTES = 250 * 1024 * 1024


@unittest.skipUnless(LAYER_ZIP.is_file(), "layer zip not built; run: python scripts/build_layer.py")
class LayerArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.archive = zipfile.ZipFile(LAYER_ZIP)
        cls.names = set(cls.archive.namelist())
        cls.infos = cls.archive.infolist()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.archive.close()

    def test_uses_lambda_python_3_12_layer_layout(self) -> None:
        self.assertIn(SITE_PACKAGES + "cv2/__init__.py", self.names)
        self.assertIn(SITE_PACKAGES + "numpy/__init__.py", self.names)

    def test_contains_opencv_package_data(self) -> None:
        self.assertIn(SITE_PACKAGES + "cv2/data/__init__.py", self.names)
        self.assertIn(
            SITE_PACKAGES + "cv2/data/haarcascade_frontalface_default.xml",
            self.names,
        )

    def test_contains_linux_x86_64_shared_libraries_only(self) -> None:
        self.assertFalse(any(name.lower().endswith((".pyd", ".dll", ".dylib")) for name in self.names))
        cv2_shared_libs = [
            name
            for name in self.names
            if name.startswith(SITE_PACKAGES + "cv2/") and ".so" in Path(name).name
        ]
        self.assertTrue(cv2_shared_libs, "OpenCV native library is missing from the layer")
        self.assertTrue(
            any(
                name.startswith(SITE_PACKAGES + "opencv_python_headless.libs/") and ".so" in name
                for name in self.names
            ),
            "OpenCV bundled shared libraries are missing from the layer",
        )

    def test_has_no_python_caches_or_compiled_files(self) -> None:
        self.assertFalse(any("__pycache__" in name or name.endswith((".pyc", ".pyo")) for name in self.names))

    def test_uncompressed_size_fits_lambda_limit(self) -> None:
        total = sum(info.file_size for info in self.infos)
        self.assertLessEqual(total, MAX_UNCOMPRESSED_BYTES)
        self.assertGreater(total, 50 * 1024 * 1024)

    def test_archive_is_not_corrupt(self) -> None:
        self.assertIsNone(self.archive.testzip())


if __name__ == "__main__":
    unittest.main()
