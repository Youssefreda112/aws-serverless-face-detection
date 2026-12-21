#!/usr/bin/env python3
"""Build the OpenCV + NumPy AWS Lambda layer without Docker.

The script downloads manylinux x86_64 wheels for Python 3.12 (even when it runs
on Windows, macOS, or a different Python version) and packs them into:

    layers/opencv-layer.zip
      python/lib/python3.12/site-packages/cv2/...
      python/lib/python3.12/site-packages/numpy/...
      python/lib/python3.12/site-packages/opencv_python_headless.libs/...
      python/lib/python3.12/site-packages/numpy.libs/...

Usage:
    python scripts/build_layer.py
    python scripts/build_layer.py --output layers/opencv-layer.zip
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REQUIREMENTS = ROOT / "layers" / "requirements.txt"
DEFAULT_OUTPUT = ROOT / "layers" / "opencv-layer.zip"

# Must match the Lambda function runtime and architecture in template.yaml.
PYTHON_VERSION = "3.12"
ABI = "cp312"
PLATFORM = "manylinux2014_x86_64"
SITE_PACKAGES = Path("python") / "lib" / f"python{PYTHON_VERSION}" / "site-packages"

MAX_UNCOMPRESSED_BYTES = 250 * 1024 * 1024  # AWS Lambda limit for code + layers.


def prune_site_packages(site_packages: Path) -> None:
    """Remove files that are not needed at runtime to keep the layer smaller."""
    shutil.rmtree(site_packages / "bin", ignore_errors=True)
    for cache_dir in site_packages.rglob("__pycache__"):
        shutil.rmtree(cache_dir, ignore_errors=True)
    for pattern in ("*.pyc", "*.pyo"):
        for compiled_file in site_packages.rglob(pattern):
            compiled_file.unlink()


def build_layer(requirements: Path, output: Path, compresslevel: int) -> None:
    if not requirements.is_file():
        raise SystemExit(f"Requirements file not found: {requirements}")

    with tempfile.TemporaryDirectory(prefix="opencv-lambda-layer-") as temp_dir:
        site_packages = Path(temp_dir) / SITE_PACKAGES
        site_packages.mkdir(parents=True)

        # Install from wheels only. The explicit platform/ABI flags make pip
        # download Linux x86_64 packages regardless of the host OS.
        cmd = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--no-warn-conflicts",
            "--no-compile",
            "--only-binary=:all:",
            "--platform",
            PLATFORM,
            "--implementation",
            "cp",
            "--python-version",
            PYTHON_VERSION,
            "--abi",
            ABI,
            "--upgrade",
            "--target",
            str(site_packages),
            "--requirement",
            str(requirements),
        ]
        print("Installing Lambda wheels:", " ".join(cmd), sep="\n  ")
        subprocess.run(cmd, check=True)

        prune_site_packages(site_packages)

        files = sorted(path for path in site_packages.rglob("*") if path.is_file())
        if not files:
            raise SystemExit("pip produced no files; layer was not created")

        uncompressed_size = sum(path.stat().st_size for path in files)
        if uncompressed_size > MAX_UNCOMPRESSED_BYTES:
            raise SystemExit(
                f"Layer is {uncompressed_size / (1024 * 1024):.1f} MiB uncompressed, "
                "which exceeds the 250 MiB AWS Lambda limit."
            )

        output.parent.mkdir(parents=True, exist_ok=True)
        temp_zip = output.with_name(output.name + ".tmp")
        temp_zip.unlink(missing_ok=True)

        try:
            with zipfile.ZipFile(
                temp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=compresslevel
            ) as archive:
                for path in files:
                    arcname = (SITE_PACKAGES / path.relative_to(site_packages)).as_posix()
                    info = zipfile.ZipInfo.from_file(path, arcname, strict_timestamps=False)
                    info.compress_type = zipfile.ZIP_DEFLATED
                    # Shared libraries only need to be readable by the Lambda sandbox.
                    mode = 0o755 if ".so" in path.name else 0o644
                    info.external_attr = (0o100000 | mode) << 16
                    with path.open("rb") as source, archive.open(info, "w") as target:
                        shutil.copyfileobj(source, target, length=1024 * 1024)
            temp_zip.replace(output)
        finally:
            temp_zip.unlink(missing_ok=True)

    zipped_size = output.stat().st_size
    print()
    print(f"Layer created: {output}")
    print(f"  Files:         {len(files)}")
    print(f"  Uncompressed:  {uncompressed_size / (1024 * 1024):.1f} MiB (limit: 250 MiB)")
    print(f"  Zip size:      {zipped_size / (1024 * 1024):.1f} MiB")
    print(f"  Runtime:       python{PYTHON_VERSION}, x86_64 ({PLATFORM})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--requirements",
        type=Path,
        default=DEFAULT_REQUIREMENTS,
        help=f"Path to requirements file (default: {DEFAULT_REQUIREMENTS})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Path of the layer zip to create (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--compresslevel",
        type=int,
        default=9,
        choices=range(1, 10),
        metavar="1-9",
        help="ZIP deflate compression level (default: 9)",
    )
    args = parser.parse_args()
    build_layer(args.requirements.resolve(), args.output.resolve(), args.compresslevel)


if __name__ == "__main__":
    main()
