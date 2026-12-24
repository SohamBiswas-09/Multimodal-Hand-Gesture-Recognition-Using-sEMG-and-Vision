"""Download and extract the synchronized Ceolini et al. (2020) sEMG + APS dataset.

Zenodo Record: 3663616 (https://doi.org/10.5281/zenodo.3663616)
Files downloaded by default:
    - relax21_raw_emg.zip
    - relax21_cropped_aps.zip
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List


ZENODO_API_URL = "https://zenodo.org/api/records/3663616"
DEFAULT_FILES = ["relax21_raw_emg.zip", "relax21_cropped_aps.zip"]


def fetch_record_metadata(api_url: str = ZENODO_API_URL) -> Dict:
    """Query Zenodo REST API for record file URLs, sizes, and MD5 checksums."""
    req = urllib.request.Request(api_url, headers={"User-Agent": "multimodal-semg-vision/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def compute_md5(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute hex MD5 checksum of a file."""
    h = hashlib.md5()
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path) -> None:
    """Stream-download a URL to destination path."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "multimodal-semg-vision/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, tmp_path.open("wb") as out:
        total = resp.headers.get("Content-Length")
        total_mb = int(total) / (1024 * 1024) if total else None
        downloaded = 0
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
        if total_mb is not None:
            print(f"Downloaded {dest.name} ({downloaded / (1024 * 1024):.1f} / {total_mb:.1f} MB)")
        else:
            print(f"Downloaded {dest.name} ({downloaded / (1024 * 1024):.1f} MB)")
    tmp_path.replace(dest)


def download_and_extract(
    output_dir: Path,
    target_files: List[str] | None = None,
    extract: bool = True,
) -> Dict[str, Path]:
    """Download requested Zenodo archives, verify MD5, and optionally extract."""
    targets = set(target_files or DEFAULT_FILES)
    output_dir.mkdir(parents=True, exist_ok=True)

    meta = fetch_record_metadata()
    files_info = {f["key"]: f for f in meta.get("files", [])}

    missing = targets - set(files_info.keys())
    if missing:
        raise ValueError(
            f"Requested files not found in Zenodo record 3663616: {sorted(missing)}. "
            f"Available: {sorted(files_info.keys())}"
        )

    results: Dict[str, Path] = {}
    for fname in sorted(targets):
        info = files_info[fname]
        url = info["links"]["self"]
        expected_checksum = info.get("checksum", "")
        expected_md5 = expected_checksum.split(":", 1)[1] if expected_checksum.startswith("md5:") else None
        size_mb = info.get("size", 0) / (1024 * 1024)

        zip_path = output_dir / fname
        need_download = True
        if zip_path.exists():
            if expected_md5 is None or compute_md5(zip_path) == expected_md5:
                print(f"[SKIP] {fname} already exists and passed checksum ({size_mb:.1f} MB).")
                need_download = False
            else:
                print(f"[WARN] {fname} checksum mismatch; re-downloading.")

        if need_download:
            print(f"[DOWNLOAD] {fname} ({size_mb:.1f} MB) from Zenodo...")
            download_file(url, zip_path)
            if expected_md5 is not None:
                actual_md5 = compute_md5(zip_path)
                if actual_md5 != expected_md5:
                    raise RuntimeError(
                        f"MD5 mismatch for {fname}: expected {expected_md5}, got {actual_md5}"
                    )
                print(f"[OK] MD5 verified for {fname}.")

        if extract:
            extract_dir = output_dir / zip_path.stem
            if extract_dir.exists() and any(extract_dir.iterdir()):
                print(f"[SKIP] Already extracted: {extract_dir}")
            else:
                print(f"[EXTRACT] Extracting {fname} -> {extract_dir} ...")
                extract_dir.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(zip_path, "r") as zf:
                    zf.extractall(extract_dir)
                print(f"[OK] Extracted {fname}.")
            results[fname] = extract_dir
        else:
            results[fname] = zip_path

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Ceolini et al. (2020) sEMG + APS dataset.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw/ceolini2020"),
        help="Target directory for raw archives and extracted folders.",
    )
    parser.add_argument(
        "--no-extract",
        action="store_true",
        help="Download zip archives without extracting.",
    )
    parser.add_argument(
        "--files",
        nargs="+",
        default=None,
        help="Specific Zenodo archive filenames to download (defaults to raw_emg + cropped_aps).",
    )
    parser.add_argument(
        "--list-only",
        action="store_true",
        help="List all files and sizes in Zenodo record 3663616 without downloading.",
    )
    args = parser.parse_args()

    if args.list_only:
        meta = fetch_record_metadata()
        print("Files in Zenodo Record 3663616:")
        for f in meta.get("files", []):
            print(f"  - {f['key']:40s} {f['size'] / (1024 * 1024):8.2f} MB  {f.get('checksum', '')}")
        return

    download_and_extract(args.output_dir, target_files=args.files, extract=not args.no_extract)


if __name__ == "__main__":
    main()
