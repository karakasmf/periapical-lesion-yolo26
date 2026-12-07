r"""
Mendeley Data - Panoramic periapical lesion dataset downloader.
Dataset: https://data.mendeley.com/datasets/kx52tk2ddj/3
Usage:
    python mendeley_data_downloader.py
    python mendeley_data_downloader.py --out D:\datasets\panoramic
    python mendeley_data_downloader.py --out D:\datasets\panoramic --keep-zip
"""

import argparse
import zipfile
from pathlib import Path

DOWNLOAD_URL = "https://data.mendeley.com/public-api/zip/kx52tk2ddj/download/3"
DATASET_NAME = "panoramic_periapical_lesion"
TOTAL_SIZE_GB = 8.31


def download(url: str, dest: Path) -> None:
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Dataset       : Panoramic Periapical Lesion (Mendeley Data)")
    print(f"URL           : {url}")
    print(f"Estimated size: ~{TOTAL_SIZE_GB} GB")
    print(f"Destination   : {dest}")
    print()

    downloaded = 0
    last_pct = -1

    def reporthook(block, block_size, total):
        nonlocal downloaded, last_pct
        downloaded = block * block_size
        if total > 0:
            pct = min(int(downloaded * 100 / total), 100)
            if pct != last_pct:
                filled = pct // 2
                bar = "#" * filled + "-" * (50 - filled)
                mb = downloaded / 1024 / 1024
                total_mb = total / 1024 / 1024
                print(f"\r[{bar}] {pct:3d}%  {mb:.0f}/{total_mb:.0f} MB",
                      end="", flush=True)
                last_pct = pct

    print("Downloading...")
    urllib.request.urlretrieve(url, dest, reporthook)
    size_mb = dest.stat().st_size / 1024 / 1024
    print(f"\nDownload complete: {dest} ({size_mb:.0f} MB)")


def extract(zip_path: Path, out_dir: Path) -> None:
    print(f"\nExtracting: {zip_path}")
    print(f"Target     : {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path) as zf:
        members = zf.infolist()
        total = len(members)
        for i, member in enumerate(members, 1):
            if i % 200 == 0 or i == total:
                print(f"\r  {i}/{total} files extracted", end="", flush=True)
            zf.extract(member, out_dir)

    print(f"\nExtraction complete: {out_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Mendeley Data - Panoramic Periapical Lesion dataset downloader"
    )
    parser.add_argument(
        "--out",
        default="dataset",
        help="Output directory for extracted dataset (default: ./dataset)",
    )
    parser.add_argument(
        "--keep-zip",
        action="store_true",
        help="Keep the ZIP file after extraction",
    )
    args = parser.parse_args()

    out_dir = Path(args.out).resolve()
    zip_path = out_dir.parent / f"{DATASET_NAME}.zip"

    print("=" * 60)
    print("  Mendeley Data Downloader")
    print("=" * 60)

    download(DOWNLOAD_URL, zip_path)
    extract(zip_path, out_dir)

    if not args.keep_zip:
        zip_path.unlink()
        print(f"ZIP deleted: {zip_path}")

    print(f"\nDataset ready: {out_dir}")
    print("\nTo use with the pipeline, set the environment variable:")
    print(f"  Windows : set PANORAMIC_DATASET_DIR={out_dir}\\<inner_folder>")
    print(f"  Linux   : export PANORAMIC_DATASET_DIR={out_dir}/<inner_folder>")
    print("Or update _DEFAULT_DATASET_BASE in paths.py.")


if __name__ == "__main__":
    main()
