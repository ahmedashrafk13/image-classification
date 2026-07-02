"""
Downloads the Galaxy10 DECals dataset from Zenodo.
~1.4 GB HDF5 file containing 17,736 galaxy images at 256x256 RGB,
labelled across 10 morphology classes.
"""

import os
import sys
import requests
from tqdm import tqdm

DATA_DIR = "data"
FILENAME = "Galaxy10_DECals.h5"
# Zenodo record 10845026
GALAXY10_URL = "https://zenodo.org/records/10845026/files/Galaxy10_DECals.h5?download=1"

CLASS_NAMES = [
    "Disturbed",
    "Merging",
    "Round Smooth",
    "In-between Round Smooth",
    "Cigar-shaped Smooth",
    "Barred Spiral",
    "Unbarred Tight Spiral",
    "Unbarred Loose Spiral",
    "Edge-on without Bulge",
    "Edge-on with Bulge",
]


def download_galaxy10(force: bool = False) -> str:
    os.makedirs(DATA_DIR, exist_ok=True)
    filepath = os.path.join(DATA_DIR, FILENAME)

    if os.path.exists(filepath) and not force:
        size_mb = os.path.getsize(filepath) / 1e6
        print(f"Dataset already present at '{filepath}' ({size_mb:.0f} MB). Skipping download.")
        return filepath

    print("Downloading Galaxy10 DECals (~1.4 GB). This may take a few minutes...")
    print(f"Source: {GALAXY10_URL}\n")

    try:
        with requests.get(GALAXY10_URL, stream=True, timeout=60) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            with open(filepath, "wb") as f, tqdm(
                desc=FILENAME,
                total=total,
                unit="iB",
                unit_scale=True,
                unit_divisor=1024,
            ) as bar:
                for chunk in r.iter_content(chunk_size=8192):
                    written = f.write(chunk)
                    bar.update(written)
    except Exception as exc:
        # Clean up partial file on error
        if os.path.exists(filepath):
            os.remove(filepath)
        print(f"\nDownload failed: {exc}")
        sys.exit(1)

    size_mb = os.path.getsize(filepath) / 1e6
    print(f"\nSaved to '{filepath}' ({size_mb:.0f} MB)")
    return filepath


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download Galaxy10 DECals dataset")
    parser.add_argument("--force", action="store_true", help="Re-download even if file exists")
    args = parser.parse_args()
    download_galaxy10(force=args.force)
    print("\nClass labels:")
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {i}: {name}")
