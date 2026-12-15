"""Download and unpack the DSB 2018 stage-1 training data (needs a Kaggle account).

Usage:
    python data/download_data.py --out data

Requires the Kaggle CLI (`pip install kaggle`), a ~/.kaggle/kaggle.json token and the
competition rules accepted at https://www.kaggle.com/c/data-science-bowl-2018.
The images are never committed to git.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


def main() -> None:
    """Download stage1_train.zip with the Kaggle CLI and extract it."""
    parser = argparse.ArgumentParser(description="Download the DSB 2018 training data.")
    parser.add_argument("--out", default="data", help="folder that will hold stage1_train")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    archive = out / "stage1_train.zip"

    if not archive.exists():
        if shutil.which("kaggle") is None:
            sys.exit(
                "Kaggle CLI not found. Install it with `pip install kaggle`, or download "
                "stage1_train.zip manually from the competition page into "
                f"{out}/ and run this script again."
            )
        subprocess.run(
            [
                "kaggle",
                "competitions",
                "download",
                "-c",
                "data-science-bowl-2018",
                "-f",
                "stage1_train.zip",
                "-p",
                str(out),
            ],
            check=True,
        )
    target = out / "stage1_train"
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(target)
    print(f"Done. Now run: export CSE281_DATA_DIR={target}")


if __name__ == "__main__":
    main()
