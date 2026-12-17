"""Fetch the public archive from Yandex Disk or extract a local copy."""

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
from zipfile import ZipFile

SHA256 = "2cce2d3672be5735bd575e517706a41bd1c4a0e5db941bdfbc18a5268765289c"
PUBLIC = "https://disk.yandex.ru/d/YHEYBQ3mEMhQwg"
NAMES = ("catalog.parquet", "requests.parquet", "requests_extra.parquet", "history.parquet")


def fetch(path):
    params = urlencode({"public_key": PUBLIC, "path": "/public_dataset.zip"})
    url = "https://cloud-api.yandex.net/v1/disk/public/resources/download?" + params
    tmp = path.with_suffix(".part")
    for retry in range(3):
        try:
            with urlopen(url, timeout=45) as response:
                link = json.load(response)["href"]
            with urlopen(link, timeout=120) as response, tmp.open("wb") as file:
                n = 0
                while block := response.read(2**20):
                    file.write(block)
                    n += 1
                    if n % 100 == 0:
                        print(f"Downloaded {n} MiB", flush=True)
            if digest(tmp) != SHA256:
                raise ValueError("Incomplete download or changed archive")
            tmp.replace(path)
            return
        except (OSError, ValueError) as exc:
            print("Download error:", type(exc).__name__, flush=True)
            time.sleep(2 * (retry + 1))
    raise SystemExit(
        f"Скачай public_dataset.zip вручную из {PUBLIC} и запусти python prepare.py --zip <путь>"
    )


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        while buf := f.read(2**20):
            sha.update(buf)
    return sha.hexdigest()


def extract(archive, folder):
    folder.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as source:
        for name in NAMES:
            matches = [k for k in source.namelist() if Path(k).name == name and "__MACOSX" not in k]
            if len(matches) != 1:
                raise ValueError(f"Expected one {name}, got {matches}")
            dest = folder / name
            if dest.exists():
                raise FileExistsError(f"{dest} already exists. Use a fresh --data directory.")
            print(f"Extracting {name}", flush=True)
            with source.open(matches[0]) as inp, dest.with_suffix(".part").open("wb") as out:
                shutil.copyfileobj(inp, out, length=2**20)
            dest.with_suffix(".part").replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zip", type=Path, help="local archive with four parquet files")
    p.add_argument("--data", type=Path, default=Path("data"))
    args = p.parse_args()
    zip_path = args.zip or Path("public_dataset.zip")
    if not args.zip:
        if not zip_path.exists():
            fetch(zip_path)
        if digest(zip_path) != SHA256:
            raise SystemExit("Wrong checksum. For a different dataset pass --zip explicitly.")
    extract(zip_path, args.data)
