import os
from pathlib import Path

import polars as pl
import requests
from tqdm import tqdm

FILES = [
    "https://data.rees46.com/datasets/marketplace/2019-Oct.csv.gz",
    "https://data.rees46.com/datasets/marketplace/2019-Nov.csv.gz",
#    "https://data.rees46.com/datasets/marketplace/2019-Dec.csv.gz",
#    "https://data.rees46.com/datasets/marketplace/2020-Jan.csv.gz",
#    "https://data.rees46.com/datasets/marketplace/2020-Feb.csv.gz",
     "https://data.rees46.com/datasets/marketplace/2020-Mar.csv.gz", # Pour les tests
#    "https://data.rees46.com/datasets/marketplace/2020-Apr.csv.gz",
]

def download_file(url: str, output_dir: str = "data", chunk_size: int = 1024 * 1024) -> None:
    """Stream large files with progress monitoring and auto-resume."""
    os.makedirs(output_dir, exist_ok=True)
    filename = url.split("/")[-1]
    filepath = os.path.join(output_dir, filename)

    existing_size = os.path.getsize(filepath) if os.path.exists(filepath) else 0

    headers = {}
    if existing_size > 0:
        headers["Range"] = f"bytes={existing_size}-"

    with requests.get(url, headers=headers, stream=True, timeout=30) as response:
        if response.status_code == 416:
            print(f"File {filename} is already fully downloaded.")
            return

        response.raise_for_status()

        if response.status_code == 206:
            total_size = int(response.headers.get("content-range", "").split("/")[-1] or 0)
            mode = "ab"
        else:
            total_size = int(response.headers.get("content-length", 0))
            existing_size = 0
            mode = "wb"

        with open(filepath, mode) as f, tqdm(
            desc=filename,
            initial=existing_size,
            total=total_size,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))

def generate_sample_data():
    """
    This method generate the sample data for the downloaded dataset. It is
    based on the 2019-Oct.csv.gz file.
        1. We ensure the file is available at data folder
        2. We load the first 12_44_245 values
        3. Output the first 12_44_245 values to the same folder as sample.csv file
        Methods that takes no input and no output
    """
    data_dir = Path("data")
    source_path = data_dir / "2019-Oct.csv.gz"
    output_path = data_dir / "sample.csv"

    # 1. Ensure the source file exists
    if not source_path.is_file():
        raise FileNotFoundError(f"Source file not found at: {source_path.resolve()}")

    # 2 & 3. Lazily scan the gzip file, take top rows, and sink to CSV
    row_limit = 1_244_245
    (
        pl.scan_csv(source_path)
        .head(row_limit)
        .sink_csv(output_path)
    )


def generate_test_date():
    pl.scan_csv("data/2020-Mar.csv.gz").tail(20000).collect().write_csv("data/test.csv")
    return


def main():
    target_directory = "data"
    print(f"Starting downloads into: {target_directory}")
    for url in FILES:
        try:
            download_file(url, output_dir=target_directory)
        except requests.RequestException as exc:
            print(f"Failed downloading {url}: {exc}")
    print("Generating sample data")
    generate_sample_data()
    print("Generating test data")
    generate_test_date()

if __name__ == "__main__":
    main()
    # generate_sample_data()
    # generate_test_date()
