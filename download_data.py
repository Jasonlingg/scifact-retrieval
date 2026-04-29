import os
import pathlib

from beir import util


def main():
    dataset = "scifact"
    url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset}.zip"

    out_dir = pathlib.Path(__file__).parent / "datasets"
    out_dir.mkdir(parents=True, exist_ok=True)

    target_dir = out_dir / dataset
    if target_dir.exists():
        print(f"Dataset already exists at {target_dir}. Skipping download.")
        return

    print(f"Downloading {dataset} to {out_dir}...")
    data_path = util.download_and_unzip(url, str(out_dir))
    print(f"Dataset downloaded and extracted to: {data_path}")


if __name__ == "__main__":
    main()
