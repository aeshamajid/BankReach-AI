
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from io import BytesIO

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

URL = (
    "https://archive.ics.uci.edu/static/"
    "public/222/bank+marketing.zip"
)

TARGET = RAW_DIR / "bank.csv"


def download_dataset():

    if TARGET.exists():
        print("Dataset already exists:", TARGET)
        return

    print("Downloading UCI Bank Marketing dataset...")

    with urlopen(URL, timeout=120) as response:
        archive = BytesIO(response.read())

    with ZipFile(archive) as outer_zip:

        with ZipFile(
            BytesIO(outer_zip.read("bank.zip"))
        ) as inner_zip:

            TARGET.write_bytes(
                inner_zip.read("bank.csv")
            )

    print("Dataset downloaded successfully.")
    print("Location:", TARGET)


if __name__ == "__main__":
    download_dataset()
