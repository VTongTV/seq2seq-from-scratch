import shutil
import urllib.request
import zipfile

from utils.paths import DATA_DIR


def download_file(url, dest):
    urllib.request.urlretrieve(url, dest)
    return dest


def extract_zip(zip_path, dest_dir):
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest_dir)


def main():
    url = "https://www.manythings.org/anki/fra-eng.zip"
    dest_dir = DATA_DIR / "tatoeba"
    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir / "fra-eng.zip"
    download_file(url, zip_path)
    extract_zip(zip_path, dest_dir)
    shutil.move(str(dest_dir / "fra.txt"), str(dest_dir / "tatoeba_en_fr.txt"))
    zip_path.unlink()


if __name__ == "__main__":
    main()