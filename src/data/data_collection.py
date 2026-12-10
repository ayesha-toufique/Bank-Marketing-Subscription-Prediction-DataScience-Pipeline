from pathlib import Path
import time, zipfile, requests

class DataCollector:
    def __init__(self, url, archive_path, timeout=180):
        self.url, self.archive_path, self.timeout = url, Path(archive_path), timeout

    def download(self, attempts=4):
        self.archive_path.parent.mkdir(parents=True, exist_ok=True)
        last_error = None
        for attempt in range(1, attempts + 1):
            self.archive_path.unlink(missing_ok=True)
            try:
                with requests.get(self.url, stream=True, timeout=(20, self.timeout),
                                  headers={"User-Agent": "Mozilla/5.0"}) as response:
                    response.raise_for_status()
                    with self.archive_path.open("wb") as output:
                        for chunk in response.iter_content(262144):
                            if chunk: output.write(chunk)
                if not zipfile.is_zipfile(self.archive_path):
                    raise ValueError("Downloaded file is not a valid ZIP archive")
                return self.archive_path
            except (requests.RequestException, OSError, ValueError) as exc:
                last_error = exc
                self.archive_path.unlink(missing_ok=True)
                if attempt < attempts: time.sleep(min(5 * attempt, 15))
        raise RuntimeError(f"Download failed after {attempts} attempts. Download the UCI archive manually, extract it, and place bank-additional-full.csv in data/raw/. Last error: {last_error}") from last_error

    def extract(self, destination):
        destination = Path(destination); destination.mkdir(parents=True, exist_ok=True)
        if not self.archive_path.exists() or not zipfile.is_zipfile(self.archive_path):
            raise FileNotFoundError(f"Valid ZIP archive not found: {self.archive_path}")
        with zipfile.ZipFile(self.archive_path) as archive: archive.extractall(destination)
        for nested in destination.rglob("bank-additional.zip"):
            with zipfile.ZipFile(nested) as archive: archive.extractall(destination)
        matches = list(destination.rglob("bank-additional-full.csv"))
        if not matches: raise FileNotFoundError("bank-additional-full.csv was not found after extraction")
        return matches[0]
