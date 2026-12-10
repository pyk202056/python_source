# pip install pyyaml

# ZIP 파일을 직접 다운로드한 경우
from pathlib import Path
import zipfile

BASE_DIR = Path(__file__).resolve().parent

ZIP_PATH = BASE_DIR / "AquariumDataset.zip"
DATASET_DIR = BASE_DIR / "AquariumData"

with zipfile.ZipFile(ZIP_PATH, "r") as target_file:
    target_file.extractall(DATASET_DIR)

print("압축 해제 완료 :", DATASET_DIR)



