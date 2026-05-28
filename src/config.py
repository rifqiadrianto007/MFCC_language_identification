from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MANIFEST_DIR = PROCESSED_DIR / "manifests"
FEATURE_DIR = PROCESSED_DIR / "features"

LANGUAGE_FOLDERS = {
    "english": RAW_DATA_DIR / "english",
    "french": RAW_DATA_DIR / "french",
    "indonesian": RAW_DATA_DIR / "indonesian",
}

ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}
RANDOM_STATE = 42
TRAIN_RATIO = 0.80
VALIDATION_RATIO = 0.10
TEST_RATIO = 0.10
TARGET_SAMPLE_RATE = 22050
MAX_DURATION_SECONDS = 15.0
