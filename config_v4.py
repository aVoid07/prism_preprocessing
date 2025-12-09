"""Configuration for dual-pipeline audio feature extraction."""

import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATASET_DIR = os.path.join(DATA_DIR, "raw_dataset")
DATABASE_DIR = os.path.join(DATA_DIR, "database")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
LOGS_DIR = os.path.join(OUTPUT_DIR, "logs")
PREPROCESSED_PANNS_DIR = os.path.join(OUTPUT_DIR, "preprocessed_panns")
PREPROCESSED_CHROMAPRINT_DIR = os.path.join(OUTPUT_DIR, "preprocessed_chromaprint")

# Audio file extensions
AUDIO_EXTENSIONS = ['.wav', '.mp3', '.flac', '.ogg', '.m4a', '.aac', '.wma']

# PANNs pipeline (32kHz)
PANNS_SAMPLE_RATE = 32000
PANNS_TRIM_SILENCE = True
PANNS_TRIM_TOP_DB = 60
PANNS_NORMALIZE_AUDIO = True

# Speech folders for conditional noise reduction
SPEECH_FOLDERS = ['speech', 'interviews', 'podcast', 'voice', 'talk']
NR_STATIONARY = True
NR_PROP_DECREASE = 0.8

# Chromaprint pipeline (11kHz, no noise reduction)
CHROMAPRINT_SAMPLE_RATE = 11025
CHROMAPRINT_TRIM_SILENCE = True
CHROMAPRINT_TRIM_TOP_DB = 60

# Logging
LOG_LEVEL = 'INFO'
LOG_FORMAT = '%(asctime)s - %(levelname)s - %(message)s'
LOG_DATE_FORMAT = '%Y-%m-%d %H:%M:%S'

# Execution
SHOW_PROGRESS = True
CONTINUE_ON_ERROR = True

def create_all_directories():
    directories = [
        RAW_DATASET_DIR, DATABASE_DIR, LOGS_DIR,
        PREPROCESSED_PANNS_DIR, PREPROCESSED_CHROMAPRINT_DIR
    ]
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    print("✓ Directories initialized")


def get_audio_files(directory):
    audio_files = []
    if not os.path.exists(directory):
        return audio_files
    
    for root, dirs, files in os.walk(directory):
        for file in files:
            if any(file.lower().endswith(ext) for ext in AUDIO_EXTENSIONS):
                audio_files.append(os.path.join(root, file))
    
    return sorted(audio_files)


if __name__ == "__main__":
    print("Configuration Test")
    print(f"Base: {BASE_DIR}")
    print(f"PANNs: {PANNS_SAMPLE_RATE}Hz, NR={NR_PROP_DECREASE*100}% (speech only)")
    print(f"Chromaprint: {CHROMAPRINT_SAMPLE_RATE}Hz, no NR")
    create_all_directories()
    audio_files = get_audio_files(RAW_DATASET_DIR)
    print(f"Found {len(audio_files)} audio files")
