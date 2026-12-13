import argparse
import hashlib
import json
import os
import subprocess
import sys
import zipfile

import requests


RECORD_URL = "https://zenodo.org/api/records/1188976"
SPEECH_ARCHIVE = "Audio_Speech_Actors_01-24.zip"
SPEECH_MD5 = "bc696df654c87fed845eb13823edef8a"


def download_speech_archive(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    archive_path = os.path.join(output_dir, SPEECH_ARCHIVE)

    response = requests.get(RECORD_URL, timeout=30)
    response.raise_for_status()
    record = response.json()

    file_info = next(
        (item for item in record["files"] if item["key"] == SPEECH_ARCHIVE),
        None,
    )
    if file_info is None:
        raise RuntimeError(f"Could not find {SPEECH_ARCHIVE} in the Zenodo record")

    download_url = file_info["links"]["self"]
    if os.path.isfile(archive_path):
        existing_md5 = hashlib.md5()
        with open(archive_path, "rb") as archive:
            for chunk in iter(lambda: archive.read(1024 * 1024), b""):
                existing_md5.update(chunk)
        if existing_md5.hexdigest() == SPEECH_MD5:
            print(f"Reusing verified archive: {archive_path}")
            return archive_path

    print(f"Downloading {SPEECH_ARCHIVE}...")
    with requests.get(download_url, stream=True, timeout=60) as download:
        download.raise_for_status()
        with open(archive_path, "wb") as archive:
            for chunk in download.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    archive.write(chunk)

    downloaded_md5 = hashlib.md5()
    with open(archive_path, "rb") as archive:
        for chunk in iter(lambda: archive.read(1024 * 1024), b""):
            downloaded_md5.update(chunk)

    if downloaded_md5.hexdigest() != SPEECH_MD5:
        os.remove(archive_path)
        raise RuntimeError("Downloaded RAVDESS archive failed MD5 verification")

    print(f"Verified archive: {archive_path}")
    return archive_path


def extract_dataset(archive_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    print(f"Extracting {archive_path}...")
    with zipfile.ZipFile(archive_path, "r") as archive:
        archive.extractall(output_dir)

    wav_count = sum(
        1
        for root, _, files in os.walk(output_dir)
        for filename in files
        if filename.lower().endswith(".wav")
    )
    if wav_count != 1440:
        raise RuntimeError(f"Expected 1440 RAVDESS speech WAV files, found {wav_count}")

    print(f"Extracted and verified {wav_count} WAV files in {output_dir}")


def check_environment(python_executable):
    code = (
        "import numpy,pandas,sklearn,librosa,soundfile,matplotlib,seaborn,tensorflow; "
        "import tensorflow as tf; print('TensorFlow', tf.__version__)"
    )
    subprocess.run([python_executable, "-c", code], check=True)


def main():
    project_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Download and prepare RAVDESS speech training data")
    parser.add_argument("--data-dir", default=os.path.join(project_dir, "emotion_training"))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()

    archive_path = download_speech_archive(args.data_dir)
    dataset_dir = args.data_dir
    wav_count = sum(
        1
        for root, _, files in os.walk(dataset_dir)
        for filename in files
        if filename.lower().endswith(".wav")
    )
    if wav_count == 0:
        extract_dataset(archive_path, args.data_dir)
    elif wav_count != 1440:
        raise RuntimeError(f"Expected 1440 RAVDESS speech WAV files, found {wav_count}")

    check_environment(args.python)

    if args.train:
        subprocess.run([
            args.python,
            os.path.join(os.path.dirname(__file__), "emotion_detector.py"),
            "train",
            "--dataset",
            dataset_dir,
            "--epochs",
            "200",
        ], check=True, cwd=args.data_dir)


if __name__ == "__main__":
    main()
