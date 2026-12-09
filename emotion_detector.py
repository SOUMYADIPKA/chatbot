import glob
import math
import os
import time
import wave
from threading import Thread

import librosa
import numpy as np
import pandas as pd
import pyaudio
import soundfile as sf
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import Conv1D, Dense, Dropout, Flatten, MaxPooling1D
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import to_categorical


EMOTION_LABELS = {
    1: "neutral",
    2: "calm",
    3: "happy",
    4: "sad",
    5: "angry",
    6: "fear",
    7: "disgust",
    8: "surprise",
}
MODEL_WEIGHTS = "best_initial_model.hdf5"
MODEL_CLASSES = "classes.npy"


def extract_mel_spectrogram(path, duration=3.0, sr=44100, n_mels=128):
    audio, sample_rate = librosa.load(
        path,
        res_type="kaiser_fast",
        duration=duration,
        sr=sr,
        offset=0.5,
    )
    mel = librosa.feature.melspectrogram(y=audio, sr=sample_rate, n_mels=n_mels, fmax=8000)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    target_width = 128
    if mel_db.shape[1] < target_width:
        mel_db = np.pad(mel_db, ((0, 0), (0, target_width - mel_db.shape[1])), mode="constant")
    else:
        mel_db = mel_db[:, :target_width]

    return np.mean(mel_db, axis=0)


def load_ravdess_dataframe(dataset_folder="Audio_Song_Actors_01-24"):
    rows = []
    for path in glob.glob(os.path.join(dataset_folder, "Actor_*", "*.wav")):
        filename = os.path.basename(path)
        parts = filename.split(".")[0].split("-")
        if len(parts) < 7:
            continue

        emotion_id = int(parts[2])
        actor_id = int(parts[6])
        rows.append({
            "gender": "female" if actor_id % 2 == 0 else "male",
            "emotion": EMOTION_LABELS.get(emotion_id, "unknown"),
            "actor": actor_id,
            "path": path,
        })

    if not rows:
        raise FileNotFoundError(
            f"No RAVDESS WAV files found in '{dataset_folder}'. "
            "Download RAVDESS and keep Actor_01 through Actor_24 inside this folder."
        )

    return pd.DataFrame(rows)


def build_classifier(input_width, learning_rate=0.001, num_classes=6):
    model = Sequential([
        Conv1D(64, kernel_size=10, activation="relu", input_shape=(input_width, 1)),
        Conv1D(128, kernel_size=10, activation="relu"),
        MaxPooling1D(pool_size=6),
        Dropout(0.4),
        Conv1D(128, kernel_size=10, activation="relu"),
        MaxPooling1D(pool_size=6),
        Dropout(0.4),
        Flatten(),
        Dense(256, activation="relu"),
        Dropout(0.4),
        Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train(dataset_folder="Audio_Song_Actors_01-24", epochs=200, batch_size=32):
    dataframe = load_ravdess_dataframe(dataset_folder)

    features = np.vstack([
        extract_mel_spectrogram(path)
        for path in dataframe["path"]
    ])

    labels = dataframe["emotion"].to_numpy()
    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(labels)
    labels_categorical = to_categorical(encoded_labels)

    np.save(MODEL_CLASSES, label_encoder.classes_)

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels_categorical,
        test_size=0.2,
        random_state=42,
        stratify=encoded_labels,
    )

    mean = np.mean(x_train, axis=0)
    std = np.std(x_train, axis=0)
    std[std == 0] = 1.0
    x_train = ((x_train - mean) / std)[..., np.newaxis]
    x_test = ((x_test - mean) / std)[..., np.newaxis]

    np.save("feature_mean.npy", mean)
    np.save("feature_std.npy", std)

    model = build_classifier(x_train.shape[1], num_classes=len(label_encoder.classes_))
    checkpoint = ModelCheckpoint(
        MODEL_WEIGHTS,
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        save_weights_only=True,
        verbose=1,
    )
    early_stop = EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_test, y_test),
        batch_size=batch_size,
        epochs=epochs,
        callbacks=[checkpoint, early_stop],
        verbose=1,
    )

    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    predictions = model.predict(x_test, verbose=0).argmax(axis=1)
    actual = y_test.argmax(axis=1)

    print(f"Test loss: {loss:.4f}")
    print(f"Test accuracy: {accuracy * 100:.2f}%")
    print(classification_report(
        actual,
        predictions,
        target_names=label_encoder.classes_,
        zero_division=0,
    ))
    print("Confusion matrix:")
    print(confusion_matrix(actual, predictions))

    model.save_weights(MODEL_WEIGHTS)
    return model, history


def predict(audio_folder="TestFiles", get_only_last=False, wait_for_filename="", verbose=True):
    if get_only_last:
        deadline = time.time() + 30
        while not os.path.exists(wait_for_filename) and time.time() < deadline:
            time.sleep(0.001)
        files = glob.glob(os.path.join(audio_folder, "*"))
        if not files:
            raise FileNotFoundError(f"No files found in '{audio_folder}'.")
        paths = [max(files, key=os.path.getctime)]
    else:
        paths = glob.glob(os.path.join(audio_folder, "*"))

    if not paths:
        raise FileNotFoundError(f"No audio files found in '{audio_folder}'.")

    features = np.vstack([extract_mel_spectrogram(path) for path in paths])

    mean = np.load("feature_mean.npy")
    std = np.load("feature_std.npy")
    features = ((features - mean) / std)[..., np.newaxis]

    classes = np.load(MODEL_CLASSES, allow_pickle=True)
    model = build_classifier(features.shape[1], num_classes=len(classes))
    model.load_weights(MODEL_WEIGHTS)

    probabilities = model.predict(features, verbose=1 if verbose else 0)
    predicted_ids = probabilities.argmax(axis=1)

    results = pd.DataFrame({
        "path": paths,
        "emotion": classes[predicted_ids],
        "confidence": probabilities.max(axis=1),
    })
    print(results.to_string(index=False))
    return results


def record_audio(output_folder="RecordedFiles", split_seconds=5, duration_minutes=-1,
                 real_time_predicting=False):
    os.makedirs(output_folder, exist_ok=True)

    chunk = 32
    channels = 1
    rate = 48000
    audio_format = pyaudio.paInt16

    def capture_once():
        audio = pyaudio.PyAudio()
        stream = audio.open(
            format=audio_format,
            channels=channels,
            rate=rate,
            input=True,
            frames_per_buffer=chunk,
        )

        frames = []
        for _ in range(math.ceil(split_seconds * rate / chunk)):
            frames.append(stream.read(chunk, exception_on_overflow=False))

        stream.stop_stream()
        stream.close()
        audio.terminate()

        number_files = len(glob.glob(os.path.join(output_folder, "*.wav")))
        output_path = os.path.join(output_folder, f"MyTest{number_files + 1}.wav")
        with wave.open(output_path, "wb") as wav_file:
            wav_file.setnchannels(channels)
            wav_file.setsampwidth(audio.get_sample_size(audio_format))
            wav_file.setframerate(rate)
            wav_file.writeframes(b"".join(frames))

        return output_path

    if duration_minutes < 0:
        return capture_once()

    elapsed_seconds = 0
    while elapsed_seconds < duration_minutes * 60:
        output_path = capture_once()
        if real_time_predicting:
            worker = Thread(
                target=predict,
                kwargs={
                    "audio_folder": output_folder,
                    "get_only_last": True,
                    "wait_for_filename": output_path,
                    "verbose": False,
                },
                daemon=True,
            )
            worker.start()
        elapsed_seconds += split_seconds

    return None


def save_demo_spectrogram(audio_path, output_image="mel_spectrogram.png"):
    audio, sample_rate = librosa.load(audio_path)
    mel = librosa.feature.melspectrogram(y=audio, sr=sample_rate, n_mels=128, fmax=8000)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    import matplotlib.pyplot as plt
    import librosa.display

    plt.figure(figsize=(10, 4))
    librosa.display.specshow(mel_db, sr=sample_rate, x_axis="time", y_axis="mel", fmax=8000)
    plt.colorbar(format="%+2.0f dB")
    plt.tight_layout()
    plt.savefig(output_image)
    plt.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train or predict speech emotion.")
    parser.add_argument("command", choices=["train", "predict", "record"])
    parser.add_argument("--dataset", default="Audio_Song_Actors_01-24")
    parser.add_argument("--folder", default="TestFiles")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--duration", type=float, default=-1)
    args = parser.parse_args()

    if args.command == "train":
        train(args.dataset, epochs=args.epochs)
    elif args.command == "predict":
        predict(args.folder)
    else:
        record_audio(duration_minutes=args.duration)
