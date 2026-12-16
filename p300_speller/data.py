"""Load BNCI recordings and extract stimulus-locked epochs."""

from dataclasses import dataclass
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
import shutil

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfilt, sosfilt_zi

SAMPLE_RATE = 256
N_FLASHES = 12
N_REPETITIONS = 10
TRAIN_WORDS = 3
LETTERS_PER_WORD = 5
N_TRIALS = 35
GRID = np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ123456789_")).reshape(6, 6)
DATA_URL = "https://lampx.tugraz.at/~bci/database/008-2014"


@dataclass(frozen=True)
class Recording:
    """Continuous signal and annotations aligned to the flash samples."""

    signal: np.ndarray
    samples: np.ndarray
    labels: np.ndarray
    codes: np.ndarray
    reference: np.ndarray
    channels: tuple[str, ...]


@dataclass(frozen=True)
class Epochs:
    """Arrays ordered as character, repetition and flash."""

    signal: np.ndarray  # character × repetition × flash × channel × time
    labels: np.ndarray
    codes: np.ndarray  # canonical codes 0–5 for rows and 6–11 for columns
    onsets: np.ndarray  # seconds from the start of the recording
    reference: np.ndarray  # one character per trial
    channels: tuple[str, ...]
    times: np.ndarray  # seconds relative to the flash
    decision_window: float  # seconds of post-flash data used by the model


def download(subject: int, directory: Path) -> Path:
    """Cache an original MAT file locally."""
    if subject not in range(1, 9):
        raise ValueError("Identyfikator uczestnika musi należeć do zakresu 1–8.")
    path = directory / f"A{subject:02d}.mat"
    if path.is_file():
        return path

    directory.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with urlopen(f"{DATA_URL}/{path.name}", timeout=60) as response:
            with NamedTemporaryFile(dir=directory, delete=False) as handle:
                temporary = Path(handle.name)
                shutil.copyfileobj(response, handle)
        loadmat(temporary, variable_names=["data"])["data"]
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


def stimulus_mapping(names: np.ndarray, codes: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Map original flash identities to the rows and columns of GRID."""
    positions = []
    for name in names:
        match = re.fullmatch(r"(row|r|wiersz|col(?:umn)?|c|kolumna)[ _-]*([1-6])", str(name).strip(), re.I)
        if match:
            axis, number = match.groups()
            positions.append(int(number) - 1 + (0 if axis.lower() in {"row", "r", "wiersz"} else 6))
    if sorted(positions) == list(range(N_FLASHES)):
        return np.array(positions)

    # Some exports use numeric names. The published first three words identify
    # the mapping without consulting test responses or test annotations.
    expected = "2BACI5ROSEZUPPA"
    calibration_codes = codes[:len(expected), 0]
    calibration_labels = labels[:len(expected), 0]
    target_pairs = np.sort(calibration_codes[calibration_labels].reshape(-1, 2), axis=-1)
    for mapping in (np.arange(N_FLASHES), np.roll(np.arange(N_FLASHES), 6)):
        mapped = np.sort(mapping[target_pairs], axis=-1)
        if np.all(mapped[:, 0] < 6) and np.all(mapped[:, 1] >= 6):
            if "".join(GRID[mapped[:, 0], mapped[:, 1] - 6]) == expected:
                return mapping
    raise ValueError(f"Nieznane mapowanie Y_stim: {names.tolist()}")


def load_recording(path: Path) -> Recording:
    """Read an original A01–A08 MAT file, validating the stimulus sequence."""
    run = loadmat(path, simplify_cells=True)["data"]
    raw_codes = np.asarray(run["y_stim"]).ravel()
    raw_labels = np.asarray(run["y"]).ravel()
    signal = np.asarray(run["X"], dtype=np.float64)
    channels = tuple(str(channel).strip() for channel in run["channels"])
    if signal.shape != (len(raw_codes), len(channels)) or raw_labels.shape != raw_codes.shape:
        raise ValueError(f"{path.name}: niespójny rozmiar sygnału i znaczników.")

    # Use the onset of a nonzero marker. The second condition also supports
    # adjacent markers with different codes.
    samples = np.flatnonzero((raw_codes > 0) & (raw_codes != np.r_[0, raw_codes[:-1]]))
    shape = (N_TRIALS, N_REPETITIONS, N_FLASHES)
    if len(samples) != np.prod(shape):
        raise ValueError(f"{path.name}: oczekiwano {np.prod(shape)} błysków, znaleziono {len(samples)}.")

    samples = samples.reshape(shape)
    codes = raw_codes[samples].astype(int) - 1
    if not np.all(np.sort(codes, axis=-1) == np.arange(N_FLASHES)):
        raise ValueError(f"{path.name}: każde powtórzenie musi obejmować wszystkie wiersze i kolumny.")
    if not np.isin(raw_labels[samples], [1, 2]).all():
        raise ValueError(f"{path.name}: nieznana etykieta błysku.")
    labels = raw_labels[samples] == 2
    if not np.all(labels.sum(axis=-1) == 2):
        raise ValueError(f"{path.name}: oczekiwano dwóch docelowych błysków na powtórzenie.")

    codes = stimulus_mapping(np.atleast_1d(run.get("classes_stim", [])), codes, labels)[codes]
    targets = np.sort(codes[labels].reshape(N_TRIALS, N_REPETITIONS, 2), axis=-1)
    rows, columns = targets[:, 0].T
    if not (np.all(rows < 6) and np.all(columns >= 6) and np.all(targets == targets[:, :1])):
        raise ValueError(f"{path.name}: etykiety celu są niespójne w obrębie próby.")

    return Recording(signal, samples, labels, codes, GRID[rows, columns - 6], channels)


def extract_epochs(recording: Recording, band: tuple[float, float] = (0.5, 15)) -> Epochs:
    """Filter continuous EEG and extract baseline-corrected post-flash epochs."""
    signal, samples = recording.signal, recording.samples
    # Causal filtering keeps samples after the decision window out of an epoch.
    sos = butter(3, band, btype="bandpass", fs=SAMPLE_RATE, output="sos")
    initial_state = sosfilt_zi(sos)[:, :, None] * signal[0]
    filtered, _ = sosfilt(sos, signal, axis=0, zi=initial_state)
    before, after = round(0.2 * SAMPLE_RATE), round(0.8 * SAMPLE_RATE)
    offsets = np.arange(-before, after + 1)
    if samples.min() < before or samples.max() + after >= len(signal):
        raise ValueError("Zapis jest za krótki do wycięcia pełnych epok.")
    segments = filtered[samples[..., None] + offsets].swapaxes(-1, -2)
    segments -= segments[..., :before].mean(axis=-1, keepdims=True)

    # Average four consecutive samples per bin to obtain compact temporal features.
    bin_width = 4
    n_bins = (after + 1) // bin_width
    post = segments[..., before:before + n_bins * bin_width]
    post = post.reshape(*post.shape[:-1], n_bins, bin_width).mean(axis=-1)
    times = (np.arange(n_bins) * bin_width + (bin_width - 1) / 2) / SAMPLE_RATE
    return Epochs(
        post.astype(np.float32), recording.labels, recording.codes, samples / SAMPLE_RATE,
        recording.reference, recording.channels, times, (n_bins * bin_width - 1) / SAMPLE_RATE,
    )
