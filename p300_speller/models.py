"""LDA baseline for classification of individual flashes."""

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import Epochs


def predict_lda(
    epochs: Epochs,
    train: slice,
    test: slice,
    artifact_limit: float | None = None,
) -> np.ndarray:
    """Fit on complete training trials and score the test flashes."""
    training = epochs.signal[train]
    testing = epochs.signal[test]
    train_signal = training.reshape(-1, *training.shape[-2:])
    train_labels = epochs.labels[train].ravel()
    if artifact_limit is not None:
        keep = np.ptp(train_signal, axis=-1).max(axis=-1) <= artifact_limit
        train_signal, train_labels = train_signal[keep], train_labels[keep]

    model = make_pipeline(
        StandardScaler(),
        LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=[0.5, 0.5]),
    )
    model.fit(train_signal.reshape(len(train_signal), -1), train_labels)
    scores = model.predict_proba(testing.reshape(epochs.labels[test].size, -1))[:, 1]
    return scores.reshape(epochs.labels[test].shape)
