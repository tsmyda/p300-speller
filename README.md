# P300 Speller

This project reconstructs characters from EEG recorded while participants with ALS copied words using a 6×6 visual speller. Using the BNCI 2014-008 dataset, the notebooks check stimulus annotations, preprocess EEG, train an LDA classifier to detect target flashes, and combine row and column scores to recover the intended text.

Run the four notebooks in order:

1. [Data and annotations](01_data.ipynb)
2. [EEG preprocessing](02_preprocessing.ipynb)
3. [LDA classification](03_lda.ipynb)
4. [Text reconstruction](04_first_text.ipynb)

```bash
uv sync --locked
uv run --locked jupyter lab
```
