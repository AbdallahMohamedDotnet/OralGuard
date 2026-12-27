# OralGuard

**Neural Networks Project · Nahda University**

**Student** Abdallah Mohamed Abdallah  
**Student ID** 231050127

OralGuard explores the origin of English text. The local demo compares writing with human and ChatGPT answers. There are no validated oral results. Never use this to grade, accuse or discipline anyone.

## Start the included model

Install Docker Desktop or Docker Engine with Compose v2. Extract the archive and open a terminal inside OralGuard.

    docker compose up --build -d demo

Open http://localhost:8501 and try the two synthetic examples with identical first words. Paste a reviewed English transcript or an answer and select Analyze answer. To stop, run `docker compose down`. Subsequent starts use `docker compose up -d`. First build downloads dependencies and may take minutes. The demo uses saved weights, requires no training and runs offline after build. Compose binds to localhost. For direct Python use keep the server on a trusted machine, as demo.py listens on all interfaces.

## Reproduce on Linux x86-64 with Python 3.12

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python -m unittest discover -s tests
    python -m src.predict "There are several reasons why interest rates can change."
    python demo.py

Stop the server with Ctrl+C. For prediction alone install runtime.txt. Load only the trusted bundled model files. See [dataset credits and protocol](dataset/SOURCE.md). To rebuild data, train and regenerate charts, run these commands from the project root. The CSV is already included. Internet is required only for installation and optional downloads.

    python -m src.download_dataset
    python -m src.train --seed 42 --features 5000
    python -m src.evaluate

Alternatively run `docker compose run --build --rm train`. This mounts the project and overwrites models and results. Rebuild demo after retraining. Training requires more memory than inference. Allow roughly 8 GB of RAM. Exact scores can vary by hardware. The PDF documents the supplied run.

## How the experiment works

GroupShuffleSplit holds out 15% of questions for testing and 15% for validation. Fit vocabulary, document frequencies and style scaling on the remaining 70% only. Inputs exclude labels, questions, domains and IDs. Words ANN uses 5,000 word TF-IDF features. Enhanced models add 4,000 character fragments, up to 750 learned answer prefixes of one to five tokens and 17 standardized measurements scaled by 0.12. These include sentence length variation, repeated sentence starts, punctuation, lexical diversity and transitions. A matching opening only indicates a vocabulary match. The full vector has 9,767 values in this run.

Keras learns 128 ReLU units, 30% dropout, 64 ReLU units and a sigmoid with Adam at 0.001 and binary cross-entropy. Seeded batches of 32 train for up to 50 epochs. Restore the minimum validation loss after five epochs without improvement. Logistic regression and five cosine neighbors use the same enriched features. All models use threshold 0.5. The demo runs the exported ANN weights through NumPy and checks the implementation against saved predictions in tests.

| Test model | Accuracy | F1 | False positives |
|---|---:|---:|---:|
| Word-only ANN | 96.26% | 96.18% | 13 |
| Enhanced ANN | 97.97% | 97.96% | 12 |
| Logistic | 98.10% | 98.09% | 10 |
| KNN | 90.62% | 91.01% | 105 |

See results/metrics.csv, scores.csv, history.csv, split.csv and six PNGs. Row indices refer to cleaned data starting at zero. The 1.71 percentage point gain measures all new features together. This single split cannot isolate the effect of prefixes or establish reliable performance on short answers, non-native English, other generators or speech. Punctuation and formatting can be collection artifacts. Output scores are uncalibrated.

## Optional local audio and separate study

Follow dataset/SOURCE.md first. In a separate Python 3.12 environment install FFmpeg on the system PATH and run `python -m pip install openai-whisper`. The first use downloads base.en. The CLI accepts local MP3 or WAV, saves a new text file without overwriting it and sends no audio to a remote service.

    python -m src.transcribe_audio answer.wav reviewed.txt

Check recognition errors and punctuation before pasting into the demo. In the training environment use a populated private CSV with both labels in each retained fold.

    python -m src.train --oral dataset/oral_exam_dataset.csv
    python -m src.train --oral dataset/oral_exam_dataset.csv --generator GeneratorName

Oral runs overwrite oral_run/ only. Speakers and questions are independently partitioned. Cross-fold rows are excluded, so retained ratios can differ sharply from 70/15/15. Inspect split.csv and plan enough participants. Generator holdout excludes that generator from fitting and other assisted sources from test. Optional condition and language groups appear in separate CSVs. The demo always uses public models. No volunteer recordings, M4 or real-world cheating labels are included.

For a small oral training partition with no repeated first token, prefix extraction falls back to a minimum document frequency of one. Five or more retained training answers are required for KNN.

To regenerate the original presentation, install `python -m pip install reportlab==4.4.10` and run `python report/build.py`. The narrative and tables describe the original snapshot. Update them manually before rendering a different experiment.

The report cover uses optional REPORT_AUTHOR and REPORT_ID environment variables. Keep personal copies and recordings out of Git.

## Restore the full training artifacts

The demo and tests run directly from this checkout. To inspect the original full Keras network or KNN model, run the following from the project root before retraining.

    python -m src.restore_models

This joins the files under models/parts, verifies their SHA-256 checksums and writes models/oralguard.keras and models/knn_model.pkl. It preserves existing files. Retraining creates fresh versions directly.
