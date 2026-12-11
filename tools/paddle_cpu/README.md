# Optional CPU OCR worker (Windows x64 / CPython 3.12)

EasyOCR remains the application's default. This directory does not change the
application environment or install anything at startup. GPU Paddle is not used.

## Normal radar application

Launch the existing entry point with `.venv/Scripts/python.exe -m cezai.ui`.
Select **Gerçek analiz**, then **OCR yolları…**. Enter the separately installed
worker Python and local Latin model directory and press **Kaydet**. Paths persist
in `%LOCALAPPDATA%/CezAI/ocr.json`; the engine selection is never persisted.
Select **PaddleOCR CPU — manuel doğrulamalı pilot** for the next analysis.
Its early-reading profile is on, small crops are off and preprocessing is raw.
EasyOCR remains the initial selection after restart.

`CEZAI_OCR_CONFIG` can select another JSON file; its relative paths resolve next
to that file. `CEZAI_OCR_PYTHON`, `CEZAI_OCR_MODEL`, `CEZAI_OCR_CACHE` override paths.
See `ocr.example.json`. No user-specific installation path is embedded in source.
Moving/removing the external environment requires updating these settings; the
application does not install or download missing packages/models automatically.

Pilot OCR consensus is displayed as **Aday: … · MANUEL**, never an automatically
approved vehicle plate. After stopping analysis, inspect the original evidence
in the archive and use manual verification only if independently readable. The
typed canonical plate must match the candidate. An unreadable or incorrect
candidate stays pending; it must not be forced into a successful approval.
Pending pilot records cannot produce penalty PDF/Excel exports. Approval uses
LatePlateLinker with live authorization and an atomic review audit; it creates no
second violation and changes no speed, fine, date or evidence fields. Legacy
non-pilot reports keep their existing behavior. There is no external penalty
sending integration in this application.

For acceptance only, `CEZAI_DATABASE_URL` and `CEZAI_EVIDENCE_ROOT` allow the
standard entry point to use an isolated SQLite DB and evidence directory.
Defaults remain the existing `cezai.db` and project evidence directory. Do not
use a real database for experimental acceptance. Runtime failures retain their
traceback in stderr and the footer tooltip; the alarm also shows the actual
exception message rather than implying every failure is a DB failure.

1. Obtain the wheels in `requirements.lock` from official PyPI. Keep the exact
   versions and SHA-256 hashes; do not install them into the project's `.venv`.
2. Obtain the four files in `model-manifest.json` from the official PaddlePaddle
   Hugging Face model repository. The manifest pins their content even if the
   upstream `main` revision changes. A hash mismatch must stop setup.
3. Run with Windows x64 CPython 3.12 (paths are examples):

```powershell
python -B tools/paddle_cpu/setup_worker.py --destination C:/CezAI-OCR/CPU --wheelhouse C:/OCR-downloads/wheels --model-source C:/OCR-downloads/latin-model --verify-only
python -B tools/paddle_cpu/setup_worker.py --destination C:/CezAI-OCR/CPU --wheelhouse C:/OCR-downloads/wheels --model-source C:/OCR-downloads/latin-model
```

The destination must be new and outside the project. `--verify-only` checks the
model hashes and performs pip's hash-checked offline dependency dry run. A failed
installation is left for inspection; rerunning never overwrites an environment.

Select the backend only at an explicit composition point:

```python
from cezai.vision.ocr_strategies import PaddleOCRStrategy
from cezai.vision.plate_reader import PlateReader

backend = PaddleOCRStrategy(
    worker_python="C:/CezAI-OCR/CPU/venv/Scripts/python.exe",
    model_directory="C:/CezAI-OCR/CPU/latin-model",
    cache_directory="C:/CezAI-OCR/CPU/cache",
    preprocessing="raw",
)
reader = PlateReader(ocr_strategy=backend)
# VideoPipeline closes its real PlateReader in finally. Standalone callers must:
try:
    pass  # use reader.update/read_text here
finally:
    reader.close()
```

Fallback is an explicit choice: `PlateReader()` uses the cached EasyOCR models
and fails clearly if they are absent. Downloads require explicit
`download_enabled=True`; no worker/model installation is attempted by the app.
An explicitly selected Paddle backend fails closed on timeout or malformed
response instead of silently mixing votes from another engine.

`read_text().is_valid` means format/confidence acceptance, and `update()` retains
its legacy tentative return value. Check `is_confirmed(track_id)` before
persistence, or use `VideoPipeline(require_confirmed_plate=True)` as the real
analysis service already does. Neither a single valid crop nor preprocessing
alternatives constitute a confirmed plate.

`small_plate_reads_per_track=0` and `departing_confirmation=False` retain baseline
sampling. The opt-in experiments share the original total read/probe limits and
never turn preprocessing variants into separate votes. Keep these switches off
until the report's limitations and target deployment performance are reviewed.

The low-level `LatePlateLinker` seam remains available for integrations, but the
real pilot analysis service queues manual review instead of calling it on OCR
consensus automatically. It only fills an empty plate on one matching committed
event and rejects vehicle rows shared by multiple violations. Schema and
Observer notifications are unchanged.

Official references:
[PaddleOCR recognition module](https://www.paddleocr.ai/latest/en/version3.x/module_usage/text_recognition.html),
[Latin recognition model](https://huggingface.co/PaddlePaddle/latin_PP-OCRv5_mobile_rec),
[PaddlePaddle 3.2.2](https://pypi.org/project/paddlepaddle/3.2.2/),
[PaddleOCR 3.3.2](https://pypi.org/project/paddleocr/3.3.2/).
