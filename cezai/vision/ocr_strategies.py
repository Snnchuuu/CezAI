"""Optional OCR strategies. Paddle stays in a CPU-only, isolated interpreter."""

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
import base64
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import threading

import numpy as np


class OCRBackendError(RuntimeError):
    """An explicitly selected backend could not complete a reading."""


@dataclass(frozen=True)
class OCRReading:
    raw_text: str = ""
    confidence: float = 0.0
    segments: int = 0


class IOCRStrategy(ABC):
    @abstractmethod
    def read(self, plate_crop: np.ndarray) -> OCRReading:
        """One crop, one observation; preprocessing alternatives are not votes."""

    def close(self) -> None:
        pass


def preprocess_easyocr(crop):
    import cv2
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    if gray.shape[0] < 60:
        scale = 60 / max(gray.shape[0], 1)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


def preprocess_paddle(crop, mode):
    import cv2
    if mode == "raw":
        return crop
    if mode != "padded":
        raise ValueError("Paddle preprocessing must be 'raw' or 'padded'.")
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    scale = 48 / max(gray.shape[0], 1)
    resized = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(resized, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)


class EasyOCRStrategy(IOCRStrategy):
    def __init__(self, *, reader=None, gpu=False, model_directory=None, download_enabled=False,
                 preprocess=preprocess_easyocr):
        if reader is None:
            import easyocr
            reader = easyocr.Reader(["en"], gpu=gpu, model_storage_directory=model_directory,
                                    download_enabled=download_enabled)
        self.reader = reader
        self.preprocess = preprocess

    def read(self, plate_crop):
        items = self.reader.readtext(self.preprocess(plate_crop),
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", detail=1)
        if not items:
            return OCRReading()
        items.sort(key=lambda item: item[0][0][0])
        return OCRReading("".join(text for _, text, _ in items),
                          float(np.mean([confidence for _, _, confidence in items])), len(items))


_WORKER_SCRIPT = Path(__file__).with_name("paddle_worker.py")
_PREFIX = "CEZAI_OCR:"


class PaddleOCRStrategy(IOCRStrategy):
    """CPU oneDNN worker; no Torch/Paddle DLL mixing or automatic model download.

    worker_python must belong to a separately installed CPU Paddle environment.
    Selecting this strategy is explicit; EasyOCR remains PlateReader's default.
    """

    def __init__(self, *, worker_python, model_directory, preprocessing="raw",
                 cpu_threads=4, startup_timeout=90.0, read_timeout=30.0,
                 cache_directory=None):
        self.python = Path(worker_python).expanduser().resolve()
        self.model_directory = Path(model_directory).expanduser().resolve()
        if not self.python.is_file():
            raise OCRBackendError(f"OCR Python interpreter not found: {self.python}")
        for name in ("inference.yml", "inference.json", "inference.pdiparams"):
            path = self.model_directory / name
            if not path.is_file() or path.stat().st_size == 0:
                raise OCRBackendError(f"Local Paddle model file missing: {path}")
        if preprocessing not in ("raw", "padded"):
            raise ValueError("Paddle preprocessing must be 'raw' or 'padded'.")
        if isinstance(cpu_threads, bool) or not isinstance(cpu_threads, int) or cpu_threads < 1:
            raise ValueError("cpu_threads must be a positive integer.")
        if not all(math.isfinite(x) and x > 0 for x in (startup_timeout, read_timeout)):
            raise ValueError("OCR timeouts must be finite and positive.")
        self.preprocessing, self.read_timeout = preprocessing, read_timeout
        self._lock, self._responses = threading.RLock(), queue.Queue(maxsize=4)
        self._stderr, self._sequence, self._closed = deque(maxlen=30), 0, False
        cache = Path(cache_directory) if cache_directory else Path.home() / ".cache/cezai/paddle"
        env = os.environ.copy()
        # FIX-PLATE-04: isolate the CPU backend, never inherit project Python/DLL hooks.
        for name in ("PYTHONPATH", "PYTHONHOME", "KMP_DUPLICATE_LIB_OK"):
            env.pop(name, None)
        env.update(PYTHONDONTWRITEBYTECODE="1", DISABLE_MODEL_SOURCE_CHECK="True",
                   PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="True", HF_HUB_OFFLINE="1",
                   CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS=str(cpu_threads),
                   PADDLE_PDX_CACHE_HOME=str(cache.expanduser().resolve()))
        try:
            self._process = subprocess.Popen(
                [str(self.python), "-B", str(_WORKER_SCRIPT), "--model-directory",
                 str(self.model_directory), "--cpu-threads", str(cpu_threads)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                encoding="utf-8", errors="replace", text=True, bufsize=1, env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as error:
            raise OCRBackendError(f"Cannot launch OCR interpreter: {error}") from error
        self._output_thread = threading.Thread(target=self._drain_output, daemon=True)
        self._error_thread = threading.Thread(target=self._drain_errors, daemon=True)
        self._output_thread.start()
        self._error_thread.start()
        self._native_process = None
        try:
            ready = self._receive(startup_timeout)
            if ready.get("kind") != "ready":
                raise OCRBackendError("Invalid OCR startup response.")
            self.metadata = ready
            # Windows venv python.exe may be a redirector. Track its actual child
            # so resource accounting and timeout cleanup include the OCR process.
            import psutil
            self.worker_pid = ready.get("pid", self._process.pid)
            owned = [psutil.Process(self._process.pid)]
            owned.extend(owned[0].children(recursive=True))
            self._native_process = next((p for p in owned if p.pid == self.worker_pid), None)
            if self._native_process is None:
                raise OCRBackendError("OCR process is not owned by this worker.")
        except BaseException:
            self.close()
            raise

    def _drain_output(self):
        for line in self._process.stdout:
            if line.startswith(_PREFIX):
                try:
                    response = json.loads(line[len(_PREFIX):])
                    self._responses.put(response if isinstance(response, dict)
                                        else {"error": "Invalid OCR response object."})
                except ValueError:
                    self._responses.put({"error": "Invalid OCR JSON response."})
        self._responses.put({"error": "OCR worker exited."})

    def _drain_errors(self):
        for line in self._process.stderr:
            self._stderr.append(line[:8192].rstrip())

    def _receive(self, timeout):
        try:
            response = self._responses.get(timeout=timeout)
        except queue.Empty as error:
            raise OCRBackendError("OCR worker timed out.") from error
        if response.get("error"):
            detail = "\n".join(self._stderr)
            raise OCRBackendError(str(response["error"]) + ("\n" + detail if detail else ""))
        return response

    def read(self, plate_crop):
        import cv2
        if plate_crop is None or plate_crop.size == 0:
            return OCRReading()
        image = preprocess_paddle(plate_crop, self.preprocessing)
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise OCRBackendError("Cannot encode OCR crop.")
        with self._lock:
            if self._closed:
                raise OCRBackendError("OCR strategy is closed.")
            self._sequence += 1
            request = {"id": self._sequence, "image": base64.b64encode(encoded).decode("ascii")}
            try:
                self._process.stdin.write(json.dumps(request) + "\n")
                self._process.stdin.flush()
                result = self._receive(self.read_timeout)
                if result.get("id") != self._sequence:
                    raise OCRBackendError("OCR response does not match the current crop.")
                confidence = float(result["confidence"])
                if not isinstance(result["text"], str) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
                    raise OCRBackendError("Invalid OCR reading fields.")
                self.last_metrics = result.get("metrics", {})
                return OCRReading(result["text"], confidence,
                                  int(bool(result["text"].strip())))
            except (OSError, ValueError, TypeError, KeyError, OCRBackendError) as error:
                self.close()
                raise OCRBackendError(f"Paddle OCR failed: {error}") from error

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            process = self._process
            import psutil
            try:
                if process.poll() is None:
                    process.stdin.write('{"stop":true}\n')
                    process.stdin.flush()
                    process.wait(timeout=2)
                if self._native_process is not None:
                    self._native_process.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired, psutil.TimeoutExpired):
                children = []
                try:
                    children = psutil.Process(process.pid).children(recursive=True)
                except psutil.NoSuchProcess:
                    pass
                if self._native_process is not None:
                    children.append(self._native_process)
                for child in children:
                    try:
                        child.kill()
                    except psutil.NoSuchProcess:
                        pass
                if process.poll() is None:
                    process.kill()
                process.wait(timeout=5)
                psutil.wait_procs(children, timeout=5)
            for stream in (process.stdin, process.stdout, process.stderr):
                try:
                    stream.close()
                except OSError:
                    pass
            for thread in (self._output_thread, self._error_thread):
                thread.join(timeout=1)
