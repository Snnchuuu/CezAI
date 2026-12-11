"""Private, standalone CPU Paddle worker. Does not import the application package."""

import argparse
import base64
import contextlib
import json
import os
import sys
import time

PREFIX = "CEZAI_OCR:"


def emit(payload):
    sys.stdout.write(PREFIX + json.dumps(payload) + "\n")
    sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-directory", required=True)
    parser.add_argument("--cpu-threads", type=int, required=True)
    args = parser.parse_args()
    try:
        with contextlib.redirect_stdout(sys.stderr):
            import cv2
            import numpy as np
            import paddle
            import paddleocr
            from paddleocr import TextRecognition
            if paddle.is_compiled_with_cuda():
                raise RuntimeError("A CPU-only Paddle installation is required for this worker.")
            cv2.setNumThreads(2)
            start = time.perf_counter()
            model = TextRecognition(model_name="latin_PP-OCRv5_mobile_rec",
                model_dir=args.model_directory, device="cpu", enable_mkldnn=True,
                cpu_threads=args.cpu_threads, enable_hpi=False)
            next(iter(model.predict(np.full((48, 200, 3), 255, np.uint8), batch_size=1)))
        emit({"kind": "ready", "paddle": paddle.__version__, "paddleocr": paddleocr.__version__,
              "device": "cpu", "oneDNN": True, "cpu_threads": args.cpu_threads,
              "pid": os.getpid(), "python_prefix": sys.prefix,
              "torch_loaded": "torch" in sys.modules,
              "model_initialization_seconds": time.perf_counter() - start})
        for line in sys.stdin:
            request = json.loads(line)
            if request.get("stop"):
                return
            start, cpu = time.perf_counter(), time.process_time()
            encoded = np.frombuffer(base64.b64decode(request["image"], validate=True), np.uint8)
            image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("Invalid crop image.")
            with contextlib.redirect_stdout(sys.stderr):
                result = next(iter(model.predict(image, batch_size=1)))
            emit({"kind": "reading", "id": request["id"], "text": result["rec_text"],
                  "confidence": float(result["rec_score"]),
                  "metrics": {"seconds": time.perf_counter() - start,
                              "cpu_seconds": time.process_time() - cpu}})
    except Exception as error:
        emit({"error": f"{type(error).__name__}: {error}"})
        raise SystemExit(1)


if __name__ == "__main__":
    main()
