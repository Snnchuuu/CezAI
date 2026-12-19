"""Content-addressed local calibration snapshots. No frames or track history."""
from dataclasses import asdict
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from time import time

from cezai.ui.physical_scale import GeometryPlane, PhysicalReference, ReferenceCalibration, ScaleSolution, video_stamp
from cezai.vision.auto_calibration import CalibrationSuggestion, DIAGONAL, MAX_WINDOWS, MAX_FRAMES

_lock = Lock()
VERSION = "2/normalized-1"


def digest(path, stop):
    value = hashlib.sha256()
    with open(path, "rb") as stream:
        while block := stream.read(1024*1024):
            if stop():
                raise InterruptedError
            value.update(block)
    return value.hexdigest()


def encode(data):
    return json.dumps(data, allow_nan=False, sort_keys=True, ensure_ascii=False).encode()


def solution(data):
    if not data:
        return None
    return ScaleSolution(**{k: tuple(v) if isinstance(v, list) else v for k,v in data.items()})


class CalibrationCache:
    def __init__(self, path, weights, reader, stop):
        self.path = path
        self.stamp = video_stamp(path)
        default_cache = (   #used to determine the default cache directory for storing calibration snapshots.
            Path(os.environ["LOCALAPPDATA"]) / "CezAI" / "calibration-cache"
            if os.environ.get("LOCALAPPDATA")
            else Path.home() / ".cache" / "CezAI" / "calibration-cache"
        )
        self.root = Path(os.getenv("CEZAI_CACHE_DIR") or default_cache)
        self.root.mkdir(parents=True, exist_ok=True)
        self.meta = dict(version=VERSION, sampling=[DIAGONAL, MAX_WINDOWS, MAX_FRAMES], video=digest(path, stop), model=digest(weights, stop),
                         width=reader.width, height=reader.height, fps=reader.fps, count=reader.frame_count)
        self.legacy = self.root/(self.meta["video"]+".json")
        self.file = self.root/(self.meta["video"]+"-v2.json")
        self.draft = None
        self.warning = ""
        with _lock:
            key = self.root/"local.key"
            if not key.exists():
                try:
                    fd = os.open(str(key), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                    with os.fdopen(fd, "wb") as stream:
                        stream.write(os.urandom(32))
                except FileExistsError:
                    pass
            self.key = key.read_bytes()
            if len(self.key) != 32:
                raise OSError("Yerel anahtar geçersiz.")
        self.user = self.ai = None
        self.created = time()

    def read(self):
        legacy = not self.file.exists() and self.legacy.exists()
        source = self.legacy if legacy else self.file
        if not source.is_file() or source.stat().st_size > 2000000:
            return False
        try:
            data = json.loads(source.read_bytes())
            if data.get("user"):
                self.warning = "Kayıtlı kullanıcı kalibrasyonu doğrulanamadı. Dosya korundu."
            tag = data.pop("signature")
            expected = dict(self.meta, version="1/combined-1") if legacy else self.meta
            if data["meta"] != expected or not hmac.compare_digest(
                    tag, hmac.digest(self.key, encode(data), "sha256").hex()):
                return False
            ai = data["ai"]
            ai["points"] = tuple(map(tuple, ai["points"]))
            ai["optimal"] = tuple(ai["optimal"])
            if ai["optimal"]:
                x,y,r,b = ai["optimal"]
                if not (0 <= x < r <= 1 and 0 <= y < b <= 1):
                    return False
            ai["scale_estimate"] = solution(ai["scale_estimate"])
            result = CalibrationSuggestion(**ai)
            args = (self.path, self.meta["width"], self.meta["height"])
            if result.points:
                from cezai.ui.calibration import CalibrationData
                CalibrationData(*args, result.points, 1., 1.)
                scale = result.scale_estimate
                if scale:
                    if scale.status not in ("Tahmini", "Çelişkili", "Belirlenemedi"):
                        return False
                    if any(m is not None and not 0 < m <= 100000 for m in (scale.width_m,scale.length_m)):
                        return False
                    if scale.status == "Tahmini":
                        ReferenceCalibration(*args, result.points, scale.width_m, scale.length_m,
                                             automatic=scale)
            raw = data["user"]
            if raw:
                raw["references"] = tuple(PhysicalReference(**r) for r in raw["references"])
                raw["automatic"] = solution(raw["automatic"])
                raw["bounds"] = tuple(raw["bounds"])
                matrix, inverse, status = (raw.pop(k) for k in ("matrix","inverse","status"))
                ref = ReferenceCalibration(*args, **raw)
                if (matrix != list(map(list, ref.matrix)) or inverse != list(map(list, ref.inverse))
                        or ref.status != status):
                    return False
                self.user = ref
            draft = data.get("draft")
            if draft:
                self.draft = GeometryPlane(tuple(map(tuple,draft["points"])), args[1], args[2],
                                           solution(draft["scale"]), tuple(draft["bounds"]))
            self.ai = result
            self.created = data["created"]
            self.warning = ""
            return not legacy
        except Exception:
            self.warning = "Önceki kayıt okunamadı. Dosya korundu."
            self.user = self.ai = None
            return False

    def save(self):
        if self.warning or not self.ai or video_stamp(self.path) != self.stamp:
            return
        ai = {k:v for k,v in asdict(self.ai).items() if k not in ("alternatives","rejected")}
        user = None
        if self.user:
            user = {k:v for k,v in asdict(self.user).items() if k in (
                "source_points","target_width_m","target_length_m","references","geometry_confidence",
                "manual_estimate","automatic","bounds","matrix","inverse")}
            user["status"] = self.user.status
        for item in (ai.get("scale_estimate"), user and user["automatic"]):
            if item and not math.isfinite(item["condition"]):
                item.pop("condition")
        draft = None
        if self.draft:
            scale = asdict(self.draft.solution)
            scale.pop("condition")
            draft = dict(points=self.draft.source_points, bounds=self.draft.bounds, scale=scale)
        data = dict(meta=self.meta, ai=ai, draft=draft, user=user, created=self.created, updated=time())
        data["signature"] = hmac.digest(self.key, encode(data), "sha256").hex()
        with _lock:
            with NamedTemporaryFile(dir=self.root, delete=False) as stream:
                temp = Path(stream.name)
                stream.write(encode(data))
            try:
                os.replace(temp, self.file)
            finally:
                temp.unlink(missing_ok=True)
