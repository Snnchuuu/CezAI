"""Prepare real analysis inside VideoWorker using existing pipeline and observers."""

from dataclasses import dataclass, field
import importlib.util
import math
import os
from pathlib import Path
from uuid import uuid4

import cv2
from sqlalchemy import text

from cezai.core.observers import DatabaseLoggingObserver, ViolationSubject
from cezai.core.pipeline import VideoPipeline
from cezai.ui.admin_service import AdminService
from cezai.ui.calibration import CalibrationData
from cezai.ui.physical_scale import ReferenceCalibration, video_stamp
from cezai.vision.auto_calibration import load_inference
from cezai.vision.detector import VehicleDetector
from cezai.vision.plate_reader import PlateReader
from cezai.vision.tracker import VehicleTracker
from cezai.vision.video_reader import VideoReader
from src.database.repository import SqlAlchemyViolationRepository, VideoRepository


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ModelResources:
    vehicle_weights: Path = PROJECT_ROOT / "models" / "yolov8n.pt"
    plate_weights: Path = PROJECT_ROOT / "models" / "plate_best.pt"
    ocr_directory: Path = field(default_factory=lambda: Path(
        os.environ.get("EASYOCR_MODULE_PATH", str(Path.home() / ".EasyOCR"))) / "model")

    def __post_init__(self):
        for name in ("vehicle_weights", "plate_weights", "ocr_directory"):
            object.__setattr__(self, name, Path(getattr(self, name)).expanduser().resolve())

    def check(self) -> None:
        missing = [f"Python modülü: {name}" for name in
                   ("ultralytics", "torch", "torchvision", "easyocr", "cv2", "numpy", "lap", "scipy")
                   if importlib.util.find_spec(name) is None]
        paths = [self.vehicle_weights, self.plate_weights,
                 self.ocr_directory / "craft_mlt_25k.pth", self.ocr_directory / "english_g2.pth"]
        for path in paths:
            if not Path(path).is_file() or Path(path).stat().st_size == 0:
                missing.append(str(path))
        if missing:
            raise ValueError("Gerçek analiz önkoşulları eksik (otomatik indirme yapılmaz): " + "; ".join(missing))


class EvidenceStore:
    """Root-relative DB paths; reconcile only snapshots written by this run."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root).resolve()
        self.pending = set()

    def resolve(self, stored_path: str) -> Path:
        path = (self.root / stored_path).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Kanıt dosyası izin verilen kayıt alanı dışında.")
        return path

    def __call__(self, event, frame_idx, video_time) -> str:
        if event.video_id is None or event.video_id <= 0 or event.evidence_frame is None:
            raise ValueError("Kanıt için gerçek video kimliği ve görüntü gerekiyor.")
        ok, encoded = cv2.imencode(".jpg", event.evidence_frame)
        if not ok or encoded.size == 0:
            raise OSError("Kanıt görüntüsü kodlanamadı.")
        stored = f"video_{event.video_id}/track_{event.track_id}_frame_{frame_idx}_{uuid4().hex}.jpg"
        path = self.resolve(stored)
        path.parent.mkdir(parents=True, exist_ok=True)
        created = False
        try:
            with path.open("xb") as stream:
                created = True
                self.pending.add(stored)
                content = encoded.tobytes()
                if stream.write(content) != len(content):
                    raise OSError("Kanıt görüntüsü tamamen yazılamadı.")
            if path.stat().st_size != len(content):
                raise OSError("Kanıt görüntüsü yazma doğrulaması başarısız.")
        except BaseException as error:
            if created:
                try:
                    path.unlink(missing_ok=True)
                    self.pending.discard(stored)
                except OSError as cleanup:
                    error.add_note(f"Yarım kanıt dosyası temizlenemedi: {cleanup}")
            raise
        return stored

    def reconcile(self, session_factory) -> None:
        """Keep referenced files even if commit succeeded but refresh later failed.

        If DB state cannot be read, keep the file and report the cleanup failure.
        A crash between file write/DB commit cannot be made atomic with SQLite.
        """
        if not self.pending:
            return
        session = session_factory()
        try:
            repo = SqlAlchemyViolationRepository(session)
            for stored in tuple(self.pending):
                if repo.get_by_evidence_path(stored) is None:
                    self.resolve(stored).unlink(missing_ok=True)
                self.pending.remove(stored)
        finally:
            session.close()


class AnalysisRun:
    """Lifecycle composition only; all detection/speed logic stays in pipeline."""

    def __init__(self, pipeline, auth, identity, evidence) -> None:
        self.pipeline, self.auth, self.identity, self.evidence = pipeline, auth, identity, evidence
        self.subject = pipeline.subject

    def run(self, *, should_stop):
        primary = None
        frames = None
        def stop():
            if should_stop():
                return True
            self.auth.validate_session(self.identity, "radar")
            return False
        try:
            frames = self.pipeline.run(should_stop=stop)
            yield from frames
        except BaseException as error:
            primary = error
            raise
        finally:
            cleanup_error = None
            if frames is not None:
                try:
                    frames.close()
                except BaseException as error:
                    cleanup_error = error
            try:
                if self.evidence is not None:
                    self.evidence.reconcile(self.auth.create_session)
            except BaseException as error:
                if cleanup_error is not None:
                    cleanup_error.add_note(f"Kanıt uzlaştırma da başarısız: {error!r}")
                else:
                    cleanup_error = error
            if cleanup_error is not None:
                if primary is None or isinstance(primary, GeneratorExit):
                    raise cleanup_error
                primary.add_note(f"Analiz temizleme hatası; kanıt durumu incelenmeli: {cleanup_error!r}")


class RealAnalysisService:
    def __init__(self, auth, *, evidence_root=None, resources=None,
                 reader_factory=VideoReader, tracker_factory=None, plate_reader_factory=None,
                 measurement_factory=None, backfill_late_plate: bool = False) -> None:
        self.auth = auth
        self.evidence_root = Path(evidence_root if evidence_root is not None else
                                  os.environ.get('CEZAI_EVIDENCE_ROOT', PROJECT_ROOT / 'evidence'))
        self.resources = resources if resources is not None else ModelResources()
        self.reader_factory = reader_factory
        self.tracker_factory = tracker_factory
        self.plate_reader_factory = plate_reader_factory
        self.measurement_factory = measurement_factory
        self.backfill_late_plate = backfill_late_plate

    def _authorize_write(self, session, identity):
        # Same write transaction as the record: role/revocation cannot race commit.
        session.execute(text("BEGIN IMMEDIATE"))
        self.auth.validate_in_session(session, identity, "radar")

    def prepare(self, identity, video_path: str, calibration: CalibrationData) -> AnalysisRun:
        """Called by VideoWorker's factory, never by the GUI event handler."""
        self.auth.validate_session(identity, "radar")
        path = Path(video_path).resolve()
        if not path.is_file():
            raise ValueError("Geçerli video dosyası seçilmedi.")
        if not isinstance(calibration, CalibrationData) or calibration.video_path != str(path):
            raise ValueError("Kalibrasyon seçilen video ile eşleşmiyor.")
        # Legacy CalibrationData contains explicit manual measurements only.
        preview = False
        if isinstance(calibration, ReferenceCalibration):
            if calibration.stamp != video_stamp(path) or calibration.status not in ("Tahmini", "Doğrulanmış"):
                raise ValueError("Video veya fiziksel ölçek geçersiz. Yeniden kalibre edin.")
            preview = calibration.status == "Tahmini"
        elif type(calibration) is not CalibrationData:
            raise ValueError("Bilinmeyen kalibrasyon kaynağı.")
        transformer = calibration.to_transformer()
        configuration = AdminService(self.auth).load_configuration(identity, require_saved=True)
        if not preview:
            self.resources.check()
        elif not self.tracker_factory and not self.resources.vehicle_weights.is_file():
            raise ValueError("Yerel araç modeli bulunamadı.")
        # Verify current metadata before persisting a new analysis attempt.
        reader = self.reader_factory(str(path))
        try:
            if ((reader.width, reader.height) != (calibration.frame_width, calibration.frame_height)
                    or not math.isfinite(reader.fps) or reader.fps <= 0):
                raise ValueError("Video boyutları/FPS kalibrasyonla uyumlu değil; yeniden kalibre edin.")
        except BaseException as error:
            try:
                reader.release()
            except BaseException as cleanup:
                error.add_note(f"Video önkontrol kapatma hatası: {cleanup!r}")
            raise
        else:
            reader.release()
        # Fresh model/tracker and OCR per run. Absolute existing paths prevent downloads.
        tracker = self.tracker_factory() if self.tracker_factory else VehicleTracker(
            trail_length=0, detector=load_inference(lambda device: VehicleDetector(str(self.resources.vehicle_weights), device=device)))
        options = configuration.pipeline_options()
        if self.measurement_factory is not None:
            options["measurement_factory"] = self.measurement_factory
        if preview:
            pipeline = VideoPipeline(
                str(path), video_id=None, preview_only=True, view_transformer=transformer,
                reader_factory=self.reader_factory, tracker_factory=lambda: tracker, **options)
            return AnalysisRun(pipeline, self.auth, identity, None)
        if self.plate_reader_factory:
            plates = self.plate_reader_factory()
        else:
            # Auto-select fast-plate-ocr when installed (~2-15 ms) and tighten sampling to
            # every frame so fast-approaching vehicles collect confirmation votes in time.
            plates = load_inference(lambda device: PlateReader(
                model_path=str(self.resources.plate_weights), device=device,
                ocr_model_directory=str(self.resources.ocr_directory), download_enabled=False,
                read_every_n_frames=1, small_plate_reads_per_track=2,
                departing_confirmation=True, ocr_backend="auto"))
        with self.auth.session_scope() as session:
            self._authorize_write(session, identity)
            video = VideoRepository(session).create_video(str(path), commit=False)
            video_id = video.id
            session.commit()
        subject = ViolationSubject()
        subject.attach(DatabaseLoggingObserver(self.auth.create_session,
                       lambda session: self._authorize_write(session, identity)))
        evidence = EvidenceStore(self.evidence_root)
        pipeline = VideoPipeline(
            str(path), video_id=video_id, view_transformer=transformer,
            subject=subject, evidence_writer=evidence, reader_factory=self.reader_factory,
            tracker_factory=lambda: tracker, plate_reader_factory=lambda: plates,
            annotate_frames=False, require_confirmed_plate=True,
            backfill_late_plate=self.backfill_late_plate, **options)
        return AnalysisRun(pipeline, self.auth, identity, evidence)
