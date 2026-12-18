"""CezAI Plaka Okuma (Plate Reader) modülü.

Akış:
    1. VehicleDetector'ın bulduğu araç kutusu kareden kırpılır.
    2. Kendi eğittiğimiz YOLOv8 plaka modeli (models/plate_best.pt) bu kırpıntıda plakayı bulur.
    3. Plaka kırpıntısı ön işlemden geçirilir ve EasyOCR ile metni okunur.
    4. Okunan metin temizlenir, OCR'ın sık karıştırdığı karakterler düzeltilir
       ve Türk plaka formatına (örn: 06 ABC 123) uygunluğu Regex ile kontrol edilir.
    5. Okunamayan veya formata uymayan plakalar "Okunamadı" olarak işaretlenir.

Bu modül `PlateReader` sınıfını ve `PlateResult` veri sınıfını sağlar.

Video akışında her karede okumak yavaş ve gürültülüdür. `update()` bir aracı
(track_id) birkaç karede bir okur, geçerli okumaları saklar ve en çok tekrar eden
plakayı (çoğunluk oyu) döndürür.

Veritabanına "Okunamadı" yazılmaz, None yazılır; böylece aynı aracın plakası
sonradan okunursa kayda eklenebilir. "Okunamadı" sadece ekranda/raporda gösterilir
(`PlateReader.label(plaka)`).
`normalize_plate` ve `is_valid_turkish_plate` saf fonksiyonlardır; model veya
EasyOCR kurulu olmadan da test edilebilirler (bkz. tests/test_plate_reader.py).

Kullanım:
    reader = PlateReader("models/plate_best.pt")
    for detection in detector.detect(frame):
        result = reader.read(frame, detection.bbox)
        print(result.text)   # "06 ABC 123" veya "Okunamadı"
"""

import re
from collections import Counter
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from cezai.core.exceptions import CezAIException
from cezai.vision.plate_schedule import PlateReadSchedule


class PlateReadError(CezAIException):
    """Plaka modeli veya OCR yüklenemediğinde/kullanılamadığında fırlatılır."""

# Plaka okunamadığında dönen sabit metin (arayüz ve veritabanı bu değeri kontrol eder)
UNREADABLE = "Okunamadı"

# --- Türk plaka formatı ---------------------------------------------------------
# İl kodu 01-81 arasıdır. Ardından üç düzenden biri gelir:
#   1 harf + 4 veya 5 rakam   -> 34 A 1234,  06 A 12345
#   2 harf + 3 veya 4 rakam   -> 35 AB 123,  35 AB 1234
#   3 harf + 2 veya 3 rakam   -> 06 ABC 12,  06 ABC 123
# Plakalarda Türkçe'ye özgü harfler (Ç, Ğ, İ, Ö, Ş, Ü) ile Q, W, X kullanılmaz.
_PLATE_LETTERS = "ABCDEFGHIJKLMNOPRSTUVYZ"
_PLATE_REGEX = re.compile(
    rf"^(0[1-9]|[1-7][0-9]|8[01])"                 # il kodu: 01-09, 10-79, 80-81
    rf"([{_PLATE_LETTERS}]\d{{4,5}}"               # 1 harf + 4-5 rakam
    rf"|[{_PLATE_LETTERS}]{{2}}\d{{3,4}}"          # 2 harf + 3-4 rakam
    rf"|[{_PLATE_LETTERS}]{{3}}\d{{2,3}})$"        # 3 harf + 2-3 rakam
)

# --- OCR karakter düzeltme tabloları --------------------------------------------
# OCR birbirine benzeyen karakterleri sık karıştırır (O ile 0, B ile 8 gibi).
# Plakada bir pozisyonun rakam mı harf mi olması gerektiğini bildiğimiz için
# yanlış okunan karakteri o pozisyona göre düzeltebiliriz.
_TO_DIGIT = {"O": "0", "D": "0", "Q": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "G": "6", "B": "8", "T": "7"}
_TO_LETTER = {"0": "O", "1": "I", "2": "Z", "5": "S", "6": "G", "8": "B", "7": "T", "4": "A"}


@dataclass
class PlateResult:
    """Tek bir plaka okumasının sonucu."""
    text: str                                            # "06 ABC 123" biçiminde plaka ya da "Okunamadı"
    is_valid: bool                                       # Metin Türk plaka formatına uyuyorsa True
    confidence: float                                    # OCR güven skoru (0.0 - 1.0)
    bbox: Optional[Tuple[int, int, int, int]] = None     # Plakanın TÜM KAREDEKİ kutusu [x1, y1, x2, y2]
    raw_text: str = ""                                   # OCR'ın temizlenmeden önceki ham çıktısı (hata ayıklama için)


def is_valid_turkish_plate(plate: str) -> bool:
    """Plaka (boşluklu da olabilir) Türk plaka formatına uyuyorsa True döner."""
    return bool(_PLATE_REGEX.match(plate.replace(" ", "").upper()))


def _format_plate(compact: str) -> str:
    """Bitişik plakayı okunabilir hale getirir: '06ABC123' -> '06 ABC 123'"""
    match = re.match(r"^(\d{2})([A-Z]+)(\d+)$", compact)
    return f"{match.group(1)} {match.group(2)} {match.group(3)}" if match else compact


def _plate_candidates(text: str) -> list[Tuple[int, str]]:
    """Return supported repairs without inventing a province from letters."""
    if len(text) < 5 or len(text) > 8:
        return []

    # FIX-PLATE-03: text consistency cannot prove country; keep literal province
    # digits. O/D -> 0 needs a native second digit and a native letter boundary.
    if not text[:2].isdigit() and not (
            text[0] in "OD" and text[1] in "123456789" and text[2] in _PLATE_LETTERS):
        return []
    # A trailing letter may be a foreign suffix, not a misread final digit.
    if not text[-1].isdigit():
        return []

    candidates = []
    for letter_count in (1, 2, 3):
        number_count = len(text) - 2 - letter_count
        if number_count < 2:
            continue

        # Her pozisyonun ne olması gerektiğini gösteren şablon. Örn. 3 harf, 3 rakam: "DDLLLDDD"
        layout = "D" * 2 + "L" * letter_count + "D" * number_count

        fixed_chars = []
        changes = 0
        ok = True
        for char, kind in zip(text, layout):
            if kind == "D" and not char.isdigit():
                char_fixed = _TO_DIGIT.get(char)      # rakam olmalı ama harf okunmuş
            elif kind == "L" and not char.isalpha():
                char_fixed = _TO_LETTER.get(char)     # harf olmalı ama rakam okunmuş
            else:
                char_fixed = char                     # zaten doğru türde
            if char_fixed is None:                    # düzeltilemeyen karakter, bu ihtimal geçersiz
                ok = False
                break
            changes += char_fixed != char
            fixed_chars.append(char_fixed)

        candidate = "".join(fixed_chars)
        if ok and is_valid_turkish_plate(candidate):
            candidates.append((changes, candidate))

    return candidates


def _best_candidate(text: str) -> Optional[Tuple[int, str]]:
    candidates = _plate_candidates(text)
    if not candidates:
        return None
    cost = min(changes for changes, _ in candidates)
    best = {plate for changes, plate in candidates if changes == cost}
    return (cost, best.pop()) if len(best) == 1 else None


def normalize_plate(raw_text: str) -> Optional[str]:
    """Ham OCR metnini temizler ve karıştırılan karakterleri düzeltir.

    Plakadaki harf grubunun kaç harf olduğunu (1, 2 veya 3) önceden bilemeyiz.
    Bu yüzden üç ihtimal de denenir. Her ihtimalde rakam olması gereken yerlere
    harf->rakam (O->0, S->5 ...), harf olması gereken yerlere rakam->harf
    (0->O, 8->B ...) düzeltmesi uygulanır. Formata uyan adaylardan EN AZ
    düzeltme gerektiren seçilir; çünkü OCR'ın çoğunlukla doğru okuduğunu varsayarız.

    Returns:
        Optional[str]: "06 ABC 123" biçiminde plaka; geçerli plaka çıkarılamazsa None.
    """
    # Harf ve rakam dışındaki her şeyi at (boşluk, tire, nokta, OCR gürültüsü)
    text = re.sub(r"[^A-Z0-9]", "", raw_text.upper())

    # Plakanın solundaki mavi şeritteki "TR" yazısı da okunmuş olabilir, onu at
    if text.startswith("TR") and len(text) > 7:
        text = text[2:]

    # En kısa Türk plakası 6, en uzunu 8 karakterdir. 5'i tolerans olarak bırakıyoruz
    # ama zaten regex'ten geçmeyecektir; bu kontrol sadece boşuna uğraşmamak için.
    if len(text) < 5 or len(text) > 8:
        return None

    candidates = _plate_candidates(text)

    # Plakanın solundaki mavi TR şeridi bazen fazladan bir karakter olarak okunur:
    # "38 PD 369" -> "738PD369" -> "73 BPD 369" (geçerli görünen ama YANLIŞ plaka).
    # Bu yüzden ilk karakter atılmış hali de denenir; atmanın bedeli 1 düzeltme sayılır.
    # Retain the existing numeric/TR-strip ambiguity guard, but do not discard
    # arbitrary foreign city letters merely to find a Turkish-looking substring.
    if len(text) >= 7 and (text[0].isdigit() or text[0] == "T"):
        candidates.extend((cost + 1, plate) for cost, plate in _plate_candidates(text[1:]))
    if not candidates:
        return None
    minimum = min(cost for cost, _ in candidates)
    best = {plate for cost, plate in candidates if cost == minimum}
    return _format_plate(best.pop()) if len(best) == 1 else None


class PlateReader:
    """YOLO plaka tespiti ve seçilebilir OCR; varsayılan motor EasyOCR'dır."""

    def __init__(
        self,
        model_path: str = "models/plate_best.pt",  # Colab'da eğitilen plaka modeli
        confidence_threshold: float = 0.40,        # Bu değerin altındaki plaka kutuları yok sayılır
        min_ocr_confidence: float = 0.30,          # OCR güveni bunun altındaysa sonuç "Okunamadı" olur
        device: Optional[str] = None,              # 'cpu' veya 'cuda'. None ise otomatik seçilir
        read_every_n_frames: int = 5,              # update(): OCR için en kısa kare aralığı
        max_reads_per_track: int = 8,              # Temel OCR kotası; belirgin büyümede en çok 2 ek okuma
        min_votes: int = 2,                        # update(): aynı plaka kaç kez okununca kesinleşsin
        ocr_model_directory: Optional[str] = None,
        download_enabled: bool = False,
        smart_scheduling: bool = True,
        small_plate_reads_per_track: int = 0,
        departing_confirmation: bool = False,
        ocr_backend: str = "easyocr",
        fast_ocr_model: str = "cct-s-v1-global-model",
    ):
        if (isinstance(small_plate_reads_per_track, bool)
                or not isinstance(small_plate_reads_per_track, int)
                or not 0 <= small_plate_reads_per_track <= 2):
            raise ValueError("small_plate_reads_per_track must be 0, 1 or 2.")
        if not isinstance(departing_confirmation, bool):
            raise ValueError("departing_confirmation must be a boolean.")
        # Ağır kütüphaneler burada içe aktarılır. Böylece yukarıdaki saf fonksiyonlar
        # (normalize_plate, is_valid_turkish_plate) bu kütüphaneler olmadan da test edilebilir.
        try:
            import torch
            from ultralytics import YOLO
        except ImportError as error:
            raise PlateReadError(f"PlateReader için eksik kütüphane: {error}") from error

        # Ekran kartı (CUDA) varsa onu, yoksa işlemciyi kullan
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        try:
            self.model = YOLO(model_path)
        except Exception as error:
            raise PlateReadError(f"Plaka modeli '{model_path}' yüklenemedi: {error}") from error
        self.model.to(self.device)
        self._use_half = str(self.device).startswith("cuda")    # Use FP16 on CUDA for faster inference if the device is CUDA to speed up inference on CUDA devices. Meant for NVIDIA GPUs that support half-precision floating point operations. This can significantly reduce memory usage and increase inference speed, especially for large models or high-resolution inputs. (Sinanın pcde denemek için)

        self.confidence_threshold = confidence_threshold
        self.min_ocr_confidence = min_ocr_confidence
        self.read_every_n_frames = read_every_n_frames
        self.max_reads_per_track = max_reads_per_track
        self.min_votes = min_votes
        self.smart_scheduling = smart_scheduling
        self._schedules: dict[int, PlateReadSchedule] = {}
        self.small_plate_reads_per_track = small_plate_reads_per_track
        self.departing_confirmation = departing_confirmation

        # track_id -> okunan geçerli plakalar ve sayıları (çoğunluk oyu için)
        self._votes: dict[int, Counter] = {}
        self._attempts: dict[int, int] = {}      # track_id -> kaç kez okuma denendi
        self._last_frame: dict[int, int] = {}    # track_id -> en son hangi karede okundu

        # OCR backend selection: "auto" prefers the lightweight plate-specific ONNX model
        # (fast-plate-ocr) and falls back to EasyOCR if unavailable.
        self.ocr_backend = ocr_backend
        if ocr_backend not in ("easyocr", "fast_plate_ocr", "auto"):
            raise ValueError("ocr_backend must be 'easyocr', 'fast_plate_ocr', or 'auto'.")

        loaded_fast = False
        if ocr_backend in ("fast_plate_ocr", "auto"):
            try:
                from fast_plate_ocr import LicensePlateRecognizer
                self.ocr = LicensePlateRecognizer(fast_ocr_model)
                self.ocr_backend = "fast_plate_ocr"
                loaded_fast = True
            except Exception as error:
                if ocr_backend == "fast_plate_ocr":
                    raise PlateReadError(f"fast-plate-ocr başlatılamadı: {error}") from error

        if not loaded_fast:
            try:
                import easyocr
                self.ocr = easyocr.Reader(
                    ["en"], gpu=self.device.startswith("cuda"),
                    model_storage_directory=ocr_model_directory, download_enabled=download_enabled)
                self.ocr_backend = "easyocr"
            except (ImportError, RuntimeError, OSError) as error:
                raise PlateReadError(f"OCR başlatılamadı: {error}") from error

    def detect_plate(self, vehicle_crop: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """Araç kırpıntısı içindeki en güvenilir plaka kutusunu bulur.

        Returns:
            Plaka kutusu [x1, y1, x2, y2] (ARAÇ KIRPINTISINA göre koordinatlar) ya da None.
        """
        if vehicle_crop is None or vehicle_crop.size == 0:
            return None

        results = self.model.predict(
            source=vehicle_crop,
            conf=self.confidence_threshold,
            device=self.device,
            verbose=False,
        )
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return None

        # Bir araçta tek plaka olur; birden fazla kutu bulunduysa en emin olunanı seç
        boxes = results[0].boxes
        best_index = int(boxes.conf.argmax())
        best_box = boxes.xyxy[best_index]   # Get the coordinates of the best bounding box (the one with the highest confidence score) from the detected boxes. The 'boxes.xyxy' attribute contains the bounding box coordinates in the format [x1, y1, x2, y2], and 'boxes.conf' contains the corresponding confidence scores for each detected box. By using 'argmax()', we find the index of the box with the highest confidence score, which is then used to retrieve the coordinates of that box. This ensures that we return the most reliable detection for the license plate within the vehicle crop.
        coords = best_box.cpu().tolist() if hasattr(best_box, "cpu") else best_box.tolist() # Transfer the coordinates of the best bounding box to the CPU and convert them to a list. This is necessary because the coordinates may be stored as a tensor on the GPU, and we need to move them to the CPU for further processing. The 'hasattr(best_box, "cpu")' check ensures that we only attempt to transfer the tensor if it has a 'cpu' method (i.e., if it's a tensor). If it's already on the CPU or not a tensor, we simply convert it to a list directly. This step prepares the coordinates for use in subsequent operations, such as cropping the license plate from the vehicle image.
        return int(coords[0]), int(coords[1]), int(coords[2]), int(coords[3])

    @staticmethod
    def _pad_plate_box(
        x1: int, y1: int, x2: int, y2: int, crop_w: int, crop_h: int
    ) -> Tuple[int, int, int, int]:
        """Add small margin around plate box so edge characters are not clipped."""
        w = max(0, x2 - x1)
        h = max(0, y2 - y1)
        pad_x = max(2, int(round(w * 0.08)))
        pad_y = max(2, int(round(h * 0.10)))
        return (
            max(0, x1 - pad_x),
            max(0, y1 - pad_y),
            min(crop_w, x2 + pad_x),
            min(crop_h, y2 + pad_y),
        )

    _clahe = None

    @classmethod
    def _preprocess(cls, plate_crop: np.ndarray) -> np.ndarray:
        """Plaka görüntüsünü OCR'a hazırlar: gri tonlama + büyütme + kontrast artırma."""
        import cv2
        gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY) if plate_crop.ndim == 3 else plate_crop
        if gray.shape[0] < 60:
            scale = 60 / max(gray.shape[0], 1)
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        if cls._clahe is None:
            cls._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return cls._clahe.apply(gray)

    def read_text(self, plate_crop: np.ndarray) -> PlateResult:
        """Kırpılmış bir plaka görüntüsündeki metni okur."""
        if plate_crop is None or plate_crop.size == 0:
            return PlateResult(text=UNREADABLE, is_valid=False, confidence=0.0)

        if getattr(self, "ocr_backend", "easyocr") == "fast_plate_ocr":
            # fast-plate-ocr takes the raw color plate crop directly; strip '_' padding
            # and average per-character probabilities as the overall OCR confidence.
            preds = self.ocr.run(plate_crop, return_confidence=True)
            if not preds:
                return PlateResult(text=UNREADABLE, is_valid=False, confidence=0.0)
            pred = preds[0]
            raw_text = str(pred.plate).replace("_", "").strip()
            char_probs = getattr(pred, "char_probs", None)
            confidence = float(np.mean(char_probs)) if char_probs is not None and len(char_probs) > 0 else 0.0
        else:
            items = self.ocr.readtext(self._preprocess(plate_crop),
                                      allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", detail=1)
            if not items:
                return PlateResult(text=UNREADABLE, is_valid=False, confidence=0.0)
            items.sort(key=lambda item: item[0][0][0])
            raw_text = "".join(text for _, text, _ in items)
            confidence = float(np.mean([score for _, _, score in items]))

        plate = normalize_plate(raw_text)
        if (plate is None or not np.isfinite(confidence) or not 0 <= confidence <= 1
                or confidence < self.min_ocr_confidence):
            # Formata uymuyor veya OCR emin değil: yanlış plakaya ceza yazmamak için "Okunamadı"
            return PlateResult(text=UNREADABLE, is_valid=False, confidence=confidence, raw_text=raw_text)
        return PlateResult(text=plate, is_valid=True, confidence=confidence, raw_text=raw_text)

    def read(self, frame: np.ndarray, vehicle_bbox: Tuple[int, int, int, int]) -> PlateResult:
        """Tam akış: karedeki araç kutusu -> plaka kutusu -> plaka metni.

        Args:
            frame (np.ndarray): Videodan gelen tam kare.
            vehicle_bbox (Tuple[int, int, int, int]): Araç kutusu [x1, y1, x2, y2]; örn. Detection.bbox.

        Returns:
            PlateResult: Plaka metni (veya "Okunamadı") ve plakanın TÜM KAREDEKİ kutusu.
        """
        vehicle_crop, vx1, vy1 = self._vehicle_crop(frame, vehicle_bbox)
        if vehicle_crop.size == 0:
            return PlateResult(text=UNREADABLE, is_valid=False, confidence=0.0)

        plate_box = self.detect_plate(vehicle_crop)
        if plate_box is None:
            return PlateResult(text=UNREADABLE, is_valid=False, confidence=0.0)

        px1, py1, px2, py2 = plate_box
        crop_h, crop_w = vehicle_crop.shape[:2]
        ox1, oy1, ox2, oy2 = self._pad_plate_box(px1, py1, px2, py2, crop_w, crop_h)
        result = self.read_text(vehicle_crop[oy1:oy2, ox1:ox2])
        result.bbox = (vx1 + px1, vy1 + py1, vx1 + px2, vy1 + py2)
        return result

    def _vehicle_crop(self, frame, vehicle_bbox):
        """Share identical clipped coordinates between direct and scheduled reads."""
        height, width = frame.shape[:2]
        vx1, vy1, vx2, vy2 = map(int, vehicle_bbox)   # tracker float verebilir, dilimleme için int şart
        vx1, vy1 = max(0, vx1), max(0, vy1)
        vx2, vy2 = min(width, vx2), min(height, vy2)
        if getattr(self, "ocr_backend", "easyocr") == "fast_plate_ocr":
            # Steep overhead camera angles can cause vehicle boxes to clip the lower bumper
            # plate, so add a 6% bottom margin before running plate detection.
            pad_b = max(4, int(round((vy2 - vy1) * 0.06)))
            vy2 = min(height, vy2 + pad_b)
        if vx2 <= vx1 or vy2 <= vy1:                  # kutu tamamen kare dışında
            return frame[0:0, 0:0], vx1, vy1
        return frame[vy1:vy2, vx1:vx2], vx1, vy1

    def _scheduled_update(self, track_id, frame, vehicle_bbox, frame_idx):
        # FIX-PLATE-01: missing/tiny detections spend probes, not OCR attempts.
        if self.is_confirmed(track_id):
            return self.get_plate(track_id)
        schedule = self._schedules.setdefault(track_id, PlateReadSchedule())
        crop, _, _ = self._vehicle_crop(frame, vehicle_bbox)
        interval = max(1, self.read_every_n_frames)
        pending = bool(self.get_plate(track_id))
        if crop.size == 0 or not schedule.probe_due(
                frame_idx, crop.shape[0] * crop.shape[1], interval, self.max_reads_per_track,
                early_departing=getattr(self, "departing_confirmation", False),
                pending_confirmation=pending):
            return self.get_plate(track_id)
        box = self.detect_plate(crop)
        schedule.last_detection_found = box is not None
        if box is None:
            return self.get_plate(track_id)
        x1, y1, x2, y2 = box
        # Clamp detector boxes too; negative numpy indices would wrap the crop.
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(crop.shape[1], x2), min(crop.shape[0], y2)
        if not schedule.ocr_due(frame_idx, x2 - x1, y2 - y1, interval, self.max_reads_per_track,
                small_budget=getattr(self, "small_plate_reads_per_track", 0),
                early_confirmation=schedule.last_probe_early and pending):
            return self.get_plate(track_id)
        self._attempts[track_id] = schedule.reads
        self._last_frame[track_id] = frame_idx
        ox1, oy1, ox2, oy2 = self._pad_plate_box(x1, y1, x2, y2, crop.shape[1], crop.shape[0])
        result = self.read_text(crop[oy1:oy2, ox1:ox2])
        if result.is_valid:
            # Close-up (>=10 px) high-confidence (>=0.92) fast-plate-ocr reads receive full
            # confirmation weight so they break 1-1 ties against noisier distant reads;
            # lower-confidence reads still require independent majority votes.
            vote_weight = (
                self.min_votes
                if getattr(self, "ocr_backend", "easyocr") == "fast_plate_ocr"
                and (y2 - y1) >= 10
                and result.confidence >= 0.92
                else 1
            )
            self._votes.setdefault(track_id, Counter())[result.text] += vote_weight
        return self.get_plate(track_id)

    def read_many(self, frame: np.ndarray, vehicle_bboxes: List[Tuple[int, int, int, int]]) -> List[PlateResult]:
        """Aynı karedeki birden fazla aracın plakasını okur."""
        return [self.read(frame, bbox) for bbox in vehicle_bboxes]

    # --- Video akışı: araç (track_id) başına çoğunluk oyu ------------------------
    def update(
        self,
        track_id: int,
        frame: np.ndarray,
        vehicle_bbox: Tuple[int, int, int, int],
        frame_idx: int,
    ) -> Optional[str]:
        """Bir aracın plakasını birkaç karede bir okur ve şu anki en olası plakayı döndürür.

        Akıllı zamanlama küçük plakalar için OCR hakkını korur; tespit bütçesi
        ayrıdır. OCR en fazla `max_reads_per_track` kez ve ancak belirgin kalite
        artışında iki ek kez denenir. `smart_scheduling=False` eski zamanlamayı
        korur. Aynı plaka `min_votes` kez okununca tekrar okuma durur.

        Returns:
            Optional[str]: En çok okunan geçerli plaka; henüz okunamadıysa None
            (ViolationEvent.license_plate'e doğrudan verilebilir).
        """
        if getattr(self, "smart_scheduling", False):
            return self._scheduled_update(track_id, frame, vehicle_bbox, frame_idx)
        attempts = self._attempts.get(track_id, 0)
        last = self._last_frame.get(track_id)
        should_read = (
            attempts < self.max_reads_per_track
            and (last is None or frame_idx > last and frame_idx - last >= self.read_every_n_frames)
            and not self.is_confirmed(track_id)
        )
        if should_read:
            self._attempts[track_id] = attempts + 1
            self._last_frame[track_id] = frame_idx
            result = self.read(frame, vehicle_bbox)
            if result.is_valid:
                self._votes.setdefault(track_id, Counter())[result.text] += 1
        return self.get_plate(track_id)

    def get_plate(self, track_id: int) -> Optional[str]:
        """Araç için en çok okunan geçerli plaka, yoksa None."""
        votes = self._votes.get(track_id)
        return votes.most_common(1)[0][0] if votes else None

    def is_confirmed(self, track_id: int) -> bool:
        """Aynı plaka en az `min_votes` kez okunduysa True."""
        votes = self._votes.get(track_id)
        return bool(votes) and votes.most_common(1)[0][1] >= self.min_votes

    def clear_track(self, track_id: int) -> None:
        """Ekrandan çıkan aracın verilerini siler."""
        self._votes.pop(track_id, None)
        self._attempts.pop(track_id, None)
        self._last_frame.pop(track_id, None)
        getattr(self, "_schedules", {}).pop(track_id, None)

    def reset(self) -> None:
        """Yeni videoya geçerken tüm araç verilerini temizler."""
        self._votes.clear()
        self._attempts.clear()
        self._last_frame.clear()
        getattr(self, "_schedules", {}).clear()

    @staticmethod
    def label(plate: Optional[str]) -> str:
        """Ekranda/raporda gösterilecek metin: plaka ya da "Okunamadı"."""
        return plate if plate else UNREADABLE
