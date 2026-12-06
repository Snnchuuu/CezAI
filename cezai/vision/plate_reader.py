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


def _best_candidate(text: str) -> Optional[Tuple[int, str]]:
    """Metin için formata uyan, en az düzeltme gerektiren adayı döndürür:
    (düzeltme sayısı, bitişik plaka) ya da None."""
    if len(text) < 5 or len(text) > 8:
        return None

    best: Optional[Tuple[int, str]] = None   # (düzeltme sayısı, aday plaka)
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
            if best is None or changes < best[0]:
                best = (changes, candidate)

    return best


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

    best = _best_candidate(text)

    # Plakanın solundaki mavi TR şeridi bazen fazladan bir karakter olarak okunur:
    # "38 PD 369" -> "738PD369" -> "73 BPD 369" (geçerli görünen ama YANLIŞ plaka).
    # Bu yüzden ilk karakter atılmış hali de denenir; atmanın bedeli 1 düzeltme sayılır.
    if len(text) >= 7:
        dropped = _best_candidate(text[1:])
        if dropped is not None:
            dropped = (dropped[0] + 1, dropped[1])
            if best is None or dropped[0] < best[0]:
                best = dropped
            elif dropped[0] == best[0] and dropped[1] != best[1]:
                # İki farklı plaka eşit derecede olası: yanlış araca ceza yazmamak için okuma
                return None

    return _format_plate(best[1]) if best else None


class PlateReader:
    """YOLOv8 (plaka tespiti) + EasyOCR (metin okuma) ile araç plakalarını okur."""

    def __init__(
        self,
        model_path: str = "models/plate_best.pt",  # Colab'da eğitilen plaka modeli
        confidence_threshold: float = 0.40,        # Bu değerin altındaki plaka kutuları yok sayılır
        min_ocr_confidence: float = 0.30,          # OCR güveni bunun altındaysa sonuç "Okunamadı" olur
        device: Optional[str] = None,              # 'cpu' veya 'cuda'. None ise otomatik seçilir
        read_every_n_frames: int = 5,              # update(): aynı araç kaç karede bir okunsun
        max_reads_per_track: int = 8,              # update(): bir araç en fazla kaç kez okunsun
        min_votes: int = 2,                        # update(): aynı plaka kaç kez okununca kesinleşsin
    ):
        # Ağır kütüphaneler burada içe aktarılır. Böylece yukarıdaki saf fonksiyonlar
        # (normalize_plate, is_valid_turkish_plate) bu kütüphaneler olmadan da test edilebilir.
        try:
            import easyocr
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

        self.confidence_threshold = confidence_threshold
        self.min_ocr_confidence = min_ocr_confidence
        self.read_every_n_frames = read_every_n_frames
        self.max_reads_per_track = max_reads_per_track
        self.min_votes = min_votes

        # track_id -> okunan geçerli plakalar ve sayıları (çoğunluk oyu için)
        self._votes: dict[int, Counter] = {}
        self._attempts: dict[int, int] = {}      # track_id -> kaç kez okuma denendi
        self._last_frame: dict[int, int] = {}    # track_id -> en son hangi karede okundu

        # EasyOCR okuyucusu bir kez oluşturulur; her karede yeniden oluşturmak çok yavaş olur.
        # Türk plakalarında sadece Latin harfleri ve rakamlar olduğu için "en" yeterli.
        self.ocr = easyocr.Reader(["en"], gpu=self.device.startswith("cuda"))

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
        x1, y1, x2, y2 = map(int, boxes.xyxy[best_index].tolist())
        return x1, y1, x2, y2

    @staticmethod
    def _preprocess(plate_crop: np.ndarray) -> np.ndarray:
        """Plaka görüntüsünü OCR'a hazırlar: gri tonlama + büyütme + kontrast artırma."""
        import cv2

        # Renk bilgisi OCR'a katkı sağlamaz, gri tonlamaya çevir
        gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY) if plate_crop.ndim == 3 else plate_crop

        # Videodaki plakalar genelde çok küçüktür; 60 pikselden kısa ise büyüt
        height = gray.shape[0]
        if height < 60:
            scale = 60 / max(height, 1)
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        # CLAHE: bölgesel kontrast artırma. Gölgeli veya parlayan plakalarda harfleri belirginleştirir
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(gray)

    def read_text(self, plate_crop: np.ndarray) -> PlateResult:
        """Kırpılmış bir plaka görüntüsündeki metni okur."""
        if plate_crop is None or plate_crop.size == 0:
            return PlateResult(text=UNREADABLE, is_valid=False, confidence=0.0)

        processed = self._preprocess(plate_crop)

        # allowlist: OCR'ın sadece büyük harf ve rakam üretmesini sağlar (küçük harf, sembol vb. çıkmaz)
        ocr_results = self.ocr.readtext(
            processed,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
            detail=1,   # kutu, metin ve güven skorunu birlikte döndür
        )
        if not ocr_results:
            return PlateResult(text=UNREADABLE, is_valid=False, confidence=0.0)

        # EasyOCR plakayı parça parça okuyabilir ("06" ve "ABC 123" gibi).
        # Parçaları soldan sağa sıralayıp birleştiriyoruz.
        ocr_results.sort(key=lambda item: item[0][0][0])   # item[0][0][0] = parçanın sol üst x'i
        raw_text = "".join(text for _, text, _ in ocr_results)
        confidence = float(np.mean([conf for _, _, conf in ocr_results]))

        plate = normalize_plate(raw_text)
        if plate is None or confidence < self.min_ocr_confidence:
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
        # Kutu kare sınırlarının dışına taşıyorsa kırp; yoksa numpy dilimleme hatalı sonuç verir
        height, width = frame.shape[:2]
        vx1, vy1, vx2, vy2 = map(int, vehicle_bbox)   # tracker float verebilir, dilimleme için int şart
        vx1, vy1 = max(0, vx1), max(0, vy1)
        vx2, vy2 = min(width, vx2), min(height, vy2)
        if vx2 <= vx1 or vy2 <= vy1:                  # kutu tamamen kare dışında
            return PlateResult(text=UNREADABLE, is_valid=False, confidence=0.0)
        vehicle_crop = frame[vy1:vy2, vx1:vx2]   # numpy'de sıra [satır (y), sütun (x)]

        plate_box = self.detect_plate(vehicle_crop)
        if plate_box is None:
            return PlateResult(text=UNREADABLE, is_valid=False, confidence=0.0)

        px1, py1, px2, py2 = plate_box
        result = self.read_text(vehicle_crop[py1:py2, px1:px2])

        # Plaka kutusu araç kırpıntısına göreydi; aracın sol üst köşesini ekleyerek
        # tüm kareye göre koordinata çeviriyoruz (ekrana çizmek ve kanıt fotoğrafı için gerekli)
        result.bbox = (vx1 + px1, vy1 + py1, vx1 + px2, vy1 + py2)
        return result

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

        Her karede okumak yerine `read_every_n_frames` karede bir, en fazla
        `max_reads_per_track` kez okur. Aynı plaka `min_votes` kez okununca
        kesinleşir ve o araç bir daha okunmaz.

        Returns:
            Optional[str]: En çok okunan geçerli plaka; henüz okunamadıysa None
            (ViolationEvent.license_plate'e doğrudan verilebilir).
        """
        attempts = self._attempts.get(track_id, 0)
        last = self._last_frame.get(track_id)
        should_read = (
            attempts < self.max_reads_per_track
            and (last is None or frame_idx - last >= self.read_every_n_frames)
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

    def reset(self) -> None:
        """Yeni videoya geçerken tüm araç verilerini temizler."""
        self._votes.clear()
        self._attempts.clear()
        self._last_frame.clear()

    @staticmethod
    def label(plate: Optional[str]) -> str:
        """Ekranda/raporda gösterilecek metin: plaka ya da "Okunamadı"."""
        return plate if plate else UNREADABLE
