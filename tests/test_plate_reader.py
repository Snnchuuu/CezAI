import pytest

from cezai.vision.plate_reader import (
    UNREADABLE,
    PlateReader,
    is_valid_turkish_plate,
    normalize_plate,
)


@pytest.mark.parametrize("raw, expected", [
    ("06 ABC 123", "06 ABC 123"),
    ("06abc123", "06 ABC 123"),
    ("34 A 1234", "34 A 1234"),
    ("06 A 12345", "06 A 12345"),
    ("35 AB 123", "35 AB 123"),      # '35 A 8123' de geçerli ama daha çok düzeltme ister
    ("35 AB 1234", "35 AB 1234"),
    ("01 ABC 12", "01 ABC 12"),
    ("TR 06 ABC 123", "06 ABC 123"),
    ("O6 A8C 1Z3", "06 ABC 123"),    # OCR karışıklıkları konuma göre düzeltilir
    ("06-AB-1O5", "06 AB 105"),
])
def test_normalize_valid(raw, expected):
    assert normalize_plate(raw) == expected


@pytest.mark.parametrize("raw", [
    "", "00 ABC 123", "82 ABC 123", "06 QWX 123",
    "06 A 123", "06 ABC 1234", "HELLO", "06 ABCDE 12",
])
def test_normalize_invalid(raw):
    assert normalize_plate(raw) is None


def test_tr_strip_read_as_extra_char_is_not_a_wrong_plate():
    # Gerçek plaka "38 PD 369"; OCR soldaki mavi TR şeridini "7" okudu.
    # Eskiden "73 BPD 369" (yanlış plaka) dönüyordu; artık belirsiz -> None.
    assert normalize_plate("738PD369") is None


@pytest.mark.parametrize("raw, expected", [
    ("T34AB123", "34 AB 123"),     # başta fazladan karakter, tek anlamlı -> düzeltilir
    ("134AB123", None),            # "34 AB 123" mü "13 AAB 123" mü belirsiz -> Okunamadı
    ("06DL3633", "06 DL 3633"),    # normal plakalar etkilenmez
    ("16DC628", "16 DC 628"),
    ("06BH2305", "06 BH 2305"),
])
def test_leading_extra_char(raw, expected):
    assert normalize_plate(raw) == expected


def test_is_valid_turkish_plate():
    assert is_valid_turkish_plate("06 ABC 123")
    assert is_valid_turkish_plate("06ABC123")
    assert not is_valid_turkish_plate("06 ÇAB 123")
    assert not is_valid_turkish_plate("90 AB 123")


def test_label():
    assert PlateReader.label(None) == UNREADABLE == "Okunamadı"
    assert PlateReader.label("06 ABC 123") == "06 ABC 123"


class _FakeReader(PlateReader):
    """Model/EasyOCR yüklemeden çoğunluk oyu mantığını test eder."""

    def __init__(self, readings):
        self.read_every_n_frames, self.max_reads_per_track, self.min_votes = 5, 8, 2
        self._votes, self._attempts, self._last_frame = {}, {}, {}
        self._readings = iter(readings)
        self.calls = 0

    def read(self, frame, vehicle_bbox):
        from cezai.vision.plate_reader import PlateResult
        self.calls += 1
        text = next(self._readings)
        return PlateResult(text=text or UNREADABLE, is_valid=bool(text), confidence=0.9)


def test_update_majority_vote_and_throttling():
    r = _FakeReader([None, "06 ABC 123", "06 ABD 123", "06 ABC 123", "34 X 0000"])
    assert r.update(1, None, (0, 0, 10, 10), 0) is None      # okunamadı
    assert r.update(1, None, (0, 0, 10, 10), 2) is None      # 5 kare dolmadı, okunmaz
    assert r.calls == 1
    assert r.update(1, None, (0, 0, 10, 10), 5) == "06 ABC 123"
    r.update(1, None, (0, 0, 10, 10), 10)                    # 06 ABD 123 (hatalı okuma)
    assert r.update(1, None, (0, 0, 10, 10), 15) == "06 ABC 123"
    assert r.is_confirmed(1)
    r.update(1, None, (0, 0, 10, 10), 20)                    # kesinleşti, bir daha okunmaz
    assert r.calls == 4
    r.clear_track(1)
    assert r.get_plate(1) is None
