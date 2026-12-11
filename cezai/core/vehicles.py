"""Domain vehicles with caller-supplied speed limits in km/h."""

from abc import abstractmethod
import math

from cezai.core.interfaces import IVehicle


class Vehicle(IVehicle):
    """Shared state and validation; concrete types provide vehicle_type.

    Limits are explicit configuration, not built-in legal defaults. Updating
    speed_limit immediately changes is_speeding() for this instance.
    """

    def __init__(
        self,
        track_id: int,
        speed_limit: float,
        license_plate: str | None = None,
        speed: float = 0.0,
    ) -> None:
        if isinstance(track_id, bool) or not isinstance(track_id, int):
            raise TypeError("track_id must be an integer.")
        if track_id < 0:
            raise ValueError("track_id must be non-negative.")
        self._track_id = track_id
        self.speed_limit = speed_limit
        self.license_plate = license_plate
        self.speed = speed

    @staticmethod
    def _validate_number(value: float, name: str, *, positive: bool) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a number.")
        value = float(value)
        if not math.isfinite(value) or value < 0 or (positive and value == 0):
            requirement = "positive" if positive else "non-negative"
            raise ValueError(f"{name} must be finite and {requirement}.")
        return value

    @property
    def track_id(self) -> int:
        return self._track_id

    @property
    @abstractmethod
    def vehicle_type(self) -> str:
        """The canonical detector/tracker class name."""

    @property
    def license_plate(self) -> str | None:
        return self._license_plate

    @license_plate.setter
    def license_plate(self, value: str | None) -> None:
        # OCR normalization belongs to PlateReader; do not duplicate its rules.
        if value is not None and not isinstance(value, str):
            raise TypeError("license_plate must be a string or None.")
        self._license_plate = value

    @property
    def speed(self) -> float:
        return self._speed

    @speed.setter
    def speed(self, value: float) -> None:
        self._speed = self._validate_number(value, "speed", positive=False)

    @property
    def speed_limit(self) -> float:
        return self._speed_limit

    @speed_limit.setter
    def speed_limit(self, value: float) -> None:
        self._speed_limit = self._validate_number(value, "speed_limit", positive=True)

    def get_speed_limit(self) -> float:
        return self.speed_limit

    def is_speeding(self) -> bool:
        """Strict limit comparison; penalty tolerances belong to policy code."""
        return self.speed > self.get_speed_limit()


class Car(Vehicle):
    @property
    def vehicle_type(self) -> str:
        return "car"


class Truck(Vehicle):
    @property
    def vehicle_type(self) -> str:
        return "truck"


class Bus(Vehicle):
    @property
    def vehicle_type(self) -> str:
        return "bus"


class Motorcycle(Vehicle):
    @property
    def vehicle_type(self) -> str:
        return "motorcycle"
