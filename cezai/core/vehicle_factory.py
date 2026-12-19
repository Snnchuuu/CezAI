"""Create domain vehicles from canonical detector/tracker class names."""

from cezai.core.vehicles import Bus, Car, Motorcycle, Truck, Vehicle


class VehicleFactory:
    _VEHICLE_CLASSES: dict[str, type[Vehicle]] = {
        "car": Car,
        "truck": Truck,
        "bus": Bus,
        "motorcycle": Motorcycle,
    }

    @staticmethod
    def create_vehicle(
        vehicle_type: str,
        track_id: int,
        speed_limit: float,
        license_plate: str | None = None,
        speed: float = 0.0,
    ) -> Vehicle:
        """Create a new vehicle; reject unsupported names rather than guess.

        Pass TrackedVehicle.class_name and track_id directly. The caller
        supplies the configured limit and optional OCR/speed measurements.
        """
        if not isinstance(vehicle_type, str):
            raise TypeError("vehicle_type must be a string.")
        try:
            vehicle_class = VehicleFactory._VEHICLE_CLASSES[vehicle_type]
        except KeyError:
            raise ValueError(f"Unsupported vehicle type: {vehicle_type!r}") from None
        return vehicle_class(
            track_id=track_id,
            speed_limit=speed_limit,
            license_plate=license_plate,
            speed=speed,
        )
