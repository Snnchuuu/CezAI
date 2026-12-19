import pytest

from cezai.core.vehicle_factory import VehicleFactory
from cezai.core.vehicles import Bus, Car, Motorcycle, Truck
from cezai.vision.detector import VehicleDetector
from cezai.vision.tracker import TrackedVehicle


@pytest.mark.parametrize("name,expected_class", [
    ("car", Car), ("truck", Truck), ("bus", Bus), ("motorcycle", Motorcycle),
])
def test_factory_creates_concrete_vehicle(name, expected_class):
    vehicle = VehicleFactory.create_vehicle(
        name, track_id=5, speed_limit=90, license_plate="06 ABC 123", speed=100,
    )
    assert type(vehicle) is expected_class
    assert vehicle.vehicle_type == name
    assert vehicle.track_id == 5
    assert vehicle.license_plate == "06 ABC 123"
    assert vehicle.speed == 100
    assert vehicle.get_speed_limit() == 90
    assert vehicle.is_speeding()


@pytest.mark.parametrize("class_id,name", VehicleDetector.TARGET_CLASSES.items())
def test_actual_tracker_labels_are_supported(class_id, name):
    track = TrackedVehicle(12, (0, 0, 100, 100), 0.9, class_id, name)
    vehicle = VehicleFactory.create_vehicle(track.class_name, track.track_id, speed_limit=90)
    assert vehicle.track_id == track.track_id
    assert vehicle.vehicle_type == track.class_name
    assert vehicle.speed == 0
    assert vehicle.license_plate is None


@pytest.mark.parametrize("name", ["vehicle", "bicycle", "", "Car", " car "])
def test_unknown_type_is_rejected(name):
    with pytest.raises(ValueError, match="Unsupported vehicle type"):
        VehicleFactory.create_vehicle(name, 1, speed_limit=90)


@pytest.mark.parametrize("name", [None, 2, True, []])
def test_non_string_type_is_rejected(name):
    with pytest.raises(TypeError):
        VehicleFactory.create_vehicle(name, 1, speed_limit=90)


@pytest.mark.parametrize("kwargs,error", [
    ({"track_id": -1}, ValueError),
    ({"speed_limit": 0}, ValueError),
    ({"speed": float("nan")}, ValueError),
    ({"license_plate": 123}, TypeError),
])
def test_factory_preserves_vehicle_validation(kwargs, error):
    arguments = {"track_id": 1, "speed_limit": 90, **kwargs}
    with pytest.raises(error):
        VehicleFactory.create_vehicle("car", **arguments)


def test_factory_returns_independent_instances_with_configurable_limits():
    first = VehicleFactory.create_vehicle("car", 1, speed_limit=90, speed=95)
    second = VehicleFactory.create_vehicle("car", 1, speed_limit=110, speed=95)
    assert first is not second
    assert first.is_speeding()
    assert not second.is_speeding()
    first.speed_limit = 100
    assert not first.is_speeding()
    assert second.get_speed_limit() == 110


def test_factory_requires_explicit_limit():
    with pytest.raises(TypeError):
        VehicleFactory.create_vehicle("car", 1)
