import pytest

from cezai.core.interfaces import IVehicle
from cezai.core.vehicles import Bus, Car, Motorcycle, Truck, Vehicle


@pytest.mark.parametrize("vehicle_class,name", [
    (Car, "car"), (Truck, "truck"), (Bus, "bus"), (Motorcycle, "motorcycle"),
])
def test_concrete_vehicle_contract(vehicle_class, name):
    vehicle = vehicle_class(7, speed_limit=100, license_plate="06 ABC 123", speed=80.5)
    assert isinstance(vehicle, IVehicle)
    assert vehicle.track_id == 7
    assert vehicle.vehicle_type == name
    assert vehicle.license_plate == "06 ABC 123"
    assert vehicle.speed == 80.5
    assert vehicle.get_speed_limit() == 100.0
    assert not vehicle.is_speeding()


def test_base_vehicle_is_abstract():
    with pytest.raises(TypeError):
        Vehicle(1, speed_limit=100)


def test_defaults_and_zero_track_id():
    vehicle = Car(0, speed_limit=100)
    assert vehicle.track_id == 0
    assert vehicle.speed == 0.0
    assert vehicle.license_plate is None


@pytest.mark.parametrize("speed,expected", [(99.9, False), (100, False), (100.1, True)])
def test_speeding_boundary(speed, expected):
    assert Car(1, speed_limit=100, speed=speed).is_speeding() is expected


def test_runtime_updates_and_instance_isolation():
    vehicle = Car(1, speed_limit=100, speed=95)
    other = Car(2, speed_limit=100, speed=95)
    vehicle.speed_limit = 90
    assert vehicle.get_speed_limit() == 90
    assert vehicle.is_speeding()
    assert not other.is_speeding()
    vehicle.speed = 85
    assert not vehicle.is_speeding()
    vehicle.license_plate = "06 ABC 123"
    assert vehicle.license_plate == "06 ABC 123"
    vehicle.license_plate = None
    assert vehicle.license_plate is None


@pytest.mark.parametrize("attribute,value", [("track_id", 9), ("vehicle_type", "truck")])
def test_identity_is_read_only(attribute, value):
    with pytest.raises(AttributeError):
        setattr(Car(1, speed_limit=100), attribute, value)


@pytest.mark.parametrize("value,error", [
    (-1, ValueError), (True, TypeError), (1.5, TypeError), ("1", TypeError),
    (None, TypeError),
])
def test_invalid_track_id(value, error):
    with pytest.raises(error):
        Car(value, speed_limit=100)


@pytest.mark.parametrize("field,value,error", [
    ("speed", -1, ValueError),
    ("speed", float("nan"), ValueError),
    ("speed", float("inf"), ValueError),
    ("speed", float("-inf"), ValueError),
    ("speed", True, TypeError),
    ("speed", "80", TypeError),
    ("speed", None, TypeError),
    ("speed_limit", 0, ValueError),
    ("speed_limit", -1, ValueError),
    ("speed_limit", float("nan"), ValueError),
    ("speed_limit", float("inf"), ValueError),
    ("speed_limit", float("-inf"), ValueError),
    ("speed_limit", True, TypeError),
    ("speed_limit", "100", TypeError),
    ("speed_limit", None, TypeError),
    ("license_plate", 123, TypeError),
])
def test_validation_on_construction_and_update(field, value, error):
    kwargs = {"speed_limit": 100, field: value}
    with pytest.raises(error):
        Car(1, **kwargs)
    vehicle = Car(1, speed_limit=100, speed=80, license_plate="06 ABC 123")
    previous = getattr(vehicle, field)
    with pytest.raises(error):
        setattr(vehicle, field, value)
    assert getattr(vehicle, field) == previous


def test_speed_limit_is_required():
    with pytest.raises(TypeError):
        Car(1)
