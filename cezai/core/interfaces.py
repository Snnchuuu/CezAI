"""Core interfaces and abstract base classes for CezAI project.

This module defines these architectural contracts for designing patterns across the CezAI project:
Observer pattern: Defines the `Observer` and `Subject` interfaces for implementing the observer design pattern, allowing objects to be notified of changes in other objects.
Strategy pattern: Defines the `Strategy` interface for implementing the strategy design pattern, allowing algorithms to be selected at runtime.
Polymorphic pattern: Defines the `Polymorphic` interface for implementing polymorphic behavior, allowing objects to be treated as instances of their base class or interface.
"""

from abc import ABC, abstractmethod  # Import the base class and decorator used to define abstract interfaces.
from typing import Any, Optional

#To observe violations, we define the following interfaces for the observer pattern:
class IViolationObserver(ABC):
    """Interface for a violation observer in the observer design pattern.

    This interface defines the contract for objects that want to be notified of violations in the system.
    Implementing classes must provide an implementation for the `on_violation` method, which will be called when a violation occurs.
    """

    @abstractmethod
    def on_violation(self, violation: Any) -> None:
        """Called when a violation occurs.

        Args:
            violation (Any): The violation object that triggered the notification.
        """
        pass

#To control the observers, we define the following interface for the subject in the observer pattern:
class IViolationSubject(ABC):
    """Interface for a violation subject in the observer design pattern.

    This interface defines the contract for objects that can notify observers of violations.
    Implementing classes must provide implementations for the `attach`, `detach`, and `notify` methods to manage observers and send notifications.
    """

    @abstractmethod
    def attach(self, observer: IViolationObserver) -> None:
        """Attach an observer to the subject.

        Args:
            observer (IViolationObserver): The observer to attach.
        """
        pass

    @abstractmethod
    def detach(self, observer: IViolationObserver) -> None:
        """Detach an observer from the subject.

        Args:
            observer (IViolationObserver): The observer to detach.
        """
        pass

    @abstractmethod
    def notify(self, violation: Any) -> None:
        """Notify all attached observers of a violation.

        Args:
            violation (Any): The violation object that triggered the notification.
        """
        pass


class IPenaltyStrategy(ABC):
    """Interface for a penalty strategy in the strategy design pattern.

    This interface defines the contract for penalty strategies that can be applied to violations.
    Implementing classes must provide an implementation for the `calculate_penalty` method, which will be called to calculate the penalty based on the violation.
    """

    @abstractmethod
    def calculate_penalty(self, speed: float, speed_limit: float) -> float:
        """Calculates the penalty amount based on the speed and speed limit.

        Args:
            speed (float): The current speed.
            speed_limit (float): The speed limit.

        Returns:
            float: The calculated penalty amount.
        """
        pass

class IVehicle(ABC):
    """Interface for a vehicle in the polymorphic design pattern.

    This interface defines the contract for vehicle objects that can be treated polymorphically.
    Implementing classes must provide implementations for the vehicle information properties and methods.
    """

    @property
    @abstractmethod
    def track_id(self) -> int:
        """Returns the unique track ID of the vehicle."""
        pass

    @property
    @abstractmethod
    def vehicle_type(self) -> str:
        """Returns the type of the vehicle (e.g., car, motorcycle, bus, truck).
        """
        pass

    @property
    @abstractmethod
    def license_plate(self) -> Optional[str]:
        """Returns the license plate string (e.g. '06 ABC 123') or None if undetected."""
        pass

    @property
    @abstractmethod
    def speed(self) -> float:
        """Returns the current speed of the vehicle in km/h."""
        pass

    @abstractmethod
    def get_speed_limit(self) -> float:
        """Returns the speed limit for the vehicle.

        Returns:
            float: The speed limit estimated for the vehicle.
        """
        pass

    @abstractmethod
    def is_speeding(self) -> bool:
        """Checks if the vehicle is exceeding the speed limit.

        Returns:
            bool: True if the vehicle is speeding, False otherwise.
        """
        pass

    #damn may be the easiest part so far.