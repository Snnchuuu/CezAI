"""Qt notification of a violation, never an acknowledgement of DB persistence."""

from copy import deepcopy

from PyQt6.QtCore import QObject, pyqtSignal

from cezai.core.observers import ViolationEvent


def copy_violation(event: ViolationEvent) -> ViolationEvent:
    """Detach mutable evidence arrays before crossing a thread boundary."""
    snapshot = deepcopy(event)
    if snapshot.evidence_frame is not None:
        snapshot.evidence_frame.setflags(write=False)
    return snapshot


class QtViolationBridge(QObject):
    """Structural IViolationObserver implementation (avoids Qt/ABC metaclasses).

    Attach to the existing subject. A later observer may still fail; this signal
    only means that this observer received the event. Use queued connections for
    GUI receivers. The worker uses a direct connection into its bounded buffer.
    """

    violation_detected = pyqtSignal(object)

    def on_violation(self, violation: ViolationEvent) -> None:
        self.violation_detected.emit(copy_violation(violation))
