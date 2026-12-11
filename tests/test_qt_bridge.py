import numpy as np

from cezai.core.observers import ViolationEvent, ViolationSubject
from cezai.events.qt_bridge import QtViolationBridge


def test_bridge_uses_existing_subject_and_copies_mutable_evidence():
    bridge, subject = QtViolationBridge(), ViolationSubject()
    received = []
    bridge.violation_detected.connect(received.append)
    subject.attach(bridge)
    event = ViolationEvent(1, "car", 130, 100, 3135, evidence_frame=np.zeros((2, 2, 3)))
    subject.notify(event)
    snapshot = received[0]
    event.evidence_frame[:] = 99
    event.license_plate = "06 ABC 123"
    assert snapshot.license_plate is None
    assert not snapshot.evidence_frame.any()
    assert not snapshot.evidence_frame.flags.writeable
    assert snapshot is not event
