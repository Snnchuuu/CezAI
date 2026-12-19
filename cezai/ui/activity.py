"""Process-local coordination: do not delete evidence used by analysis/export."""
from contextlib import contextmanager
from functools import wraps
from threading import RLock

lock = RLock()
reports = 0
maintenance = False

def report_operation(method):
    @wraps(method)
    def wrapped(*args, **kwargs):
        global reports
        with lock:
            if maintenance:
                raise ValueError('Arşiv temizliği sürerken rapor üretilemez.')
            reports += 1
        try:
            return method(*args, **kwargs)
        finally:
            with lock:
                reports -= 1
    return wrapped

@contextmanager
def archive_operation():
    global maintenance
    from cezai.ui.workers import VideoSession
    with lock:
        if maintenance or reports or VideoSession.has_active_session():
            raise ValueError('Aktif analiz veya rapor sırasında arşiv silinemez.')
        maintenance = True
    try:
        yield
    finally:
        with lock:
            maintenance = False
