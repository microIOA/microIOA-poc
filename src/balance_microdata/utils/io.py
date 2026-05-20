import sys
from io import StringIO
from contextlib import contextmanager


@contextmanager
def capture_stdout():
    """Capture stdout output within a context."""
    old_stdout = sys.stdout
    sys.stdout = StringIO()
    try:
        yield sys.stdout
    finally:
        captured = sys.stdout.getvalue()
        sys.stdout = old_stdout
        return captured