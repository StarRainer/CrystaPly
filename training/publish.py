"""Publish complete outputs, keeping replaceable caches separate from runs."""

from contextlib import contextmanager
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


@contextmanager
def cache_writer(path):
    """Concurrent readers see only complete caches, even across rebuilds."""
    with TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / "cache"
        with staged.open("xb") as stream:
            yield stream
        staged.replace(path)


def publish(staged, destination):
    """Both names must be on one filesystem. The caller owns the staging area."""
    if os.name == "nt":
        # MoveFileEx without MOVEFILE_REPLACE_EXISTING fails on any collision.
        os.rename(staged, destination)
    elif staged.is_file():
        os.link(staged, destination)
    else:
        import ctypes as c

        libc = c.CDLL(None, use_errno=True)
        src, dst = map(os.fsencode, (staged, destination))
        if sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
            # AT_FDCWD, RENAME_NOREPLACE
            result = libc.renameat2(-100, src, -100, dst, 1)
        elif sys.platform == "darwin" and hasattr(libc, "renamex_np"):
            result = libc.renamex_np(src, dst, 4)  # RENAME_EXCL
        else:
            raise OSError("This platform cannot publish a directory exclusively")
        if result:
            code = c.get_errno()
            raise OSError(code, os.strerror(code), str(destination))
