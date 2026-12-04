"""OS-released per-emulator exclusive lease (profile + serial); never talks to ADB."""
from pathlib import Path
import os
import re

PATH = Path(__file__).resolve().parents[1] / 'data' / 'tomoe1.execution.lock'


def lock_path_for(profile: str = 'tomoe1') -> Path:
    clean = str(profile or 'tomoe1').strip() or 'tomoe1'
    if clean == 'tomoe1':
        return PATH
    safe = re.sub(r'[^A-Za-z0-9_.-]+', '_', clean)
    return PATH.parent / f'{safe}.execution.lock'


def serial_lock_path_for(serial: str, *, base_dir: Path | None = None) -> Path | None:
    clean = str(serial or '').strip().lower()
    if not clean:
        return None
    safe = re.sub(r'[^a-z0-9_.-]+', '_', clean)
    root = base_dir if base_dir is not None else PATH.parent
    return root / f'serial_{safe}.execution.lock'


def _try_lock_file(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = path.open('a+b')
    fh.seek(0, 2)
    if fh.tell() == 0:
        fh.write(b'0')
        fh.flush()
    fh.seek(0)
    try:
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        raise
    return fh


class DeviceBusy(RuntimeError):
    pass


class DeviceLease:
    """Exclusive OS file lease protecting both the logical profile and physical ADB serial."""

    def __init__(self, path=None, *, profile: str = 'tomoe1', serial: str | None = None):
        self.profile = str(profile or 'tomoe1').strip() or 'tomoe1'
        self.serial = str(serial or '').strip() or None
        self.path = Path(path) if path is not None else lock_path_for(self.profile)
        self.serial_path = (
            serial_lock_path_for(self.serial, base_dir=self.path.parent)
            if self.serial
            else None
        )
        self.file = None
        self.serial_file = None

    def acquire(self):
        targets: list[tuple[str, Path]] = [('profile', self.path)]
        if self.serial_path is not None and self.serial_path.resolve() != self.path.resolve():
            targets.append(('serial', self.serial_path))
        # Deterministic ordering prevents AB-BA deadlocks across concurrent workers.
        targets.sort(key=lambda item: str(item[1]).lower())

        opened: list[tuple[str, object]] = []
        try:
            for kind, target_path in targets:
                fh = _try_lock_file(target_path)
                opened.append((kind, fh))
        except OSError as exc:
            for _, fh in opened:
                try:
                    fh.close()
                except OSError:
                    pass
            detail = f'{self.profile} ({self.serial})' if self.serial else self.profile
            raise DeviceBusy(f'{self.profile}_device_busy: 另一执行器仍持有设备锁（{detail}）') from exc

        for kind, fh in opened:
            if kind == 'profile':
                self.file = fh
            else:
                self.serial_file = fh
        return self

    def release(self):
        for attr in ('serial_file', 'file'):
            fh = getattr(self, attr, None)
            if fh is not None:
                try:
                    fh.close()
                except OSError:
                    pass
                setattr(self, attr, None)

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *args):
        self.release()
