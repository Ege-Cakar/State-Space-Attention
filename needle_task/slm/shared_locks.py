"""Place flock files on a configured shared filesystem without changing lock semantics."""
import hashlib
import os
from pathlib import Path


def lock_path(original):
    original = Path(original)
    configured = os.environ.get('SSA_SHARED_LOCK_ROOT')
    if configured is None:
        return original
    if not configured or not Path(configured).is_absolute():
        raise ValueError('SSA_SHARED_LOCK_ROOT must be an existing absolute directory')
    root = Path(configured).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    key = hashlib.sha256(os.fsencode(original.resolve())).hexdigest()
    target = root/(key+'.lock')
    if target.is_symlink():
        raise ValueError('Shared lock files must not be symlinks')
    return target
