"""Steps of a long experiment that can stop at any point. A step has finished only when its result carries its final name."""
import os
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path


def run(cmd, **env):
    """Runs a shell line. A failure anywhere in a pipe counts, not only in its last program."""
    subprocess.run(["bash", "-o", "pipefail", "-ec", cmd], check=True, env=dict(os.environ, **env))


@contextmanager
def whole(path, folder=False):
    """Gives a temporary place for a file or folder, which takes its final name when everything went well."""
    path = Path(path)
    temp = path.with_name(f"{path.stem}.part{path.suffix}")
    shutil.rmtree(temp, ignore_errors=True) if temp.is_dir() else temp.unlink(missing_ok=True)
    if folder:
        temp.mkdir()
    yield temp
    for f in temp.rglob("*") if folder else [temp]:
        if f.is_file():
            with f.open("rb") as x:
                os.fsync(x.fileno())  # a name that outlives a power cut must not point to lost contents
    os.rename(temp, path)
