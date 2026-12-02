"""JAX's persistent compilation cache, kept in a bucket across cold starts.

On Cloud Run the API's programs take about two minutes to compile, so the
service scales to zero only if a cold start can load them instead. The bucket
is mounted with Cloud Storage FUSE, where every file read is a network round
trip and the API has about 500 small programs. So an instance copies this
CPU's cache to local disk at startup, JAX reads and writes the local copy,
and the programs it compiled go back to the bucket at shutdown. Entries are
named by a hash of what they compile, so instances never overwrite each
other's work.
"""

import hashlib
import logging
import platform
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jax
from jax.experimental.compilation_cache import compilation_cache

logger = logging.getLogger(__name__)

# Parallel copies hide the bucket's per-file latency.
_COPY_THREADS = 32
# The local copy (on Cloud Run, /tmp is in memory).
LOCAL_DIR = Path(tempfile.gettempdir()) / "jax-cache"


def cpu_signature() -> str:
    """The host CPU's model and instruction sets, hashed.

    XLA compiles for the CPU it runs on and JAX's cache key leaves the CPU
    out, so a program compiled on a newer Cloud Run machine could crash an
    older one: each CPU keeps its own cache.
    """
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
        text = "\n".join(
            sorted({line for line in lines if line.startswith(("model name", "flags"))})
        )
    except OSError:  # not Linux
        text = f"{platform.machine()} {platform.processor()}"
    return hashlib.sha256(text.encode()).hexdigest()[:12]


class CompileCache:
    """This JAX version's and this CPU's cache: in the bucket, and its local copy."""

    def __init__(self, bucket_dir: str | Path, local_dir: str | Path | None = None) -> None:
        name = f"jax-{jax.__version__}-cpu-{cpu_signature()}"
        self.remote = Path(bucket_dir) / name
        self.local = Path(local_dir or LOCAL_DIR) / name

    def load(self) -> int:
        """Copy the bucket's programs to local disk and point JAX at them.

        Returns how many programs were copied.
        """
        self.local.mkdir(parents=True, exist_ok=True)
        copied = _copy_missing(self.remote, self.local)
        jax.config.update("jax_compilation_cache_dir", str(self.local))
        # Most of the API's programs compile in milliseconds, but a request
        # compiles dozens of them; cache them all, reading locally is faster.
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
        # JAX opens a cache directory once and keeps it; the reset makes it open
        # this one even if another is open (a second startup in one process).
        compilation_cache.reset_cache()
        logger.info("compile cache: %d programs loaded from %s", copied, self.remote)
        return copied

    def save(self) -> int:
        """Copy the programs this instance compiled to the bucket.

        Returns how many programs were copied.
        """
        self.remote.mkdir(parents=True, exist_ok=True)
        copied = _copy_missing(self.local, self.remote)
        logger.info("compile cache: %d new programs saved to %s", copied, self.remote)
        return copied


def _copy_missing(source: Path, target: Path) -> int:
    """Copy the files in source that target lacks."""
    if not source.is_dir():
        return 0
    present = {p.name for p in target.iterdir()}
    missing = [p for p in source.iterdir() if p.is_file() and p.name not in present]
    with ThreadPoolExecutor(_COPY_THREADS) as pool:
        list(pool.map(lambda p: shutil.copyfile(p, target / p.name), missing))
    return len(missing)
