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

import contextlib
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
# A file being copied, before its rename to the program's own name.
_PARTIAL_PREFIX = ".partial-"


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

        A bucket that cannot be read costs compiles, never the startup: the
        programs it could not supply compile on their first use.

        Returns how many programs were copied.
        """
        self.local.mkdir(parents=True, exist_ok=True)
        try:
            copied = _copy_missing(self.remote, self.local)
        except OSError:
            logger.exception("compile cache: could not read %s; its programs compile on first use", self.remote)
            copied = 0
        jax.config.update("jax_compilation_cache_dir", str(self.local))
        # Most of the API's programs compile in milliseconds, but a request
        # compiles dozens of them; cache them all, reading locally is faster.
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
        # By default JAX also turns on XLA's GPU autotuning cache inside the cache
        # directory, which writes that directory's path into every program's key:
        # an instance whose local copy sat at another path would never hit. The
        # API runs on CPU, where those caches do nothing.
        jax.config.update("jax_persistent_cache_enable_xla_caches", "none")
        # JAX opens a cache directory once and keeps it; the reset makes it open
        # this one even if another is open (a second startup in one process).
        compilation_cache.reset_cache()
        logger.info("compile cache: %d programs loaded from %s", copied, self.remote)
        return copied

    def save(self) -> int:
        """Copy the programs this instance compiled to the bucket.

        A bucket that cannot be written loses this instance's compiles, nothing more.

        Returns how many programs were copied.
        """
        try:
            self.remote.mkdir(parents=True, exist_ok=True)
            copied = _copy_missing(self.local, self.remote)
        except OSError:
            logger.exception("compile cache: could not save to %s", self.remote)
            return 0
        logger.info("compile cache: %d new programs saved to %s", copied, self.remote)
        return copied


def _copy_missing(source: Path, target: Path) -> int:
    """Copy the files in source that target lacks.

    Each file is copied under a temporary name and then renamed, so a copy that
    fails never leaves part of a program under its real name: JAX never rewrites
    a program whose file exists, so a partial file would stay broken for good.
    A file that fails to copy is skipped and the rest still copy.

    Returns how many files were copied.
    """
    if not source.is_dir():
        return 0
    present = {p.name for p in target.iterdir()}
    missing = [
        p for p in source.iterdir()
        if p.is_file() and not p.name.startswith(_PARTIAL_PREFIX) and p.name not in present
    ]

    def copy(path: Path) -> OSError | None:
        partial = target / f"{_PARTIAL_PREFIX}{path.name}"
        try:
            shutil.copyfile(path, partial)
            partial.replace(target / path.name)
        except OSError as err:
            with contextlib.suppress(OSError):
                partial.unlink(missing_ok=True)
            return err
        return None

    with ThreadPoolExecutor(_COPY_THREADS) as pool:
        errors = [err for err in pool.map(copy, missing) if err is not None]
    if errors:
        logger.warning("compile cache: %d of %d programs did not copy from %s (first error: %s)",
                       len(errors), len(missing), source, errors[0])
    return len(missing) - len(errors)
