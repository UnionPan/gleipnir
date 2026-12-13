"""JAX's persistent compilation cache, kept in a bucket across cold starts.

On Cloud Run the API's programs take about two minutes to compile, so the
service scales to zero only if a cold start can load them instead. An instance
downloads its cache folder to local disk at startup, JAX reads and writes the
local copy, and the programs the instance compiled go up to the bucket at
shutdown. Cloud Run stops an instance 10 seconds after asking it to, so the
transfers run in parallel through the Cloud Storage client. An upload creates
its object only once it is complete and never replaces an object that exists.
Programs are named by a hash of what they compile, so instances never conflict.

JAX_CACHE_DIR names the bucket (gs://bucket, optionally with a prefix) or, for
local runs and the tests, a directory.
"""

import contextlib
import hashlib
import logging
import os
import platform
import re
import shutil
import tempfile
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol

import jax
from google.api_core.exceptions import GoogleAPIError, PreconditionFailed
from google.auth.exceptions import GoogleAuthError
from google.cloud import storage
from google.cloud.storage.exceptions import DataCorruption, InvalidResponse
from jax.experimental.compilation_cache import compilation_cache

logger = logging.getLogger(__name__)

# Parallel transfers hide the bucket's per-file latency. The Cloud Storage
# client keeps 10 connections; more threads would open and drop extra ones.
_THREADS = 10
# The local copy (on Cloud Run, /tmp is in memory).
LOCAL_DIR = Path(tempfile.gettempdir()) / "jax-cache"
# A file being copied, before its rename to the program's own name.
_PARTIAL_PREFIX = ".partial-"
# What reading or writing the cache can raise: local files and the network
# (requests' errors are OSErrors), the Cloud Storage API and its credentials.
_STORAGE_ERRORS = (OSError, GoogleAPIError, GoogleAuthError, DataCorruption, InvalidResponse)

_MAX_ISA = re.compile(r"--xla_cpu_max_isa=(\w+)")
# The instruction-set caps under which XLA drops every newer vector extension
# (xla/backends/cpu/codegen/cpu_features.cc), with the /proc/cpuinfo flag a
# host needs to run code compiled under them. Under AVX512 and newer caps XLA
# still uses each host's own AVX-512 extensions, so that code stays per CPU.
# What XLA keeps beyond these caps (GFNI and AVX-VNNI on the newest hosts)
# serves byte and integer dot-product tricks the API's float programs do not
# use, and XLA logs any feature a loaded program has that its host lacks
# (cpu_aot_loader).
_PORTABLE_ISAS = {"SSE4_2": "sse4_2", "AVX": "avx", "AVX2": "avx2"}


def _cpuinfo() -> str:
    """The host CPU as /proc/cpuinfo describes it, or as the platform does where there is none."""
    try:
        return Path("/proc/cpuinfo").read_text()
    except OSError:  # not Linux
        return f"{platform.machine()} {platform.processor()}"


def _cpu_flags(cpuinfo: str) -> set[str]:
    for line in cpuinfo.splitlines():
        if line.startswith("flags"):
            return set(line.partition(":")[2].split())
    return set()


def _cpu_signature(cpuinfo: str) -> str:
    """The CPU's model and instruction sets, hashed."""
    lines = sorted({line for line in cpuinfo.splitlines() if line.startswith(("model name", "flags"))})
    return hashlib.sha256(("\n".join(lines) or cpuinfo).encode()).hexdigest()[:12]


def code_target() -> str:
    """What the compiled programs need from a CPU, as part of the cache folder's name.

    XLA compiles for the CPU it runs on and JAX's cache key leaves the CPU out,
    so a program compiled on a newer machine could crash an older one. Capped
    with XLA_FLAGS=--xla_cpu_max_isa=AVX2, as in production, XLA compiles only
    up to AVX2, and every host that has AVX2 shares one cache. Without such a
    cap each CPU keeps its own.
    """
    cpuinfo = _cpuinfo()
    match = _MAX_ISA.search(os.environ.get("XLA_FLAGS", ""))
    isa = match.group(1).upper() if match else ""  # XLA reads the name in any case
    if _PORTABLE_ISAS.get(isa) in _cpu_flags(cpuinfo):
        return isa.lower()
    return f"cpu-{_cpu_signature(cpuinfo)}"


class _Store(Protocol):
    """Where instances share one cache folder's programs."""

    def names(self) -> set[str]:
        """The programs stored."""

    def get(self, name: str, target: Path) -> None:
        """Write the stored program to target."""

    def put(self, program: Path) -> bool:
        """Store the program; False if it was already stored, which is left as it was."""


class _DirectoryStore:
    """A directory: for local runs and the tests."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def __str__(self) -> str:
        return str(self.path)

    def names(self) -> set[str]:
        if not self.path.is_dir():
            return set()
        return {p.name for p in self.path.iterdir() if not p.name.startswith(_PARTIAL_PREFIX)}

    def get(self, name: str, target: Path) -> None:
        shutil.copyfile(self.path / name, target)

    def put(self, program: Path) -> bool:
        stored = self.path / program.name
        if stored.exists():
            return False
        self.path.mkdir(parents=True, exist_ok=True)
        _copy_whole(lambda partial: shutil.copyfile(program, partial), stored)
        return True


class _BucketStore:
    """A folder in a Cloud Storage bucket."""

    def __init__(self, url: str, folder: str) -> None:
        self._bucket_name, _, prefix = url.removeprefix("gs://").partition("/")
        self._prefix = "/".join(part for part in (prefix.strip("/"), folder) if part) + "/"
        self._bucket: storage.Bucket | None = None
        self._lock = threading.Lock()

    def __str__(self) -> str:
        return f"gs://{self._bucket_name}/{self._prefix}"

    def _connect(self) -> storage.Bucket:
        """The bucket, through a client made on first use, so missing credentials surface as a storage error."""
        with self._lock:
            if self._bucket is None:
                # Reading and writing objects needs no project; None skips
                # looking one up, which credentials outside Cloud Run may lack.
                self._bucket = storage.Client(project=None).bucket(self._bucket_name)
            return self._bucket

    def names(self) -> set[str]:
        blobs = self._connect().list_blobs(prefix=self._prefix)
        return {blob.name.removeprefix(self._prefix) for blob in blobs}

    def get(self, name: str, target: Path) -> None:
        self._connect().blob(self._prefix + name).download_to_filename(target)

    def put(self, program: Path) -> bool:
        blob = self._connect().blob(self._prefix + program.name)
        try:
            # Generation 0 matches only a missing object: another instance that
            # saved this program first keeps its copy.
            blob.upload_from_filename(program, if_generation_match=0)
        except PreconditionFailed:
            return False
        return True


def _copy_whole(write: Callable[[Path], None], target: Path) -> None:
    """Write target under a temporary name and rename it once complete.

    JAX never rewrites a program whose file exists, so a half-written file
    would stay broken for good.
    """
    partial = target.with_name(f"{_PARTIAL_PREFIX}{target.name}")
    try:
        write(partial)
        partial.replace(target)
    except _STORAGE_ERRORS:
        with contextlib.suppress(OSError):
            partial.unlink(missing_ok=True)
        raise


def _in_parallel(transfer: Callable[[object], bool], items: Iterable, what: str) -> int:
    """Run transfer on every item; one that fails is logged and the rest go on.

    Returns how many items transfer reported done.
    """
    items = list(items)

    def attempt(item: object) -> tuple[bool, BaseException | None]:
        try:
            return transfer(item), None
        except _STORAGE_ERRORS as err:
            return False, err

    with ThreadPoolExecutor(_THREADS) as pool:
        results = list(pool.map(attempt, items))
    errors = [err for _, err in results if err is not None]
    if errors:
        logger.warning("compile cache: %d of %d programs did not %s (first error: %s)",
                       len(errors), len(items), what, errors[0])
    return sum(done for done, _ in results)


class CompileCache:
    """This JAX version's and this CPU target's cache: in the bucket, and its local copy."""

    def __init__(self, remote: str | Path, local_dir: str | Path | None = None) -> None:
        name = f"jax-{jax.__version__}-{code_target()}"
        remote = str(remote)
        self.store: _Store = (
            _BucketStore(remote, name) if remote.startswith("gs://") else _DirectoryStore(Path(remote) / name)
        )
        self.local = Path(local_dir or LOCAL_DIR) / name

    def load(self) -> int:
        """Copy the stored programs to local disk and point JAX at them.

        A bucket that cannot be read costs compiles, never the startup: the
        programs it could not supply compile on their first use.

        Returns how many programs were copied.
        """
        started = time.perf_counter()
        self.local.mkdir(parents=True, exist_ok=True)
        try:
            missing = self.store.names() - {p.name for p in self.local.iterdir()}
            copied = _in_parallel(self._fetch, missing, f"load from {self.store}")
        except _STORAGE_ERRORS:
            logger.exception("compile cache: could not read %s; its programs compile on first use", self.store)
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
        logger.info("compile cache: %d programs loaded from %s in %.1f s",
                    copied, self.store, time.perf_counter() - started)
        return copied

    def _fetch(self, name: str) -> bool:
        _copy_whole(lambda partial: self.store.get(name, partial), self.local / name)
        return True

    def save(self) -> int:
        """Store the programs this instance compiled.

        A bucket that cannot be written loses this instance's compiles, nothing more.

        Returns how many programs were stored.
        """
        started = time.perf_counter()
        try:
            stored = self.store.names()
            programs = [
                p for p in self.local.iterdir()
                if p.is_file() and not p.name.startswith(_PARTIAL_PREFIX) and p.name not in stored
            ]
            copied = _in_parallel(self.store.put, programs, f"save to {self.store}")
        except _STORAGE_ERRORS:
            logger.exception("compile cache: could not save to %s", self.store)
            return 0
        logger.info("compile cache: %d new programs saved to %s in %.1f s",
                    copied, self.store, time.perf_counter() - started)
        return copied
