"""The compile cache: a cold start loads the programs earlier instances compiled."""

import os
import tempfile
import uuid
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest
from fastapi.testclient import TestClient
from jax.experimental.compilation_cache import compilation_cache

from backend.core import compile_cache
from backend.core.compile_cache import CompileCache
from backend.core.config import settings
from backend.main import app

_JAX_SETTINGS = (
    "jax_compilation_cache_dir",
    "jax_persistent_cache_min_compile_time_secs",
    "jax_persistent_cache_min_entry_size_bytes",
    "jax_persistent_cache_enable_xla_caches",
)
_CACHE_HIT = "/jax/compilation_cache/cache_hits"

# Hosts as /proc/cpuinfo describes them (abridged).
_SKYLAKE = "model name\t: Intel(R) Xeon(R) CPU @ 2.00GHz\nflags\t\t: fpu sse4_2 avx avx2 avx512f avx512bw md_clear\n"
_ICELAKE = "model name\t: Intel(R) Xeon(R) CPU @ 2.60GHz\nflags\t\t: fpu sse4_2 avx avx2 avx512f avx512bw avx512_vbmi gfni\n"
_MILAN = "model name\t: AMD EPYC 7B13\nflags\t\t: fpu sse4_2 avx avx2 sse4a\n"
_SANDY_BRIDGE = "model name\t: Intel(R) Xeon(R) CPU E5-2670\nflags\t\t: fpu sse4_2 avx\n"


@pytest.fixture(autouse=True)
def restore_jax_settings():
    """JAX's cache settings are process-wide: the other tests run without a cache."""
    before = {name: getattr(jax.config, name) for name in _JAX_SETTINGS}
    jax.clear_caches()  # each test's first instance compiles what it runs
    yield
    for name, value in before.items():
        jax.config.update(name, value)
    compilation_cache.reset_cache()


@pytest.fixture(params=["directory", "cloud-storage"])
def remote(request, tmp_path):
    """Where instances share programs: a directory, or a Cloud Storage bucket as in production.

    The bucket runs only with GLEIPNIR_TEST_BUCKET set to a bucket this machine can
    write; the test's objects go under their own prefix and are deleted afterwards.
    """
    if request.param == "directory":
        yield str(tmp_path / "bucket")
        return
    bucket = os.environ.get("GLEIPNIR_TEST_BUCKET")
    if not bucket:
        pytest.skip("set GLEIPNIR_TEST_BUCKET to a Cloud Storage bucket this machine can write")
    from google.cloud import storage

    prefix = f"test-{uuid.uuid4().hex[:12]}"
    yield f"gs://{bucket}/{prefix}"
    client = storage.Client(project=None)
    for blob in client.list_blobs(bucket, prefix=f"{prefix}/"):
        blob.delete()


def _stored(remote: str) -> set[str]:
    """The program files the remote holds, read without the code under test."""
    if not remote.startswith("gs://"):
        return {p.name for p in Path(remote).glob("jax-*/*")}
    from google.cloud import storage

    bucket, prefix = remote.removeprefix("gs://").split("/", 1)
    blobs = storage.Client(project=None).list_blobs(bucket, prefix=f"{prefix}/")
    return {blob.name.rsplit("/", 1)[1] for blob in blobs}


def _compile_a_program() -> None:
    """A fresh function, so JAX compiles it (or loads it from the cache)."""
    jax.jit(lambda x: jnp.sin(x) * 3.0 + 0.5)(jnp.arange(4.0)).block_until_ready()


def _compile_another_program() -> None:
    jax.jit(lambda x: jnp.cos(x) - 1.0)(jnp.arange(4.0)).block_until_ready()


def test_the_next_instance_loads_what_one_compiled(remote, tmp_path):
    first = CompileCache(remote, tmp_path / "first")
    assert first.load() == 0
    _compile_a_program()
    compiled = {p.name for p in first.local.iterdir()}
    assert compiled

    assert first.save() == len(compiled)
    assert _stored(remote) == compiled
    assert first.save() == 0  # already there

    second = CompileCache(remote, tmp_path / "second")
    assert second.load() == len(compiled)
    assert {p.name for p in second.local.iterdir()} == compiled
    _compile_another_program()  # JAX now writes to the second copy
    assert len(list(second.local.iterdir())) > len(compiled)


def _cache_hits_while(run) -> int:
    """How many programs JAX loaded from the persistent cache during run()."""
    hits = []

    def listener(event: str, **kwargs) -> None:
        if event == _CACHE_HIT:
            hits.append(event)

    jax.monitoring.register_event_listener(listener)
    try:
        run()
    finally:
        jax.monitoring.unregister_event_listener(listener)
    return len(hits)


def test_an_instance_runs_what_another_compiled_wherever_its_local_copy_sits(remote, tmp_path):
    """Instances whose local copies sit at different paths still share programs."""
    first = CompileCache(remote, tmp_path / "first")
    first.load()
    _compile_a_program()
    first.save()

    second = CompileCache(remote, tmp_path / "elsewhere")
    second.load()
    jax.clear_caches()  # a new instance starts with nothing in memory
    assert _cache_hits_while(_compile_a_program) > 0


def test_a_copy_that_fails_leaves_no_partial_program(monkeypatch, tmp_path):
    """JAX never rewrites a program whose file exists, so a half-copied file would stay broken."""
    bucket = tmp_path / "bucket"
    first = CompileCache(bucket, tmp_path / "first")
    first.load()
    _compile_a_program()
    assert first.save() > 0

    def copy_half(source, target):
        Path(target).write_bytes(Path(source).read_bytes()[:8])
        raise OSError("Transport endpoint is not connected")

    monkeypatch.setattr(compile_cache.shutil, "copyfile", copy_half)
    second = CompileCache(bucket, tmp_path / "second")
    assert second.load() == 0
    assert list(second.local.iterdir()) == []


def test_a_program_another_instance_saved_first_is_never_replaced(remote, tmp_path):
    """Two instances that compiled the same program both save it; the first copy stays."""
    first = CompileCache(remote, tmp_path / "first")
    first.load()
    _compile_a_program()
    racing = CompileCache(remote, tmp_path / "racing")  # listed the remote before first saved
    racing.load()
    jax.clear_caches()
    _compile_a_program()  # the same program, now in racing's local copy
    assert first.save() > 0

    for program in racing.local.iterdir():
        assert not racing.store.put(program)  # already there: left alone, not an error


def _serve_once(monkeypatch, tmp_path, remote: str) -> int:
    """Start and stop the API with the cache at remote; returns /health's status."""
    monkeypatch.setattr(settings, "JAX_CACHE_DIR", remote)
    monkeypatch.setattr(settings, "WARM_UP", "off")
    monkeypatch.setattr(compile_cache, "LOCAL_DIR", tmp_path / "local")
    with TestClient(app) as client:  # starts and stops without raising
        return client.get("/health").status_code


def test_a_bucket_that_cannot_be_read_or_written_costs_compiles_not_the_server(monkeypatch, tmp_path):
    unusable = tmp_path / "bucket"
    unusable.write_text("a file where the cache's directory should be")
    assert _serve_once(monkeypatch, tmp_path, str(unusable)) == 200


def test_a_bucket_without_credentials_costs_compiles_not_the_server(monkeypatch, tmp_path):
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(tmp_path / "no-such-key.json"))
    assert _serve_once(monkeypatch, tmp_path, "gs://gleipnir-no-such-bucket") == 200


def _shared_between(monkeypatch, tmp_path, xla_flags: str | None, first_cpu: str, second_cpu: str) -> int:
    """How many programs an instance on second_cpu loads after one on first_cpu saved."""
    if xla_flags is None:
        monkeypatch.delenv("XLA_FLAGS", raising=False)
    else:
        monkeypatch.setenv("XLA_FLAGS", xla_flags)
    root = Path(tempfile.mkdtemp(dir=tmp_path))
    bucket = root / "bucket"
    monkeypatch.setattr(compile_cache, "_cpuinfo", lambda: first_cpu)
    first = CompileCache(bucket, root / "first")
    first.load()
    jax.clear_caches()
    _compile_a_program()
    assert first.save() > 0
    monkeypatch.setattr(compile_cache, "_cpuinfo", lambda: second_cpu)
    return CompileCache(bucket, root / "second").load()


def test_without_an_isa_cap_each_cpu_keeps_its_own_cache(monkeypatch, tmp_path):
    """XLA compiles for the host, so another CPU could crash on the code."""
    assert _shared_between(monkeypatch, tmp_path, None, _SKYLAKE, _MILAN) == 0


def test_cpus_with_avx2_share_code_capped_at_avx2(monkeypatch, tmp_path):
    flags = "--xla_cpu_enable_fast_math=false --xla_cpu_max_isa=AVX2"
    assert _shared_between(monkeypatch, tmp_path, flags, _SKYLAKE, _MILAN) > 0
    assert _shared_between(monkeypatch, tmp_path, flags, _ICELAKE, _SKYLAKE) > 0


def test_a_cpu_without_avx2_never_loads_code_capped_at_avx2(monkeypatch, tmp_path):
    assert _shared_between(monkeypatch, tmp_path, "--xla_cpu_max_isa=AVX2", _SKYLAKE, _SANDY_BRIDGE) == 0


def test_code_capped_at_avx512_stays_with_its_cpu(monkeypatch, tmp_path):
    """Under an AVX512 cap XLA still uses each host's own AVX-512 extensions."""
    assert _shared_between(monkeypatch, tmp_path, "--xla_cpu_max_isa=AVX512", _ICELAKE, _SKYLAKE) == 0


def test_the_server_loads_the_cache_at_startup_and_saves_it_at_shutdown(monkeypatch, tmp_path):
    bucket = tmp_path / "bucket"
    monkeypatch.setattr(settings, "JAX_CACHE_DIR", str(bucket))
    monkeypatch.setattr(settings, "WARM_UP", "off")
    monkeypatch.setattr(compile_cache, "LOCAL_DIR", tmp_path / "local")
    with TestClient(app):
        _compile_a_program()  # what a request would compile
    saved = list(bucket.glob("jax-*/*"))
    assert saved

    # The next instance starts with an empty local copy, filled from the bucket.
    monkeypatch.setattr(compile_cache, "LOCAL_DIR", tmp_path / "next-instance")
    with TestClient(app):
        local = list((tmp_path / "next-instance").glob("jax-*/*"))
    assert {p.name for p in local} == {p.name for p in saved}
