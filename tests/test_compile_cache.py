"""The compile cache: a cold start loads the programs earlier instances compiled."""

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


@pytest.fixture(autouse=True)
def restore_jax_settings():
    """JAX's cache settings are process-wide: the other tests run without a cache."""
    before = {name: getattr(jax.config, name) for name in _JAX_SETTINGS}
    yield
    for name, value in before.items():
        jax.config.update(name, value)
    compilation_cache.reset_cache()


def _compile_a_program() -> None:
    """A fresh function, so JAX compiles it (or loads it from the cache)."""
    jax.jit(lambda x: jnp.sin(x) * 3.0 + 0.5)(jnp.arange(4.0)).block_until_ready()


def _compile_another_program() -> None:
    jax.jit(lambda x: jnp.cos(x) - 1.0)(jnp.arange(4.0)).block_until_ready()


def test_the_next_instance_loads_what_one_compiled(tmp_path):
    bucket = tmp_path / "bucket"
    first = CompileCache(bucket, tmp_path / "first")
    assert first.load() == 0
    _compile_a_program()
    compiled = {p.name for p in first.local.iterdir()}
    assert compiled

    assert first.save() == len(compiled)
    assert first.save() == 0  # already in the bucket

    second = CompileCache(bucket, tmp_path / "second")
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


def test_an_instance_runs_what_another_compiled_wherever_its_local_copy_sits(tmp_path):
    """Instances whose local copies sit at different paths still share programs."""
    bucket = tmp_path / "bucket"
    first = CompileCache(bucket, tmp_path / "first")
    first.load()
    _compile_a_program()
    first.save()

    second = CompileCache(bucket, tmp_path / "elsewhere")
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


def test_a_bucket_that_fails_costs_compiles_not_the_server(monkeypatch, tmp_path):
    def unreachable(source, target):
        raise OSError("Transport endpoint is not connected")

    monkeypatch.setattr(compile_cache, "_copy_missing", unreachable)
    monkeypatch.setattr(settings, "JAX_CACHE_DIR", str(tmp_path / "bucket"))
    monkeypatch.setattr(settings, "WARM_UP", "off")
    monkeypatch.setattr(compile_cache, "LOCAL_DIR", tmp_path / "local")
    with TestClient(app) as client:  # starts and stops without raising
        assert client.get("/health").status_code == 200


def test_each_cpu_keeps_its_own_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(compile_cache, "cpu_signature", lambda: "newer-cpu")
    newer = CompileCache(tmp_path)
    monkeypatch.setattr(compile_cache, "cpu_signature", lambda: "older-cpu")
    older = CompileCache(tmp_path)
    assert newer.remote != older.remote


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
