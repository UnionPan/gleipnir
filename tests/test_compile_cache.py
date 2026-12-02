"""The compile cache: a cold start loads the programs earlier instances compiled."""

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
)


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

    with TestClient(app):
        local = list((tmp_path / "local").glob("jax-*/*"))
    assert {p.name for p in local} == {p.name for p in saved}
