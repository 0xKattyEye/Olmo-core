from __future__ import annotations

import os
import stat
import sys
import threading
import types
import warnings
import weakref
from collections import OrderedDict, defaultdict
from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Any,
    Callable,
    Generic,
    Iterator,
    NamedTuple,
    Optional,
    TypeGuard,
    TypeVar,
    cast,
)

import torch
import torch.utils.checkpoint as checkpoint_mod
from torch.utils.checkpoint import detach_variable
from torch.utils.cpp_extension import load_inline

from ..doc_utils import beta_feature

try:
    from torch.utils._python_dispatch import _get_current_dispatch_mode_stack
except ImportError:  # pragma: no cover - very old torch only
    _get_current_dispatch_mode_stack = None  # type: ignore[assignment]

try:
    from torch.utils.checkpoint import _CachingTorchDispatchMode, _VersionWrapper
except ImportError:  # pragma: no cover - very old torch only
    _CachingTorchDispatchMode = None  # type: ignore[assignment]
    _VersionWrapper = None  # type: ignore[assignment]

try:
    _torch_compile_disable = torch.compiler.disable
except AttributeError:  # pragma: no cover - very old torch only

    def _torch_compile_disable(fn: Any) -> Any:
        return fn


__all__ = ["OutputDiscardCheckpoint"]

_RECOMPUTE_STATE = threading.local()


_SHARE_STORAGE_CPP_PATH = Path(__file__).parent / "_csrc" / "share_storage.cpp"


@dataclass
class _SharedStorageLoader:
    """
    Lazily builds and caches the C++ ``share_storage`` extension, falling back
    to a pure-Python implementation on machines without a working C++ toolchain.

    A single module-level instance (:data:`_SHARED_STORAGE_LOADER`) holds the
    build state so it is shared across all :class:`OutputDiscardCheckpoint`
    objects without leaning on module globals.
    """

    _ext: Any = None
    _build_error: Optional[Exception] = None
    _fallback_warned: bool = False
    _lock: Any = field(default_factory=threading.Lock)

    def share(self, dst: torch.Tensor, src: torch.Tensor) -> None:
        if (fn := self._load()) is not None:
            fn(dst, src)
        else:
            self._fallback(dst, src)

    def _load(self) -> Optional[Callable[[torch.Tensor, torch.Tensor], None]]:
        if self._ext is not None:
            return self._ext.share_storage
        if self._build_error is not None:
            return None

        with self._lock:
            if self._ext is not None:
                return self._ext.share_storage
            if self._build_error is not None:
                return None
            try:
                self._ext = load_inline(
                    name="olmo_share_storage_ext",
                    cpp_sources=_SHARE_STORAGE_CPP_PATH.read_text(),
                    functions=["share_storage"],
                    verbose=False,
                )
                return self._ext.share_storage
            except Exception as exc:  # pragma: no cover - environment dependent
                self._build_error = exc
                return None

    def _fallback(self, dst: torch.Tensor, src: torch.Tensor) -> None:
        """
        Python fallback for environments where the C++ extension cannot be built.

        Unlike the C++ path -- which mutates ``dst``'s ``StorageImpl`` ``data_ptr``
        in place -- we cannot rebind a Python ``Storage``'s data pointer from
        user-space without going through ``Tensor.set_()``, which would swap
        ``dst``'s ``StorageImpl`` for a new one and leave any autograd-saved views
        of ``dst`` pointing at the old (empty) storage. Instead we resize ``dst``'s
        existing storage in place and copy ``src``'s bytes into it. This preserves
        ``StorageImpl`` identity (so saved views see the refilled data) at the
        cost of an extra allocation + copy during recompute.
        """
        old_version = dst._version
        with torch.no_grad():
            dst_storage = dst.untyped_storage()
            src_storage = src.untyped_storage()
            dst_storage.resize_(src_storage.nbytes())
            dst_storage.copy_(src_storage)

        if hasattr(torch._C, "_autograd") and hasattr(
            torch._C._autograd, "_unsafe_set_version_counter"
        ):
            torch._C._autograd._unsafe_set_version_counter([dst], [old_version])
        elif not self._fallback_warned:  # pragma: no cover - very old torch only
            warnings.warn(
                "OutputDiscardCheckpoint fallback could not access "
                "torch._C._autograd._unsafe_set_version_counter; autograd version "
                "counter errors may occur.",
                stacklevel=2,
            )
            self._fallback_warned = True

        if not self._fallback_warned and self._build_error is not None:
            warnings.warn(
                "OutputDiscardCheckpoint C++ share_storage extension is unavailable; "
                "using Python fallback. Build error was: "
                f"{self._build_error!r}",
                stacklevel=2,
            )
            self._fallback_warned = True


_SHARED_STORAGE_LOADER = _SharedStorageLoader()


@contextmanager
def _recompute_context(checkpoint_obj: "OutputDiscardCheckpoint") -> Iterator[None]:
    """
    Explicitly mark that ``checkpoint_obj`` is executing its own
    :meth:`OutputDiscardCheckpoint._recompute` callback on the current thread so
    re-entrant calls on the same instance preserve storage and do not overwrite
    its registered backward hook, while independent inner instances still
    register their own backward hooks.
    """
    active: Optional[set[int]] = getattr(_RECOMPUTE_STATE, "active_odc_ids", None)
    created = active is None
    if active is None:
        active = set()
        _RECOMPUTE_STATE.active_odc_ids = active
    obj_id = id(checkpoint_obj)
    already_present = obj_id in active
    if not already_present:
        active.add(obj_id)
    try:
        yield
    finally:
        if not already_present:
            active.discard(obj_id)
        if created and hasattr(_RECOMPUTE_STATE, "active_odc_ids"):
            delattr(_RECOMPUTE_STATE, "active_odc_ids")


_SourceSpec = tuple[frozenset[str], tuple[str, ...]]
_NormalizedPathKey = tuple[str, bool]
_CheckpointSourceKey = tuple[str, Optional[str]]
_DynamoSourceKey = tuple[
    Optional[str],
    Optional[str],
    Optional[str],
    Optional[str],
    Optional[str],
    Optional[str],
]


class _CwdSnapshot:
    """
    Lazily capture ``os.getcwd()`` at most once per authentication check so
    relative module paths and ``co_filename`` values within a single check
    resolve against one consistent working-directory snapshot while keeping
    the all-absolute hot path completely free of ``os.getcwd()`` calls.

    If ``os.getcwd()`` fails (for example, ``FileNotFoundError`` when the
    current working directory has been removed, or ``PermissionError``),
    the snapshot records ``None`` and does not retry or raise.
    """

    __slots__ = ("_captured", "_cwd")

    def __init__(self) -> None:
        self._captured = False
        self._cwd: Optional[str] = None

    def get(self) -> Optional[str]:
        if not self._captured:
            try:
                cwd = os.getcwd()
            except (OSError, RecursionError):
                cwd = None
            self._cwd = cwd if _is_valid_source_path(cwd) and os.path.isabs(cwd) else None
            self._captured = True
        return self._cwd


def _is_valid_source_path(path: Any) -> TypeGuard[str]:
    """
    Return ``True`` only for non-empty exact ``str`` paths containing no
    embedded NUL bytes and no lone UTF-16 surrogate code points
    (``U+D800``–``U+DFFF``), rejecting dead ``weakref.proxy``, custom ``str``
    subclasses, NUL bytes, and unencodable surrogates before any ``os.path``
    call.
    """
    if type(path) is not str or not path or "\x00" in path:
        return False
    try:
        path.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _resolve_with_cwd(path: Any, captured_cwd: Optional[str]) -> Optional[str]:
    if not _is_valid_source_path(path):
        return None
    if os.path.isabs(path):
        return path
    if not _is_valid_source_path(captured_cwd) or not os.path.isabs(captured_cwd):
        return None
    return os.path.join(captured_cwd, path)


_K = TypeVar("_K")
_V = TypeVar("_V")


class _CacheInfo(NamedTuple):
    hits: int
    misses: int
    maxsize: int
    currsize: int


class _PathResolution(NamedTuple):
    path: Optional[str]
    cacheable: bool
    transient: bool


class _ConditionalLRUCache(Generic[_K, _V]):
    """
    Bounded, thread-safe LRU cache supporting explicit conditional insertion so
    unverified non-strict fallbacks and transient filesystem/classification
    errors or type mismatches (for example, ``PermissionError`` on a symlink
    parent directory, ``os.stat`` failures including
    ``FileNotFoundError``/``NotADirectoryError``, unexpected ``S_ISREG``/
    ``S_ISDIR`` types, or ``os.path.realpath(..., strict=True)`` failures)
    never poison cached entries, while preserving ``cache_clear()`` and
    ``cache_info()``.
    """

    def __init__(self, maxsize: int) -> None:
        self._maxsize = maxsize
        self._lock = threading.RLock()
        self._data: OrderedDict[_K, _V] = OrderedDict()
        self._hits = 0
        self._misses = 0

    def get(self, key: _K) -> tuple[bool, Optional[_V]]:
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
                self._hits += 1
                return True, self._data[key]
            self._misses += 1
            return False, None

    def put(self, key: _K, value: _V) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self._maxsize:
                self._data.popitem(last=False)

    def __contains__(self, key: object) -> bool:
        with self._lock:
            return key in self._data

    def cache_clear(self) -> None:
        with self._lock:
            self._data.clear()
            self._hits = 0
            self._misses = 0

    def cache_info(self) -> _CacheInfo:
        with self._lock:
            return _CacheInfo(self._hits, self._misses, self._maxsize, len(self._data))


# In-process cache insertion rules (assuming strictly verified, accessible
# standard-installation absolute paths and symlinks remain stable over the
# process lifetime, matching Python's module import semantics):
# - ``_normalize_abs_source_path_cached`` (keyed by ``(abs_path, expect_dir)``)
#   caches *only* paths that resolve cleanly under
#   ``os.path.realpath(..., strict=True)`` *and* whose ``os.stat(norm)`` mode
#   matches ``expect_dir`` (``stat.S_ISDIR`` when ``expect_dir=True``,
#   ``stat.S_ISREG`` when ``expect_dir=False``) without exception (never
#   non-strict missing-path fallbacks, transient errors, or non-matching
#   filesystem types such as directories, FIFOs, or Unix sockets).
# - ``_abspath_abs_source_path_cached`` caches purely lexical
#   ``os.path.abspath`` results (without requiring disk existence), skipping
#   writes on ``OSError`` / ``ValueError`` / ``UnicodeEncodeError`` /
#   ``RecursionError``.
# - ``_build_checkpoint_source_spec`` and ``_build_dynamo_disable_source_spec``
#   cache *only* when every candidate strictly resolves under
#   ``os.path.realpath(..., strict=True)`` with a matching ``os.stat`` type
#   and every candidate's ``os.stat`` classification in
#   ``_split_typed_source_candidates_with_status`` succeeds without exception
#   (including no ``FileNotFoundError`` / ``NotADirectoryError``) and matches
#   its expected filesystem type (``stat.S_ISDIR`` for package directory
#   candidates derived from ``.../__init__.py``, ``stat.S_ISREG`` for module
#   source file candidates).
# Relative paths are never passed directly to these caches; they require an
# explicit valid absolute ``captured_cwd`` snapshot and are joined first.
# Once permissions (e.g. ``0o000 -> 0o755``), temporarily moved/replaced
# directories or source files, or temporary non-matching/dangling symlink
# targets are restored, subsequent calls recover automatically without calling
# ``cache_clear()`` (while permissions remain denied, unauthenticated symlink
# paths fail closed by design).
_normalize_abs_source_path_cached: _ConditionalLRUCache[
    _NormalizedPathKey, str
] = _ConditionalLRUCache(maxsize=256)
_abspath_abs_source_path_cached: _ConditionalLRUCache[str, str] = _ConditionalLRUCache(maxsize=256)
_build_checkpoint_source_spec: _ConditionalLRUCache[
    _CheckpointSourceKey, _SourceSpec
] = _ConditionalLRUCache(maxsize=16)
_build_dynamo_disable_source_spec: _ConditionalLRUCache[
    _DynamoSourceKey, _SourceSpec
] = _ConditionalLRUCache(maxsize=16)


def _normalize_abs_source_path_uncached(
    abs_path: str, *, expect_dir: bool = False
) -> _PathResolution:
    """
    Resolve ``abs_path`` via ``os.path.realpath(abs_path, strict=True)``,
    verify that ``os.stat(norm).st_mode`` matches ``expect_dir``
    (``stat.S_ISDIR`` when ``expect_dir=True``, ``stat.S_ISREG`` when
    ``expect_dir=False``), and return ``_PathResolution(path, cacheable,
    transient)``.

    - Only paths that resolve cleanly under ``strict=True`` *and* whose
      ``os.stat(norm)`` mode matches ``expect_dir`` without exception return
      ``cacheable=True`` and may be written to
      ``_normalize_abs_source_path_cached``.
    - If ``os.stat(norm)`` raises any exception (including
      ``FileNotFoundError`` / ``NotADirectoryError``, ``PermissionError``,
      ``EIO``, ``ValueError``, ``UnicodeEncodeError``, or ``RecursionError``)
      or returns a mismatched filesystem type (such as a directory, FIFO, Unix
      socket, or device for ``expect_dir=False``, or a regular file, FIFO, or
      Unix socket for ``expect_dir=True``), fail closed immediately with
      ``(None, False, True)`` without falling back to non-strict resolution
      and without caching.
    - When ``strict=True`` raises ``NotADirectoryError`` (an existing path
      component is not a directory) or raises ``FileNotFoundError`` while
      ``expect_dir=True``, fail closed immediately with ``(None, False, True)``.
    - When ``strict=True`` raises ``FileNotFoundError`` while
      ``expect_dir=False`` (for example, a synthetic/virtual non-existent file
      path or a dangling symlink), compute a best-effort non-strict fallback
      for the current call only (``cacheable=False``, ``transient=False``,
      confirmed with ``os.stat`` raising ``FileNotFoundError`` /
      ``NotADirectoryError``) and never cache it. If the non-strict fallback or
      its ``os.stat`` check raises any non-missing error (or ``os.stat``
      unexpectedly succeeds during a race), fail closed with
      ``(None, False, True)``.
    - Any other error from ``strict=True`` (``PermissionError``, ``EIO``,
      ``ELOOP``, ``RecursionError``, ``ValueError``, ``UnicodeEncodeError``)
      returns ``(None, False, True)`` immediately without falling back to
      non-strict resolution.
    """
    try:
        norm = os.path.normcase(os.path.realpath(abs_path, strict=True))
        if not _is_valid_source_path(norm):
            return _PathResolution(None, False, True)
    except NotADirectoryError:
        return _PathResolution(None, False, True)
    except FileNotFoundError:
        if expect_dir:
            return _PathResolution(None, False, True)
        resolved: Optional[str] = None
        try:
            resolved = os.path.normcase(os.path.realpath(abs_path))
            if not _is_valid_source_path(resolved):
                return _PathResolution(None, False, True)
            os.stat(resolved)
        except (OSError, ValueError, UnicodeEncodeError, RecursionError) as exc:
            if resolved is not None and isinstance(exc, (FileNotFoundError, NotADirectoryError)):
                return _PathResolution(resolved, False, False)
            return _PathResolution(None, False, True)
        return _PathResolution(None, False, True)
    except (OSError, ValueError, UnicodeEncodeError, RecursionError):
        return _PathResolution(None, False, True)

    try:
        st_mode = os.stat(norm).st_mode
    except (OSError, ValueError, UnicodeEncodeError, RecursionError):
        return _PathResolution(None, False, True)
    if expect_dir:
        if not stat.S_ISDIR(st_mode):
            return _PathResolution(None, False, True)
    else:
        if not stat.S_ISREG(st_mode):
            return _PathResolution(None, False, True)
    return _PathResolution(norm, True, False)


def _abspath_abs_source_path_uncached(abs_path: str) -> _PathResolution:
    try:
        abs_norm = os.path.normcase(os.path.abspath(abs_path))
        if not _is_valid_source_path(abs_norm):
            return _PathResolution(None, False, True)
        return _PathResolution(abs_norm, True, False)
    except (OSError, ValueError, UnicodeEncodeError, RecursionError):
        return _PathResolution(None, False, True)


def _normalize_source_path_with_status(
    path: Any,
    captured_cwd: Optional[str] = None,
    *,
    expect_dir: bool = False,
) -> _PathResolution:
    if not _is_valid_source_path(path):
        return _PathResolution(None, False, False)
    if os.path.isabs(path):
        resolved = path
    else:
        if not _is_valid_source_path(captured_cwd) or not os.path.isabs(captured_cwd):
            return _PathResolution(None, False, False)
        resolved = os.path.join(captured_cwd, path)
    cache_key: _NormalizedPathKey = (resolved, expect_dir)
    found, cached = _normalize_abs_source_path_cached.get(cache_key)
    if found and cached is not None:
        return _PathResolution(cached, True, False)
    resolution = _normalize_abs_source_path_uncached(resolved, expect_dir=expect_dir)
    if resolution.path is not None and resolution.cacheable and not resolution.transient:
        _normalize_abs_source_path_cached.put(cache_key, resolution.path)
    return resolution


def _normalize_source_path(
    path: Any,
    captured_cwd: Optional[str] = None,
    *,
    expect_dir: bool = False,
) -> Optional[str]:
    return _normalize_source_path_with_status(path, captured_cwd, expect_dir=expect_dir).path


def _abspath_source_path_with_status(
    path: Any, captured_cwd: Optional[str] = None
) -> _PathResolution:
    if not _is_valid_source_path(path):
        return _PathResolution(None, False, False)
    if os.path.isabs(path):
        resolved = path
    else:
        if not _is_valid_source_path(captured_cwd) or not os.path.isabs(captured_cwd):
            return _PathResolution(None, False, False)
        resolved = os.path.join(captured_cwd, path)
    found, cached = _abspath_abs_source_path_cached.get(resolved)
    if found and cached is not None:
        return _PathResolution(cached, True, False)
    resolution = _abspath_abs_source_path_uncached(resolved)
    if resolution.path is not None and resolution.cacheable and not resolution.transient:
        _abspath_abs_source_path_cached.put(resolved, resolution.path)
    return resolution


def _abspath_source_path(path: Any, captured_cwd: Optional[str] = None) -> Optional[str]:
    return _abspath_source_path_with_status(path, captured_cwd).path


def _split_typed_source_candidates_with_status(
    typed_candidates: Iterable[tuple[str, bool]],
) -> tuple[_SourceSpec, bool]:
    """
    Partition validated ``(candidate_path, expect_dir)`` pairs into
    ``(file_candidates, dir_prefixes)`` using ``os.stat``.

    Returns ``(spec, uncertain_or_transient)``:
    - When ``expect_dir`` is ``True`` (for example, a package directory derived
      from ``.../__init__.py``): only ``stat.S_ISDIR(st_mode)`` is added to
      ``dir_prefixes``. Any non-directory ``os.stat`` result (such as a regular
      file or FIFO) or any ``os.stat`` exception (including
      ``FileNotFoundError`` / ``NotADirectoryError``) skips the candidate
      (adding it to neither ``dir_prefixes`` nor ``file_candidates``) and sets
      ``uncertain_or_transient = True`` so callers refuse to cache a
      potentially incomplete spec.
    - When ``expect_dir`` is ``False`` (a module source file): only
      ``stat.S_ISREG(st_mode)`` is added to ``file_candidates``. Any
      non-regular-file ``os.stat`` result (such as a directory or FIFO) skips
      the candidate (adding it to neither ``file_candidates`` nor
      ``dir_prefixes``) and sets ``uncertain_or_transient = True``. When
      ``os.stat`` raises ``FileNotFoundError`` or ``NotADirectoryError``, the
      candidate is still retained in ``file_candidates`` for current-call
      virtual/synthetic path matching while ``uncertain_or_transient`` is set
      to ``True``. Any other ``OSError`` / ``ValueError`` /
      ``UnicodeEncodeError`` / ``RecursionError`` skips the candidate and sets
      ``uncertain_or_transient = True``.
    """
    file_candidates: set[str] = set()
    dir_prefixes: list[str] = []
    seen_dirs: set[str] = set()
    uncertain_or_transient = False
    for cand, expect_dir in typed_candidates:
        if not _is_valid_source_path(cand):
            continue
        try:
            st_mode = os.stat(cand).st_mode
        except (FileNotFoundError, NotADirectoryError):
            uncertain_or_transient = True
            if not expect_dir:
                file_candidates.add(cand)
            continue
        except (OSError, ValueError, UnicodeEncodeError, RecursionError):
            uncertain_or_transient = True
            continue
        if expect_dir:
            if stat.S_ISDIR(st_mode):
                prefix = cand if cand.endswith(os.sep) else cand + os.sep
                if prefix not in seen_dirs:
                    seen_dirs.add(prefix)
                    dir_prefixes.append(prefix)
            else:
                uncertain_or_transient = True
        else:
            if stat.S_ISREG(st_mode):
                file_candidates.add(cand)
            else:
                uncertain_or_transient = True
    return (frozenset(file_candidates), tuple(dir_prefixes)), uncertain_or_transient


def _split_source_candidates_with_status(
    raw_candidates: Iterable[Optional[str]],
) -> tuple[_SourceSpec, bool]:
    """
    Backward-compatible wrapper partitioning plain candidate paths (defaulting
    to ``expect_dir=False``) into ``(file_candidates, dir_prefixes)`` using
    ``os.stat``.
    """
    typed_candidates = ((cand, False) for cand in raw_candidates if _is_valid_source_path(cand))
    return _split_typed_source_candidates_with_status(typed_candidates)


def _split_source_candidates(raw_candidates: Iterable[Optional[str]]) -> _SourceSpec:
    spec, _ = _split_source_candidates_with_status(raw_candidates)
    return spec


def _append_normalized_and_abspath_candidates(
    raw_candidates: list[tuple[str, bool]],
    path: str,
    captured_cwd: Optional[str],
    *,
    expect_dir: bool,
) -> tuple[bool, bool, Optional[str]]:
    """
    Append normalized realpath and lexical abspath ``(candidate, expect_dir)``
    pairs for ``path``.
    Returns ``(had_transient_error, all_cacheable, norm_path)``.
    """
    norm_res = _normalize_source_path_with_status(path, captured_cwd, expect_dir=expect_dir)
    if norm_res.transient or norm_res.path is None:
        return True, False, None
    raw_candidates.append((norm_res.path, expect_dir))
    abs_res = _abspath_source_path_with_status(path, captured_cwd)
    if abs_res.transient or abs_res.path is None:
        return True, False, norm_res.path
    raw_candidates.append((abs_res.path, expect_dir))
    return False, (norm_res.cacheable and abs_res.cacheable), norm_res.path


def _compute_checkpoint_source_spec(key: _CheckpointSourceKey) -> tuple[_SourceSpec, bool, bool]:
    ckpt_file, captured_cwd = key
    resolved_ckpt = _resolve_with_cwd(ckpt_file, captured_cwd)
    if resolved_ckpt is None:
        return (frozenset(), ()), False, False
    transient_error = False
    all_cacheable = True
    raw_candidates: list[tuple[str, bool]] = []
    had_transient, cand_cacheable, norm_ckpt_path = _append_normalized_and_abspath_candidates(
        raw_candidates, resolved_ckpt, captured_cwd, expect_dir=False
    )
    if had_transient:
        transient_error = True
        all_cacheable = False
    elif not cand_cacheable:
        all_cacheable = False
    resolved_is_init = os.path.basename(resolved_ckpt) == "__init__.py"
    norm_is_init = norm_ckpt_path is not None and os.path.basename(norm_ckpt_path) == "__init__.py"
    if norm_is_init or resolved_is_init:
        norm_parent: Optional[str] = (
            os.path.dirname(norm_ckpt_path) if norm_is_init and norm_ckpt_path is not None else None
        )
        resolved_parent: Optional[str] = (
            os.path.dirname(resolved_ckpt) if resolved_is_init else None
        )
        if resolved_parent and _is_valid_source_path(resolved_parent):
            (
                had_transient,
                cand_cacheable,
                norm_resolved_parent,
            ) = _append_normalized_and_abspath_candidates(
                raw_candidates, resolved_parent, captured_cwd, expect_dir=True
            )
            if had_transient:
                transient_error = True
                all_cacheable = False
            elif not cand_cacheable:
                all_cacheable = False
            if (
                norm_parent
                and _is_valid_source_path(norm_parent)
                and norm_parent != norm_resolved_parent
            ):
                try:
                    raw_resolved_parent_real: Optional[str] = os.path.normcase(
                        os.path.realpath(resolved_parent)
                    )
                except (OSError, ValueError, UnicodeEncodeError, RecursionError):
                    raw_resolved_parent_real = None
                    transient_error = True
                    all_cacheable = False
                if raw_resolved_parent_real != norm_parent:
                    had_transient, cand_cacheable, _ = _append_normalized_and_abspath_candidates(
                        raw_candidates, norm_parent, captured_cwd, expect_dir=True
                    )
                    if had_transient:
                        transient_error = True
                        all_cacheable = False
                    elif not cand_cacheable:
                        all_cacheable = False
        elif norm_parent and _is_valid_source_path(norm_parent):
            had_transient, cand_cacheable, _ = _append_normalized_and_abspath_candidates(
                raw_candidates, norm_parent, captured_cwd, expect_dir=True
            )
            if had_transient:
                transient_error = True
                all_cacheable = False
            elif not cand_cacheable:
                all_cacheable = False
    spec, split_uncertain = _split_typed_source_candidates_with_status(raw_candidates)
    if split_uncertain:
        transient_error = True
        all_cacheable = False
    return spec, all_cacheable, transient_error


def _get_checkpoint_source_spec(*, _cwd_snapshot: Optional[_CwdSnapshot] = None) -> _SourceSpec:
    ckpt_file = getattr(checkpoint_mod, "__file__", None)
    if not _is_valid_source_path(ckpt_file):
        return (frozenset(), ())
    captured_cwd: Optional[str] = None
    if not os.path.isabs(ckpt_file):
        snapshot = _cwd_snapshot if _cwd_snapshot is not None else _CwdSnapshot()
        captured_cwd = snapshot.get()
        if not _is_valid_source_path(captured_cwd) or not os.path.isabs(captured_cwd):
            return (frozenset(), ())
    key = (ckpt_file, captured_cwd)
    found, cached = _build_checkpoint_source_spec.get(key)
    if found and cached is not None:
        return cached
    spec, cacheable, transient = _compute_checkpoint_source_spec(key)
    if cacheable and not transient:
        _build_checkpoint_source_spec.put(key, spec)
    return spec


def _dynamo_disable_source_key(
    *, _cwd_snapshot: Optional[_CwdSnapshot] = None
) -> Optional[_DynamoSourceKey]:
    ckpt_file = getattr(checkpoint_mod, "__file__", None)
    norm_ckpt_file: Optional[str] = ckpt_file if _is_valid_source_path(ckpt_file) else None

    mod_files: list[Optional[str]] = []
    for mod_name in (
        "torch._dynamo.eval_frame",
        "torch._dynamo.decorators",
        "torch._dynamo.external_utils",
    ):
        mod = sys.modules.get(mod_name)
        mod_file = getattr(mod, "__file__", None) if mod is not None else None
        mod_files.append(mod_file if _is_valid_source_path(mod_file) else None)

    dynamo_mod = sys.modules.get("torch._dynamo")
    disable_fn = getattr(dynamo_mod, "disable", None) if dynamo_mod is not None else None
    disable_file: Optional[str] = None
    if type(disable_fn) is types.FunctionType:
        disable_code = getattr(disable_fn, "__code__", None)
        if type(disable_code) is types.CodeType:
            raw_disable_file = disable_code.co_filename
            if _is_valid_source_path(raw_disable_file):
                disable_file = raw_disable_file

    candidate_paths = (
        norm_ckpt_file,
        mod_files[0],
        mod_files[1],
        mod_files[2],
        disable_file,
    )
    if all(path is None for path in candidate_paths):
        return None

    captured_cwd: Optional[str] = None
    if any(path is not None and not os.path.isabs(path) for path in candidate_paths):
        snapshot = _cwd_snapshot if _cwd_snapshot is not None else _CwdSnapshot()
        captured_cwd = snapshot.get()

    return (
        norm_ckpt_file,
        mod_files[0],
        mod_files[1],
        mod_files[2],
        disable_file,
        captured_cwd,
    )


def _compute_dynamo_disable_source_spec(key: _DynamoSourceKey) -> tuple[_SourceSpec, bool, bool]:
    (
        ckpt_file,
        eval_frame_file,
        decorators_file,
        external_utils_file,
        disable_file,
        captured_cwd,
    ) = key
    transient_error = False
    all_cacheable = True
    raw_candidates: list[tuple[str, bool]] = []
    for mod_file in (eval_frame_file, decorators_file, external_utils_file, disable_file):
        resolved_mod = _resolve_with_cwd(mod_file, captured_cwd) if mod_file is not None else None
        if resolved_mod is not None:
            had_transient, cand_cacheable, _ = _append_normalized_and_abspath_candidates(
                raw_candidates, resolved_mod, captured_cwd, expect_dir=False
            )
            if had_transient:
                transient_error = True
                all_cacheable = False
            elif not cand_cacheable:
                all_cacheable = False
    resolved_ckpt = _resolve_with_cwd(ckpt_file, captured_cwd) if ckpt_file is not None else None
    if resolved_ckpt is not None:
        real_ckpt_res = _normalize_source_path_with_status(
            resolved_ckpt, captured_cwd, expect_dir=False
        )
        if real_ckpt_res.transient or real_ckpt_res.path is None:
            transient_error = True
            all_cacheable = False
        else:
            if not real_ckpt_res.cacheable:
                all_cacheable = False
            abs_ckpt_res = _abspath_source_path_with_status(resolved_ckpt, captured_cwd)
            if abs_ckpt_res.transient or abs_ckpt_res.path is None:
                transient_error = True
                all_cacheable = False
            else:
                if not abs_ckpt_res.cacheable:
                    all_cacheable = False
                bases: set[Path] = {
                    Path(resolved_ckpt).parent.parent,
                    Path(real_ckpt_res.path).parent.parent,
                    Path(abs_ckpt_res.path).parent.parent,
                }
                for base in bases:
                    for rel in (
                        ("_dynamo", "eval_frame.py"),
                        ("_dynamo", "decorators.py"),
                        ("_dynamo", "external_utils.py"),
                    ):
                        cand = str(base.joinpath(*rel))
                        (
                            had_transient,
                            cand_cacheable,
                            _,
                        ) = _append_normalized_and_abspath_candidates(
                            raw_candidates, cand, captured_cwd, expect_dir=False
                        )
                        if had_transient:
                            transient_error = True
                            all_cacheable = False
                        elif not cand_cacheable:
                            all_cacheable = False
    spec, split_uncertain = _split_typed_source_candidates_with_status(raw_candidates)
    if split_uncertain:
        transient_error = True
        all_cacheable = False
    return spec, all_cacheable, transient_error


def _get_dynamo_disable_source_spec(*, _cwd_snapshot: Optional[_CwdSnapshot] = None) -> _SourceSpec:
    key = _dynamo_disable_source_key(_cwd_snapshot=_cwd_snapshot)
    if key is None:
        return (frozenset(), ())
    found, cached = _build_dynamo_disable_source_spec.get(key)
    if found and cached is not None:
        return cached
    spec, cacheable, transient = _compute_dynamo_disable_source_spec(key)
    if cacheable and not transient:
        _build_dynamo_disable_source_spec.put(key, spec)
    return spec


def _matches_source_file(
    co_filename: Any,
    file_candidates: frozenset[str],
    dir_prefixes: tuple[str, ...],
    *,
    _cwd_snapshot: Optional[_CwdSnapshot] = None,
) -> bool:
    if not _is_valid_source_path(co_filename):
        return False
    cwd: Optional[str] = None
    if not os.path.isabs(co_filename):
        snapshot = _cwd_snapshot if _cwd_snapshot is not None else _CwdSnapshot()
        cwd = snapshot.get()
        if not _is_valid_source_path(cwd) or not os.path.isabs(cwd):
            return False
    norm_res = _normalize_source_path_with_status(co_filename, cwd, expect_dir=False)
    if norm_res.transient:
        return False
    abs_res = _abspath_source_path_with_status(co_filename, cwd)
    if abs_res.transient:
        return False
    norm_real = norm_res.path
    norm_abs = abs_res.path
    if norm_real is None and norm_abs is None:
        return False
    if (norm_real is not None and norm_real in file_candidates) or (
        norm_abs is not None and norm_abs in file_candidates
    ):
        return True
    for prefix in dir_prefixes:
        if (norm_real is not None and norm_real.startswith(prefix)) or (
            norm_abs is not None and norm_abs.startswith(prefix)
        ):
            return True
    return False


def _is_recomputation_pack_hook(fn: Any, *, _cwd_snapshot: Optional[_CwdSnapshot] = None) -> bool:
    """
    Return ``True`` only if ``fn`` is an authentic Python function defined in
    ``torch.utils.checkpoint`` for ``_recomputation_hook``'s ``pack_hook``
    (verifying exact ``types.FunctionType``, exact ``str`` ``__module__`` and
    ``__qualname__``, exact ``types.CodeType`` ``__code__``, ``co_name``, and
    ``co_filename`` so ``@functools.wraps`` spoofs, dead ``weakref.proxy``
    metadata attributes, or custom ``str`` subclasses are rejected without
    inspecting their closure or dereferencing proxies).
    """
    if type(fn) is not types.FunctionType:
        return False
    module = getattr(fn, "__module__", None)
    if type(module) is not str or module != "torch.utils.checkpoint":
        return False
    qualname = getattr(fn, "__qualname__", None)
    if type(qualname) is not str or "_recomputation_hook" not in qualname:
        return False
    code = getattr(fn, "__code__", None)
    if type(code) is not types.CodeType:
        return False
    co_name = code.co_name
    if type(co_name) is not str or co_name != "pack_hook":
        return False
    co_filename = code.co_filename
    if not _is_valid_source_path(co_filename):
        return False
    cwd_snapshot = _cwd_snapshot if _cwd_snapshot is not None else _CwdSnapshot()
    checkpoint_files, checkpoint_dirs = _get_checkpoint_source_spec(_cwd_snapshot=cwd_snapshot)
    return _matches_source_file(
        co_filename, checkpoint_files, checkpoint_dirs, _cwd_snapshot=cwd_snapshot
    )


def _is_torch_dynamo_disable_wrapper(
    fn: Any, *, _cwd_snapshot: Optional[_CwdSnapshot] = None
) -> bool:
    """
    Return ``True`` only if ``fn`` is an authentic PyTorch
    ``@torch._dynamo.disable`` wrapper function (as applied to
    ``_recomputation_hook.pack_hook`` in PyTorch 2.12+).
    """
    if type(fn) is not types.FunctionType:
        return False
    if getattr(fn, "_torchdynamo_disable", False) is not True:
        return False
    code = getattr(fn, "__code__", None)
    if type(code) is not types.CodeType:
        return False
    co_filename = code.co_filename
    if not _is_valid_source_path(co_filename):
        return False
    cwd_snapshot = _cwd_snapshot if _cwd_snapshot is not None else _CwdSnapshot()
    dynamo_files, dynamo_dirs = _get_dynamo_disable_source_spec(_cwd_snapshot=cwd_snapshot)
    return _matches_source_file(co_filename, dynamo_files, dynamo_dirs, _cwd_snapshot=cwd_snapshot)


def _extract_recompute_frame_and_gid(
    pack_hook: Any, *, _cwd_snapshot: Optional[_CwdSnapshot] = None
) -> Optional[tuple[Any, Any]]:
    """
    If ``pack_hook`` is PyTorch's ``_recomputation_hook`` pack function (including
    the ``@torch._dynamo.disable`` wrapper in PyTorch 2.12+), extract
    ``(target_frame, gid)`` from its closure freevars. Returns ``None`` if
    ``pack_hook`` is not an authentic PyTorch function or its closure layout
    cannot be authenticated.
    """
    cwd_snapshot = _cwd_snapshot if _cwd_snapshot is not None else _CwdSnapshot()
    if not (
        _is_recomputation_pack_hook(pack_hook, _cwd_snapshot=cwd_snapshot)
        or _is_torch_dynamo_disable_wrapper(pack_hook, _cwd_snapshot=cwd_snapshot)
    ):
        return None
    checkpoint_files, checkpoint_dirs = _get_checkpoint_source_spec(_cwd_snapshot=cwd_snapshot)
    target_fn: Any = pack_hook
    for _ in range(3):
        if type(target_fn) is not types.FunctionType:
            return None
        code = getattr(target_fn, "__code__", None)
        if type(code) is not types.CodeType:
            return None
        co_filename = code.co_filename
        if not _is_valid_source_path(co_filename):
            return None
        closure = target_fn.__closure__
        if closure:
            freevars = dict(zip(code.co_freevars, closure))
            frame_ref_cell = freevars.get("target_frame_ref")
            gid_cell = freevars.get("gid")
            if frame_ref_cell is not None and gid_cell is not None:
                if not _matches_source_file(
                    co_filename,
                    checkpoint_files,
                    checkpoint_dirs,
                    _cwd_snapshot=cwd_snapshot,
                ):
                    return None
                try:
                    frame_ref = frame_ref_cell.cell_contents
                    gid = gid_cell.cell_contents
                except ValueError:
                    return None
                if type(frame_ref) is weakref.ReferenceType:
                    return (frame_ref(), gid)
                return None

        # Unwrap only authenticated PyTorch @torch._dynamo.disable wrappers
        # (PyTorch 2.12+). Never inspect __closure__ of unverified callables.
        if not _is_torch_dynamo_disable_wrapper(target_fn, _cwd_snapshot=cwd_snapshot):
            return None
        wrapped = getattr(target_fn, "__wrapped__", None)
        if type(wrapped) is not types.FunctionType or not _is_recomputation_pack_hook(
            wrapped, _cwd_snapshot=cwd_snapshot
        ):
            return None
        fn_cell = dict(zip(code.co_freevars, closure or ())).get("fn")
        if fn_cell is None:
            return None
        try:
            closure_fn = fn_cell.cell_contents
        except ValueError:
            return None
        if type(closure_fn) is not types.FunctionType or closure_fn is not wrapped:
            return None
        target_fn = closure_fn
    return None


def _is_active_recomputation_pack_hook(
    fn: Any, *, _cwd_snapshot: Optional[_CwdSnapshot] = None
) -> bool:
    """
    Return ``True`` only if ``fn`` is PyTorch's ``_recomputation_hook`` pack
    function and its captured checkpoint frame is alive and still actively
    recomputing (``not target_frame.is_recomputed.get(gid, False)``).

    Fails closed (returns ``False``) when closure introspection cannot extract
    ``(target_frame, gid)``, when ``target_frame`` has been garbage-collected,
    or when recomputation for ``gid`` has already completed.
    """
    extracted = _extract_recompute_frame_and_gid(fn, _cwd_snapshot=_cwd_snapshot)
    if extracted is None:
        return False
    target_frame, gid = extracted
    if target_frame is None:
        return False
    is_recomputed = getattr(target_frame, "is_recomputed", None)
    if type(is_recomputed) not in (dict, defaultdict):
        return False
    recomputed_map = cast(Mapping[Any, Any], is_recomputed)
    try:
        return not bool(recomputed_map.get(gid, False))
    except Exception:
        return False


def _is_in_non_reentrant_ac_recomputation() -> bool:
    """
    Return ``True`` when executing inside a non-reentrant
    ``torch.utils.checkpoint.checkpoint(..., use_reentrant=False)``
    recomputation pass on the current thread (including under ``torch.compile``
    or when nested inner checkpoints or custom ``saved_tensors_hooks`` sit
    above an active PyTorch ``_recomputation_hook`` on the current thread's
    saved-tensors hook stack).
    """
    autograd_c = getattr(torch._C, "_autograd", None)
    if autograd_c is None or not autograd_c._saved_tensors_hooks_is_enabled():
        return False

    top_hooks = autograd_c._top_saved_tensors_default_hooks(False)
    if top_hooks is None:
        return False

    cwd_snapshot = _CwdSnapshot()
    if _is_active_recomputation_pack_hook(top_hooks[0], _cwd_snapshot=cwd_snapshot):
        return True

    # If a nested checkpoint (`_checkpoint_hook`) or a custom `saved_tensors_hooks`
    # wrapper sits above an outer `_recomputation_hook`, inspect the remaining active
    # hooks on the current thread's stack and restore them in place.
    if hasattr(autograd_c, "_pop_saved_tensors_default_hooks") and hasattr(
        autograd_c, "_push_saved_tensors_default_hooks"
    ):
        popped: list[tuple[Any, Any]] = []
        found = False
        try:
            while True:
                hooks = autograd_c._top_saved_tensors_default_hooks(False)
                if hooks is None:
                    break
                if _is_active_recomputation_pack_hook(hooks[0], _cwd_snapshot=cwd_snapshot):
                    found = True
                    break
                popped.append(hooks)
                autograd_c._pop_saved_tensors_default_hooks()
        finally:
            for hooks in reversed(popped):
                autograd_c._push_saved_tensors_default_hooks(*hooks)
        if found:
            return True

    return False


def _iter_sac_op_entries(op_entries: Any) -> Iterator[Any]:
    if isinstance(op_entries, Mapping):
        yield from op_entries.values()
    elif isinstance(op_entries, (list, tuple, set, frozenset)):
        yield from op_entries


def _is_non_empty_strided_tensor(tensor: torch.Tensor) -> bool:
    """
    Return ``True`` if ``tensor`` has strided layout and at least one element,
    inspecting layout and numel under ``torch._C._DisableTorchDispatch`` so
    active SAC dispatch modes are not mutated.
    """
    raw_disable_dispatch: Any = getattr(torch._C, "_DisableTorchDispatch", None)
    if callable(raw_disable_dispatch):
        with raw_disable_dispatch():
            return tensor.layout == torch.strided and tensor.numel() > 0
    return tensor.layout == torch.strided and tensor.numel() > 0


def _extract_backing_tensors(tensor: torch.Tensor) -> list[torch.Tensor]:
    """
    Return all unique backing ``torch.Tensor`` objects (values, indices,
    offsets, lengths) of a non-strided or nested/jagged tensor without
    triggering TorchDispatch (caller must hold
    ``torch._C._DisableTorchDispatch``).
    """
    extracted: list[torch.Tensor] = []
    seen_ids: set[int] = set()

    def _add(candidate: Any) -> bool:
        if isinstance(candidate, torch.Tensor):
            cid = id(candidate)
            if cid not in seen_ids:
                seen_ids.add(cid)
                extracted.append(candidate)
            return True
        return False

    def _try_attr(name: str) -> bool:
        try:
            attr = getattr(tensor, name, None)
        except (RuntimeError, AttributeError, NotImplementedError, TypeError):
            return False
        if isinstance(attr, torch.Tensor):
            return _add(attr)
        if callable(attr):
            try:
                val = attr()
            except (RuntimeError, AttributeError, NotImplementedError, TypeError):
                return False
            return _add(val)
        return False

    layout = tensor.layout
    sparse_csr_layout = getattr(torch, "sparse_csr", None)
    sparse_csc_layout = getattr(torch, "sparse_csc", None)
    sparse_bsr_layout = getattr(torch, "sparse_bsr", None)
    sparse_bsc_layout = getattr(torch, "sparse_bsc", None)
    sparse_coo_layout = getattr(torch, "sparse_coo", None)
    jagged_layout = getattr(torch, "jagged", None)
    sparse_compressed_layouts = tuple(
        lay
        for lay in (
            sparse_csr_layout,
            sparse_csc_layout,
            sparse_bsr_layout,
            sparse_bsc_layout,
        )
        if lay is not None
    )

    if sparse_compressed_layouts and layout in sparse_compressed_layouts:
        if not _try_attr("values"):
            _try_attr("_values")
        if layout in (sparse_csr_layout, sparse_bsr_layout):
            _try_attr("crow_indices")
            _try_attr("col_indices")
        else:
            _try_attr("ccol_indices")
            _try_attr("row_indices")
    elif sparse_coo_layout is not None and layout == sparse_coo_layout:
        if not _try_attr("_values"):
            _try_attr("values")
        if not _try_attr("_indices"):
            _try_attr("indices")
    elif tensor.is_nested or (jagged_layout is not None and layout == jagged_layout):
        if not _try_attr("_values"):
            _try_attr("values")
        if not _try_attr("_offsets"):
            _try_attr("offsets")
        _try_attr("_lengths")
    else:
        if not _try_attr("_values"):
            _try_attr("values")
        if not _try_attr("_indices"):
            _try_attr("indices")
        _try_attr("_offsets")
        _try_attr("_lengths")

    return extracted


def _value_aliases_storage(val: Any, output: torch.Tensor) -> bool:
    """
    Recursively inspect ``val`` (including nested ``_VersionWrapper``, ``list``,
    ``tuple``, ``set``, ``frozenset``, ``Mapping``, and backing tensors of
    non-strided or nested/jagged SAC entries such as sparse compressed
    ``CSR``/``CSC``/``BSR``/``BSC`` values and indices, ``COO`` values and
    indices, or jagged/nested ``_values`` and ``_offsets``/``_lengths``) and
    return ``True`` if any leaf tensor aliases ``output``'s underlying storage.

    Uses ``torch._C._is_alias_of`` under ``torch._C._DisableTorchDispatch``
    rather than ``untyped_storage()`` so unrelated sparse or other non-strided
    cached tensors never raise ``NotImplementedError`` and active SAC dispatch
    state is not mutated.
    """
    raw_alias_of: Any = getattr(torch._C, "_is_alias_of", None)
    if not callable(raw_alias_of):
        return False
    is_alias_of: Callable[..., bool] = raw_alias_of
    raw_disable_dispatch: Any = getattr(torch._C, "_DisableTorchDispatch", None)
    disable_dispatch: Optional[Callable[[], Any]] = (
        raw_disable_dispatch if callable(raw_disable_dispatch) else None
    )
    strided_layout: Any = getattr(torch, "strided", None)

    def _scan(stack: list[Any]) -> bool:
        visited: dict[int, Any] = {}
        while stack:
            cur = stack.pop()
            if _VersionWrapper is not None and isinstance(cur, _VersionWrapper):
                obj_id = id(cur)
                if obj_id in visited:
                    continue
                visited[obj_id] = cur
                stack.append(cur.val)
                continue
            if isinstance(cur, torch.Tensor):
                obj_id = id(cur)
                if obj_id in visited:
                    continue
                visited[obj_id] = cur
                if is_alias_of(cur, output):
                    return True
                if (strided_layout is None or cur.layout != strided_layout) or cur.is_nested:
                    for sub in _extract_backing_tensors(cur):
                        stack.append(sub)
                continue
            if isinstance(cur, (tuple, list, set, frozenset, Mapping)):
                obj_id = id(cur)
                if obj_id in visited:
                    continue
                visited[obj_id] = cur
                if isinstance(cur, Mapping):
                    stack.extend(cur.values())
                else:
                    stack.extend(cur)
        return False

    if disable_dispatch is not None:
        with disable_dispatch():
            return _scan([val])
    return _scan([val])


def _is_storage_cached_by_sac(output: torch.Tensor) -> bool:
    """
    Return ``True`` if an active selective-activation-checkpoint (SAC) caching
    dispatch mode holds a tensor (or nested view/pytree leaf) aliasing
    ``output``'s underlying storage. Supports both PyTorch 2.10–2.12 (``list``
    op caches) and PyTorch 2.13 (``dict`` op caches), including sparse and
    jagged/nested cached tensors.
    """
    if _CachingTorchDispatchMode is None or _get_current_dispatch_mode_stack is None:
        return False
    for mode in _get_current_dispatch_mode_stack():
        if isinstance(mode, _CachingTorchDispatchMode):
            for op_entries in _iter_sac_op_entries(mode.storage):
                for entry in _iter_sac_op_entries(op_entries):
                    if _value_aliases_storage(entry, output):
                        return True
    return False


@_torch_compile_disable
def _get_discard_and_hook_plan(
    checkpoint_obj: "OutputDiscardCheckpoint",
    outputs: Optional[tuple[torch.Tensor, ...]],
) -> tuple[bool, bool, list[bool]]:
    """
    Return ``(preserve_all_storages, skip_hook_registration, discard_flags)``.

    Storage preservation and backward-hook registration are fully decoupled:
    - While inside any outer :class:`OutputDiscardCheckpoint` ``_recompute()``
      callback or an outer non-reentrant ``torch.utils.checkpoint``
      recomputation pass, output storages are preserved rather than resized
      to 0.
    - Backward-hook registration is skipped *only* when re-entering this same
      instance's own ``_recompute()`` callback (``id(checkpoint_obj) in active_ids``).
      Fresh or independent :class:`OutputDiscardCheckpoint` instances created
      during outer non-reentrant recomputation (e.g. PyTorch Rule 6
      ``torch.autograd.grad`` inside ``checkpoint`` or a recomputed graph
      returned for outer backward), ``checkpoint(..., use_reentrant=True)``
      backward, or an independent outer :class:`OutputDiscardCheckpoint` still
      register their required backward recompute hook.
    """
    active_ids: set[int] = getattr(_RECOMPUTE_STATE, "active_odc_ids", set())
    in_any_odc_recompute = bool(active_ids)
    in_self_recompute = id(checkpoint_obj) in active_ids
    in_non_reentrant_ac_recomp = _is_in_non_reentrant_ac_recomputation()
    preserve_all_storages = in_any_odc_recompute or in_non_reentrant_ac_recomp
    skip_hook = in_self_recompute
    if skip_hook:
        return True, True, []
    if outputs is None:
        return preserve_all_storages, False, []
    if preserve_all_storages:
        return True, False, [False] * len(outputs)
    return False, False, [not _is_storage_cached_by_sac(output) for output in outputs]


def _collect_tensor_outputs(outputs: Any) -> tuple[torch.Tensor, ...]:
    """Normalize ``fn`` outputs to a flat tuple of tensors, rejecting non-tensor outputs."""
    items = outputs if isinstance(outputs, (tuple, list)) else (outputs,)
    if not all(isinstance(out, torch.Tensor) for out in items):
        raise TypeError(
            "OutputDiscardCheckpoint only supports tensor outputs or tuple/list of tensors."
        )
    return tuple(items)


class _OutputDiscardCheckpointFunction(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        run_function: Callable[..., Any],
        checkpoint_obj: "OutputDiscardCheckpoint",
        *args: Any,
    ):
        with torch.no_grad():
            outputs = run_function(*args)

        arg_is_tensor = tuple(isinstance(arg, torch.Tensor) for arg in args)
        tensor_args = tuple(
            cast(torch.Tensor, arg) for arg in args if isinstance(arg, torch.Tensor)
        )
        non_tensor_args = tuple(arg for arg in args if not isinstance(arg, torch.Tensor))
        ctx.save_for_backward(*detach_variable(tensor_args))
        ctx.arg_is_tensor = arg_is_tensor
        ctx.non_tensor_args = non_tensor_args
        checkpoint_obj._ctx = ctx

        if isinstance(outputs, list):
            return tuple(outputs)
        return outputs

    @staticmethod
    def backward(ctx, *grad_outputs):  # type: ignore[override]
        if not hasattr(ctx, "inputs") or not hasattr(ctx, "outputs"):
            raise RuntimeError(
                "Recomputed tensors are not set. "
                "Call discard_output_and_register_recompute() during forward."
            )
        if ctx.inputs is None or ctx.outputs is None:
            raise RuntimeError(
                "Recomputed tensors are missing. "
                "Make sure backward hook triggers before consumers need them."
            )

        outputs = cast(tuple[torch.Tensor, ...], ctx.outputs)
        grad_outputs_tensors = cast(tuple[torch.Tensor, ...], grad_outputs)
        torch.autograd.backward(outputs, grad_outputs_tensors)

        tensor_inputs = cast(tuple[torch.Tensor, ...], ctx.inputs)
        tensor_input_iter = iter(tensor_inputs)
        grads: list[Optional[torch.Tensor]] = []
        for is_tensor in cast(tuple[bool, ...], ctx.arg_is_tensor):
            if is_tensor:
                inp = next(tensor_input_iter)
                grads.append(inp.grad)
            else:
                grads.append(None)

        ctx.outputs = None
        ctx.inputs = None
        return (None, None) + tuple(grads)


@beta_feature
class OutputDiscardCheckpoint:
    """
    A Megatron-style output-discard checkpoint utility.

    - Forward runs under ``no_grad`` via a custom autograd Function.
    - Output storage can be discarded after downstream forward.
    - Backward hook recomputes outputs, then shares storage back into the
      original output tensor objects without triggering autograd version errors.

    Usage:

    .. code-block:: python

        # ``submodule`` is the layer whose activations you want to discard
        # to save memory. ``next_layer`` is the downstream consumer.
        ckpt = OutputDiscardCheckpoint()

        # 1. Forward through the checkpointed submodule under no_grad.
        y = ckpt.checkpoint(submodule, x)

        # 2. Run the downstream forward; it reads ``y`` while its storage
        #    is still allocated.
        z = next_layer(y)

        # 3. Free ``y``'s storage and register a backward hook on a tensor
        #    whose ``register_hook`` fires before any consumer of ``y``
        #    needs it in backward. Typically pass the immediate downstream
        #    output (``z`` here): when autograd computes ``z``'s grad, the
        #    hook recomputes ``submodule`` and rebinds ``y``'s storage in
        #    place so the original tensor object is usable again.
        ckpt.discard_output_and_register_recompute(z)

        # 4. Normal backward. The hook fires automatically.
        z.sum().backward()

    Picking ``hook_tensor``: it must (a) require grad, and (b) sit in the
    autograd graph downstream of ``y`` so that its hook runs before any
    saved-tensor reference to ``y`` is dereferenced during backward. The
    output of the layer that immediately consumes ``y`` is the safe default.

    .. warning::
        This is a beta utility with limitations the recompute does not yet
        handle:

        - **RNG state** is not saved or restored, so the recompute is only
          correct for deterministic checkpointed regions (no dropout or other
          stochastic ops inside ``fn``).
        - **Autocast / AMP context** is not captured, so the recompute runs
          under whatever autocast state is active during backward rather than
          the state used in the original forward.
        - **No-grad inputs**: recompute only restores storage and produces
          grads when ``hook_tensor`` requires grad. If it does not, the
          output storage is discarded but no hook is registered, so this is
          only safe when recompute is arranged by other means.
        - **Fresh dense strided output storage**: ``fn`` must return newly
          allocated dense strided output storage rather than a direct view of
          an input tensor (such as ``x.t()``, ``x[1:, ::2]``, or a jagged
          tensor wrapping an input's ``values()``). Views of newly allocated
          outputs (such as transposes or slices of ``fn``'s own output) are
          safe, whereas returning a direct view of an input aliases the input's
          storage and can resize the input's storage to 0 on discard. Returning
          sparse or nested/jagged tensors directly from ``fn`` is not supported
          (and is restricted by PyTorch autograd on baseline); SAC's sparse and
          nested/jagged support only covers detecting aliases in an outer SAC
          cache (``_is_storage_cached_by_sac`` / ``_value_aliases_storage``)
          against dense strided outputs.
        - **Single-use per pass**: each :class:`OutputDiscardCheckpoint`
          instance tracks a single active forward/backward pass; reusing the
          same instance across concurrent live graphs (such as an outer forward
          and its recomputation pass) or calling backward with
          ``retain_graph=True`` is not supported.

        Use it only where these assumptions hold.
    """

    def __init__(self):
        self.run_function: Optional[Callable[..., Any]] = None
        self._ctx: Optional[Any] = None
        self.outputs: Optional[tuple[torch.Tensor, ...]] = None
        self._hook_handle: Optional[torch.utils.hooks.RemovableHandle] = None
        self._recomputed: bool = False

    def checkpoint(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """
        Run ``fn(*args, **kwargs)`` under ``no_grad`` and record the inputs so
        that backward can recompute. Returns the forward outputs (the same
        structure ``fn`` would normally return).

        :param fn: The callable / submodule to checkpoint.
        :param args: Positional arguments forwarded to ``fn``. Tensor args are
            saved for recompute; non-tensor args are stashed verbatim.
        :param kwargs: Keyword arguments forwarded to ``fn`` on both the
            initial call and the recompute.

        :returns: Whatever ``fn`` returns — a single tensor or a tuple/list of
            tensors. Lists are normalized to tuples.
        """
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

        if kwargs:

            def run_function(*inner_args: Any) -> Any:
                return fn(*inner_args, **kwargs)

        else:
            run_function = fn

        self.run_function = run_function
        outputs = _OutputDiscardCheckpointFunction.apply(run_function, self, *args)
        self.outputs = _collect_tensor_outputs(outputs)
        self._recomputed = False
        return outputs

    def discard_output_and_register_recompute(self, hook_tensor: torch.Tensor):
        """
        Free the storage of every output returned by :meth:`checkpoint` and
        register a backward hook on ``hook_tensor`` that will recompute the
        forward pass and rebind the freed storage.

        :param hook_tensor: A tensor downstream of the checkpoint outputs whose
            ``register_hook`` is used to schedule recompute during backward. It
            must require grad. If it does not, storage is discarded but no
            hook is registered — only safe if you have arranged recompute by
            other means.
        """
        preserve_all_storages, skip_hook, discard_flags = _get_discard_and_hook_plan(
            self, self.outputs
        )
        if skip_hook:
            # Re-entering this same instance's own _recompute() callback:
            # preserve output storage and do not overwrite its registered hook.
            return

        if self.outputs is None:
            if preserve_all_storages and self._recomputed:
                # A nested inner checkpoint re-invoked its consumer during
                # recomputation with an outer instance that already completed
                # its own recomputation earlier in this backward pass.
                return
            raise RuntimeError("No checkpoint outputs found. Call checkpoint() first.")

        if not preserve_all_storages:
            for output, should_discard in zip(self.outputs, discard_flags):
                if should_discard and _is_non_empty_strided_tensor(output):
                    output.untyped_storage().resize_(0)

        if hook_tensor.requires_grad:
            self._hook_handle = hook_tensor.register_hook(self._recompute)

    def _recompute(self, grad: torch.Tensor) -> torch.Tensor:
        if self._ctx is None:
            return grad
        if self.run_function is None:
            raise RuntimeError("Invalid state: missing run_function.")
        if self.outputs is None:
            raise RuntimeError("Invalid state: missing forward outputs.")

        ctx = self._ctx
        saved_tensors = tuple(cast(tuple[torch.Tensor, ...], ctx.saved_tensors))
        tensor_iter = iter(saved_tensors)
        non_tensor_iter = iter(cast(tuple[Any, ...], ctx.non_tensor_args))

        recompute_args: list[Any] = []
        recompute_tensor_inputs: list[torch.Tensor] = []
        for is_tensor in cast(tuple[bool, ...], ctx.arg_is_tensor):
            if is_tensor:
                src = next(tensor_iter)
                inp = src.detach()
                inp.requires_grad_(src.requires_grad)
                recompute_args.append(inp)
                recompute_tensor_inputs.append(inp)
            else:
                recompute_args.append(next(non_tensor_iter))

        with _recompute_context(self), torch.enable_grad():
            recompute_outputs = self.run_function(*recompute_args)
        recompute_outputs_tensors = _collect_tensor_outputs(recompute_outputs)

        if len(recompute_outputs_tensors) != len(self.outputs):
            raise RuntimeError(
                "Recomputed output count does not match original output count: "
                f"{len(recompute_outputs_tensors)} != {len(self.outputs)}"
            )

        for output, recomputation_output in zip(self.outputs, recompute_outputs_tensors):
            if _is_non_empty_strided_tensor(output) and _is_non_empty_strided_tensor(
                recomputation_output
            ):
                _SHARED_STORAGE_LOADER.share(output, recomputation_output)

        ctx.outputs = recompute_outputs_tensors
        ctx.inputs = tuple(recompute_tensor_inputs)

        self.outputs = None
        self._ctx = None
        self._recomputed = True
        return grad

    def clear(self):
        """
        Remove any registered backward hook and drop references to the saved
        forward state. Call this if you abandon a checkpoint before backward
        (for example, in eval branches that take a different code path).
        """
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None
        self.run_function = None
        self._ctx = None
        self.outputs = None
        self._recomputed = False
