"""Bounded regular-file I/O, symlink/FIFO rejection, and private state directories."""
from __future__ import annotations

import errno
import json
import os
import stat
from pathlib import Path

DEFAULT_MAX_FILE_BYTES = 150_000_000
_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_BASE_FLAGS = os.O_RDONLY | _NONBLOCK
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_DIR_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | _NOFOLLOW
_CHUNK_BYTES = 65_536


def _reject_json_constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


def open_regular_fd(path, *, max_bytes=DEFAULT_MAX_FILE_BYTES, follow_symlinks=False, check_file_size=True):
    """Open an existing regular file non-blockingly without following symlinks by default."""
    flags = _BASE_FLAGS if follow_symlinks else (_BASE_FLAGS | _NOFOLLOW)
    fd = os.open(os.fspath(path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, "not a regular file", os.fspath(path))
        if check_file_size and max_bytes is not None and st.st_size > max_bytes:
            raise ValueError("file exceeds max_file_bytes")
        return fd, st
    except BaseException:
        os.close(fd)
        raise


def read_regular_bytes_with_stat(path, *, max_bytes=DEFAULT_MAX_FILE_BYTES, follow_symlinks=False):
    """Read a regular file up to max_bytes and return (bytes, fstat)."""
    fd, st = open_regular_fd(path, max_bytes=max_bytes, follow_symlinks=follow_symlinks)
    try:
        chunks = []
        total = 0
        while True:
            to_read = _CHUNK_BYTES if max_bytes is None else min(_CHUNK_BYTES, max_bytes - total + 1)
            chunk = os.read(fd, to_read)
            if not chunk:
                break
            total += len(chunk)
            if max_bytes is not None and total > max_bytes:
                raise ValueError("file exceeds max_file_bytes")
            chunks.append(chunk)
        return b"".join(chunks), st
    finally:
        os.close(fd)


def read_regular_bytes(path, *, max_bytes=DEFAULT_MAX_FILE_BYTES, follow_symlinks=False):
    data, _ = read_regular_bytes_with_stat(path, max_bytes=max_bytes, follow_symlinks=follow_symlinks)
    return data


def read_regular_text(path, *, max_bytes=DEFAULT_MAX_FILE_BYTES, encoding="utf-8", follow_symlinks=False):
    return read_regular_bytes(path, max_bytes=max_bytes, follow_symlinks=follow_symlinks).decode(encoding)


def read_regular_json(path, *, max_bytes=DEFAULT_MAX_FILE_BYTES, follow_symlinks=False):
    return json.loads(
        read_regular_text(path, max_bytes=max_bytes, follow_symlinks=follow_symlinks),
        parse_constant=_reject_json_constant,
    )


def split_lines(text):
    """Split newline-delimited records on LF or CRLF only.

    JSON strings may contain raw U+2028, U+2029 or U+0085. str.splitlines()
    also breaks on those, which corrupts otherwise valid JSON Lines records.
    """
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    return [line[:-1] if line.endswith("\r") else line for line in lines]


def read_regular_lines_prefix(path, max_lines, *, max_bytes=DEFAULT_MAX_FILE_BYTES, encoding="utf-8", check_file_size=True):
    """Read up to max_lines lines from a regular file, bounded by max_bytes."""
    fd, st = open_regular_fd(path, max_bytes=max_bytes, follow_symlinks=False, check_file_size=check_file_size)
    try:
        buf = bytearray()
        newlines = 0
        total = 0
        while newlines < max_lines:
            to_read = _CHUNK_BYTES if max_bytes is None else min(_CHUNK_BYTES, max_bytes - total + 1)
            chunk = os.read(fd, to_read)
            if not chunk:
                break
            total += len(chunk)
            if max_bytes is not None and total > max_bytes:
                raise ValueError("file exceeds max_file_bytes")
            newlines += chunk.count(b"\n")
            buf.extend(chunk)
        if not buf:
            return [], st
        if newlines >= max_lines:
            raw_lines = bytes(buf).split(b"\n", max_lines)[:max_lines]
            return [line.rstrip(b"\r").decode(encoding) for line in raw_lines], st
        return split_lines(bytes(buf).decode(encoding))[:max_lines], st
    finally:
        os.close(fd)


def ensure_private_dir(path):
    """Create or verify a non-symlink directory and tighten permissions to 0o700."""
    p = Path(path)
    try:
        fd = os.open(os.fspath(p), _DIR_FLAGS)
    except FileNotFoundError:
        p.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(os.fspath(p), _DIR_FLAGS)
    try:
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode):
            raise NotADirectoryError(errno.ENOTDIR, "state path is not a directory", os.fspath(p))
        os.fchmod(fd, 0o700)
    finally:
        os.close(fd)
    return p


def open_lock_file(path):
    """Open a private regular lock file with mode 0o600, O_NOFOLLOW, and O_NONBLOCK."""
    fd = os.open(os.fspath(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND | _NOFOLLOW | _NONBLOCK, 0o600)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, "lock path is not a regular file", os.fspath(path))
        os.fchmod(fd, 0o600)
    except BaseException:
        os.close(fd)
        raise
    return os.fdopen(fd, "a")


def static_glob_prefix(pattern):
    """Return the longest literal path prefix before any glob metacharacter."""
    expanded = Path(os.path.expanduser(pattern))
    parts = []
    for part in expanded.parts:
        if any(ch in part for ch in "*?["):
            break
        parts.append(part)
    return Path(*parts) if parts else Path(".")


def has_symlink_under(path, base):
    """Return True if path itself or any component strictly below base is a symlink."""
    p = Path(path)
    try:
        if stat.S_ISLNK(os.lstat(p).st_mode):
            return True
    except OSError:
        return True
    base = Path(base)
    try:
        rel = p.relative_to(base)
    except ValueError:
        return True
    cur = base
    for part in rel.parts[:-1]:
        cur = cur / part
        try:
            if stat.S_ISLNK(os.lstat(cur).st_mode):
                return True
        except OSError:
            return True
    return False
