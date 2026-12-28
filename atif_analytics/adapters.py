"""Canonical ATIF adapters. Vendor files are local inputs, never public outputs."""
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import stat
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from .safe_io import DEFAULT_MAX_FILE_BYTES, open_regular_fd, read_regular_json, read_regular_text, split_lines

FORMATS=("atif","claude-history","claude-session","claude-stream","codex-session","pi-session","gemini-session","antigravity-transcript","otel","openai-chat","inspect-log","harbor-job")

def converter_identity():
    """Return (version, source digest) of the installed shared converters."""
    digest=hashlib.sha256()
    spec=importlib.util.find_spec("atif_evals")
    if spec and spec.submodule_search_locations:
        root=Path(next(iter(spec.submodule_search_locations)))
        for f in sorted([root/"interaction.py",*(root/"convert").rglob("*.py")]):
            if f.is_file():digest.update(str(f.relative_to(root)).encode()+b"\0"+f.read_bytes())
    try:version=importlib.metadata.version("atif-evals")
    except importlib.metadata.PackageNotFoundError:version="standalone"
    return version,digest.hexdigest()

def antigravity(path, *, max_bytes=DEFAULT_MAX_FILE_BYTES):
    """Project the documented transcript.jsonl, only explicit human/user and model steps.

    This is a human-input-preserving ATIF projection, not a lossless tool-trace export.
    Prefer complete ATIF or OpenInference OTLP exports when available.
    """
    path = Path(path)
    steps=[]
    for line in split_lines(read_regular_text(path, max_bytes=max_bytes)):
        if not line.strip():continue
        e=json.loads(line)
        if not isinstance(e,dict):continue
        if e.get("source")=="USER_EXPLICIT" and e.get("type")=="USER_INPUT":source="user"
        elif e.get("source")=="MODEL": source="agent"
        else:continue
        c=e.get("content")
        if not isinstance(c,str):continue
        step={"step_id":len(steps)+1,"source":source,"message":c}
        if isinstance(e.get("created_at"),str):step["timestamp"]=e["created_at"]
        steps.append(step)
    sid=(path.parents[2].name if len(path.parents)>2 and path.name=="transcript.jsonl" else "") or path.stem
    return {"schema_version":"ATIF-v1.8","trajectory_id":sid,"agent":{"name":"antigravity","version":"unknown"},"extra":{"capture_kind":"message-projection","partial_capture":True},"steps":steps}

def claude_history(path, *, max_bytes=DEFAULT_MAX_FILE_BYTES):
    """Project local interactive history into user-only trajectories; never expand paste bodies."""
    sessions=defaultdict(list)
    for line in split_lines(read_regular_text(path, max_bytes=max_bytes)):
        try:
            row=json.loads(line)
            sid=row.get("sessionId")
            msg=row.get("display")
            if not isinstance(sid,str) or not sid or not isinstance(msg,str) or not msg.strip():continue
            step={"source":"user","message":msg}
            ms=row.get("timestamp")
            if type(ms) in (int,float):
                try:step["timestamp"]=datetime.fromtimestamp(ms/1000,timezone.utc).isoformat()
                except (ValueError,OverflowError,OSError):pass
            sessions[sid].append(step)
        except (ValueError,AttributeError):continue
    for sid,steps in sessions.items():
        for i,step in enumerate(steps,1):step["step_id"]=i
        yield {"schema_version":"ATIF-v1.8","trajectory_id":sid,"agent":{"name":"claude-history","version":"unknown"},"extra":{"capture_kind":"human-input-history","partial_capture":True},"steps":steps}

def trajectories(path,fmt,*,max_bytes=DEFAULT_MAX_FILE_BYTES):
    path=Path(path)
    if fmt=="harbor-job":
        st=os.lstat(path)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise ValueError("harbor-job must be a non-symlink directory")
    elif fmt!="atif":
        fd,_=open_regular_fd(path,max_bytes=max_bytes)
        os.close(fd)
    # ATIF-evals owns normalization. Its in-memory API avoids copying raw
    # converted trajectories to temporary files. Keep direct ATIF standalone.
    if fmt!="atif":
        try:
            from atif_evals.convert import FORMATS as shared_formats, iter_trajectories
        except ImportError:
            pass  # compatibility with atif-evals v0.1.1
        else:
            if fmt in shared_formats:
                for t in iter_trajectories(path,fmt):
                    yield t.model_dump(mode="json",exclude_none=True)
                return
    if fmt=="claude-history":
        yield from claude_history(path,max_bytes=max_bytes);return
    if fmt=="atif":
        if path.name.endswith((".atif.jsonl",".atif-e.jsonl",".atif.jsonl.gz",".atif-e.jsonl.gz")):
            raise ValueError("ATIF v2 is not supported; provide an ATIF v1 snapshot")
        from .core import validate_trajectory_shape
        obj=read_regular_json(path,max_bytes=max_bytes)
        validate_trajectory_shape(obj)
        yield obj;return
    if fmt=="antigravity-transcript":
        yield antigravity(path,max_bytes=max_bytes);return
    if fmt=="gemini-session":
        # Use the same Harbor converter pinned by atif-evals (supports Gemini JSON and JSONL).
        from harbor.agents.installed.gemini_cli import GeminiCli
        with tempfile.TemporaryDirectory() as tmp:
            g=GeminiCli(logs_dir=Path(tmp))
            session=g._load_gemini_session(path)
            if not session: return
            t=g._convert_gemini_to_atif(session)
            if t:yield t.to_json_dict()
        return
    if fmt not in FORMATS:raise ValueError("unknown adapter")
    from atif_evals.convert import convert
    # atif-evals converters are canonical. Temporary ATIF is not retained by default.
    with tempfile.TemporaryDirectory() as tmp:
        for out in convert(path,fmt,Path(tmp)):
            yield read_regular_json(out,max_bytes=max_bytes)
