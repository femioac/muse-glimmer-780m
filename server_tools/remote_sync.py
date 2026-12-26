import os
import posixpath
import re
import shutil
import subprocess
import sys


ALLOWED_ACTIONS = {"copy", "copyto", "sync", "ls", "check"}
REMOTE_RE = re.compile(r"^([A-Za-z0-9_.-]+):(.*)$")
DEFAULT_RCLONE_TIMEOUT = 300.0


def _split_csv(val: str) -> list[str]:
    return [p.strip() for p in (val or "").split(",") if p.strip()]


def _truthy(val: str) -> bool:
    return (val or "").strip().lower() in ("1", "true", "yes", "on")


def _validate_remote_path(path: str, allowed_remotes: list[str]) -> str:
    if not allowed_remotes:
        raise ValueError("remote access denied: RCLONE_ALLOWED_REMOTES is not configured")
    m = REMOTE_RE.match(path)
    assert m is not None
    rname, rpath = m.group(1), m.group(2)
    parts = [p for p in rpath.split("/") if p]
    if any(p == ".." for p in parts):
        raise ValueError(f"path traversal not allowed in remote path: {path}")
    norm_path = posixpath.normpath("/".join(parts)) if parts else ""
    for entry in allowed_remotes:
        am = REMOTE_RE.match(entry)
        if not am:
            continue
        arname, arpath = am.group(1), am.group(2).strip("/")
        if arname != rname:
            continue
        if not arpath:
            return path
        if norm_path == arpath or norm_path.startswith(arpath + "/"):
            return path
    raise ValueError(f"remote path not in RCLONE_ALLOWED_REMOTES: {path}")


def _validate_local_path(path: str, allowed_local_roots: list[str]) -> str:
    if not allowed_local_roots:
        raise ValueError("local access denied: RCLONE_ALLOWED_LOCAL_ROOTS is not configured")
    real_target = os.path.realpath(os.path.abspath(os.path.expanduser(path)))
    for root in allowed_local_roots:
        real_root = os.path.realpath(os.path.abspath(os.path.expanduser(root)))
        try:
            if os.path.commonpath([real_target, real_root]) == real_root:
                return real_target
        except ValueError:
            continue
    raise ValueError(f"local path outside RCLONE_ALLOWED_LOCAL_ROOTS: {path}")


def _validate_path(path: str, allowed_remotes: list[str], allowed_local_roots: list[str]) -> str:
    if not isinstance(path, str) or not path.strip():
        raise ValueError("path must be a non-empty string")
    p = path.strip()
    if "\x00" in p or p.startswith("-"):
        raise ValueError(f"invalid path: {p}")
    if REMOTE_RE.match(p):
        return _validate_remote_path(p, allowed_remotes)
    return _validate_local_path(p, allowed_local_roots)


def _remote_sync(args: dict, ctx) -> str:
    action = str(args.get("action") or "copy").strip().lower()
    if action not in ALLOWED_ACTIONS:
        raise ValueError(f"unsupported action '{action}'; allowed: {', '.join(sorted(ALLOWED_ACTIONS))}")
    if action == "sync" and not _truthy(ctx.env.get("RCLONE_ALLOW_SYNC", "")):
        raise ValueError("action 'sync' is disabled; set RCLONE_ALLOW_SYNC=1 to enable destructive sync")

    allowed_remotes = _split_csv(ctx.env.get("RCLONE_ALLOWED_REMOTES", ""))
    allowed_local_roots = _split_csv(ctx.env.get("RCLONE_ALLOWED_LOCAL_ROOTS", ""))
    src = _validate_path(args.get("src") or "", allowed_remotes, allowed_local_roots)
    cmd = ["rclone", action]
    if action == "ls":
        cmd.append(src)
    else:
        dst = _validate_path(args.get("dst") or "", allowed_remotes, allowed_local_roots)
        cmd.extend([src, dst])

    if bool(args.get("dry_run")) and action != "ls":
        cmd.append("--dry-run")
    for flag, key in (("--include", "include"), ("--exclude", "exclude")):
        vals = args.get(key)
        if vals is None:
            continue
        if not isinstance(vals, list):
            raise ValueError(f"'{key}' must be a list of strings")
        for pat in vals:
            if not isinstance(pat, str) or not pat or "\x00" in pat:
                raise ValueError(f"invalid filter pattern in '{key}'")
            cmd.extend([flag, pat])
    if action in ("copy", "copyto", "sync"):
        cmd.extend(["--stats-one-line", "-v"])

    try:
        timeout = float(ctx.env.get("RCLONE_TIMEOUT", DEFAULT_RCLONE_TIMEOUT))
    except ValueError:
        timeout = DEFAULT_RCLONE_TIMEOUT
    proc = subprocess.run(cmd, shell=False, capture_output=True, text=True, timeout=timeout)
    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    parts = [f"exit_code: {proc.returncode}"]
    if out:
        parts.append("stdout:\n" + out)
    if err:
        parts.append("stderr:\n" + err)
    return "\n".join(parts)


def register(ctx):
    if not shutil.which("rclone"):
        sys.stderr.write("server_tools/remote_sync.py: 'rclone' binary not found in PATH; skipping remote_sync\n")
        return []
    try:
        timeout = float(ctx.env.get("RCLONE_TIMEOUT", DEFAULT_RCLONE_TIMEOUT))
    except ValueError:
        timeout = DEFAULT_RCLONE_TIMEOUT
    return [{
        "name": "remote_sync",
        "description": (
            "Copy, list, check, or sync files between allowed local directories and rclone remotes. "
            "Defaults to non-destructive copy; sync requires RCLONE_ALLOW_SYNC=1."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["copy", "copyto", "sync", "ls", "check"],
                    "description": "rclone subcommand (default: copy)",
                },
                "src": {"type": "string", "description": "Source local path or remote:path"},
                "dst": {"type": "string", "description": "Destination local path or remote:path (omitted for ls)"},
                "dry_run": {"type": "boolean", "description": "Preview changes without modifying files"},
                "include": {"type": "array", "items": {"type": "string"}, "description": "rclone --include patterns"},
                "exclude": {"type": "array", "items": {"type": "string"}, "description": "rclone --exclude patterns"},
            },
            "required": ["src"],
        },
        "handler": _remote_sync,
        "timeout": timeout,
        "max_output_chars": 16000,
    }]
