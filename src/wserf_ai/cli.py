"""Command-line entry point."""
import argparse
import json
import os
from pathlib import Path
from . import __version__
from .audit import AuditLog
from .executor import ToolExecutor
from .models import ActionRequest
from .policy import SafetyController

def _default_roots() -> list[str]:
    home = Path.home()
    return [str(p) for p in (home / "Documents", home / "Desktop") if p.exists()]

def main() -> None:
    parser = argparse.ArgumentParser(prog="wserf", description="Wserf AI Assistant local runtime")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status")
    listing = sub.add_parser("list")
    listing.add_argument("path")
    reading = sub.add_parser("read")
    reading.add_argument("path")
    args = parser.parse_args()
    data_dir = Path(os.environ.get("WSERF_DATA_DIR", Path.home() / ".wserf-ai"))
    roots = _default_roots()
    executor = ToolExecutor(SafetyController(allowed_read_roots=roots), AuditLog(data_dir / "audit.jsonl"))
    if args.command == "status":
        print(json.dumps({"name": "Wserf AI Assistant", "version": __version__, "python": os.sys.version.split()[0], "platform": os.name, "allowed_read_roots": roots, "write_access": False, "arbitrary_shell": False, "safety": "deny-by-default"}, ensure_ascii=False, indent=2))
        return
    operation = "list_dir" if args.command == "list" else "read_text"
    result = executor.execute(ActionRequest("filesystem", operation, args.path))
    print(json.dumps({"ok": result.ok, "message": result.message, "data": result.data}, ensure_ascii=False, indent=2))
    if not result.ok:
        raise SystemExit(2)

if __name__ == "__main__":
    main()
