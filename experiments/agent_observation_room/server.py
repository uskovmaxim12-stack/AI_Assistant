"""Load the isolated test-room HTTP server from adjacent text segments."""
from __future__ import annotations
import base64
import gzip
from pathlib import Path
_base = Path(__file__).parent
_names = tuple(f"server.{index:02d}.b64" for index in range(1, 15))
_encoded = "".join((_base / name).read_text(encoding="ascii") for name in _names)
_source = gzip.decompress(base64.b64decode(_encoded))
exec(compile(_source, str(_base / "server_payload.py.gz"), "exec"), globals())
del _base, _names, _encoded, _source
