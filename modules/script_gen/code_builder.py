"""Publish validated pipeline.py bytes and recover only a matching artifact."""

import hmac
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from core.schema_inference import TransformationAction
from modules.script_gen.exporter import PipelineScriptGenerator


_HEADER = b"# AutoData-Hub pipeline signature: "


def _header(source: bytes, fingerprint: str) -> bytes:
    # The fingerprint is session-private; the file contains only the signature.
    signature = hmac.new(fingerprint.encode("ascii"), source, "sha256").hexdigest()
    return _HEADER + signature.encode("ascii") + b"\n"


def build_pipeline(
    actions: list[TransformationAction], *, dataset_name: str, version_chain: list[str],
    input_csv_path: str, output_dir: Path, fingerprint: str, output_file: str = "cleaned_dataset.csv",
    delimiter: str | None = None, encoding: str | None = None,
) -> bytes:
    """Compile without executing and atomically publish the exact bytes returned."""
    source = PipelineScriptGenerator().generate(
        actions, dataset_name=dataset_name, version_chain=version_chain,
        input_csv_path=input_csv_path, output_csv_path=output_file, delimiter=delimiter, encoding=encoding,
        validate_snippets=True,
    )
    # Streamlit's code viewer drops a terminal newline; publish exactly what it shows.
    body = source.rstrip("\n").encode("utf-8")
    content = _header(body, fingerprint) + body
    output_dir.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=output_dir, delete=False) as handle:
            temporary = Path(handle.name)
            if handle.write(content) != len(content):
                raise OSError("Incomplete pipeline script write")
        os.replace(temporary, output_dir / "pipeline.py")
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return content


def read_matching_pipeline(output_dir: Path, fingerprint: str) -> bytes | None:
    """Read one snapshot; unsigned, modified and other-context files are not previews."""
    path = output_dir / "pipeline.py"
    if path.is_symlink() or not path.is_file():
        return None
    try:
        with path.open("rb") as handle:
            length = len(_HEADER) + 65  # SHA-256 hex and newline
            header = handle.readline(length)
            if len(header) != length or not header.startswith(_HEADER) or not header.endswith(b"\n"):
                return None
            body = handle.read()
    except FileNotFoundError:
        return None
    if hmac.compare_digest(header, _header(body, fingerprint)):
        return header + body
    return None
