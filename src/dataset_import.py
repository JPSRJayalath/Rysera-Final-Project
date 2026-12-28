"""Safe import of ZIP archives into the project's OCR dataset folders."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import posixpath
import re
import shutil
import stat
from typing import BinaryIO
from zipfile import BadZipFile, ZipFile, ZipInfo

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
TRAINING_DATA_DIR = PROJECT_ROOT / "data" / "self_learning"
MAX_ARCHIVE_FILES = 20_000
MAX_UNCOMPRESSED_BYTES = 2 * 1024 * 1024 * 1024
MAX_METADATA_BYTES = 1024 * 1024


@dataclass(frozen=True)
class DatasetImportResult:
    destination: Path
    training_ready: bool
    file_count: int
    training_example_count: int


def _safe_member_path(name: str) -> str:
    normalized_name = name.replace("\\", "/")
    windows_path = PureWindowsPath(name)
    path = PurePosixPath(normalized_name)
    if (
        "\x00" in name
        or path.is_absolute()
        or windows_path.is_absolute()
        or windows_path.drive
        or ":" in normalized_name
        or any(part == ".." for part in path.parts)
    ):
        raise ValueError("The ZIP contains an unsafe file path.")
    normalized = posixpath.normpath(normalized_name)
    if normalized in ("", ".") and not name.endswith(("/", "\\")):
        raise ValueError("The ZIP contains an invalid file path.")
    return normalized


def _validated_members(archive: ZipFile) -> list[tuple[ZipInfo, str]]:
    members: list[tuple[ZipInfo, str]] = []
    file_paths: set[str] = set()
    total_size = 0

    for info in archive.infolist():
        path = _safe_member_path(info.filename)
        mode = info.external_attr >> 16
        file_type = stat.S_IFMT(mode)
        if file_type == stat.S_IFLNK or file_type not in (0, stat.S_IFREG, stat.S_IFDIR):
            raise ValueError("The ZIP contains a link or special file.")
        if file_type == stat.S_IFDIR and not info.is_dir():
            raise ValueError("The ZIP contains an invalid directory entry.")
        if info.flag_bits & 0x1:
            raise ValueError("Encrypted ZIP files are not supported.")
        if info.is_dir():
            continue
        if path.casefold() in file_paths:
            raise ValueError("The ZIP contains duplicate file paths.")
        file_paths.add(path.casefold())
        members.append((info, path))
        total_size += info.file_size
        if len(members) > MAX_ARCHIVE_FILES:
            raise ValueError("The ZIP contains too many files.")
        if total_size > MAX_UNCOMPRESSED_BYTES:
            raise ValueError("The uncompressed ZIP contents exceed the 2 GB import limit.")

    if not members:
        raise ValueError("The ZIP does not contain any files.")
    return members


def _count_training_examples(
    archive: ZipFile,
    members: list[tuple[ZipInfo, str]],
) -> int:
    file_paths = {path for info, path in members if not info.is_dir()}
    examples = 0

    for info, path in members:
        if not path.lower().endswith(".json") or info.file_size > MAX_METADATA_BYTES:
            continue
        try:
            with archive.open(info) as metadata_file:
                metadata = json.loads(metadata_file.read(MAX_METADATA_BYTES + 1).decode("utf-8"))
        except (BadZipFile, UnicodeDecodeError, json.JSONDecodeError, OSError):
            continue

        if (
            not isinstance(metadata, dict)
            or metadata.get("reviewed") is not True
            or not isinstance(metadata.get("image"), str)
            or not isinstance(metadata.get("text"), str)
            or not metadata["text"].strip()
            or not metadata.get("document_id")
        ):
            continue

        image_name = metadata["image"].replace("\\", "/")
        image_path = PurePosixPath(image_name)
        if image_path.is_absolute() or any(part == ".." for part in image_path.parts):
            continue
        image_file = posixpath.normpath(posixpath.join(posixpath.dirname(path), image_name))
        if image_file in file_paths:
            examples += 1

    return examples


def dataset_folder_name(archive_name: str) -> str:
    """Create a filesystem-safe folder name from a dataset or archive name."""
    name = Path(archive_name.replace("\\", "/")).name
    stem = Path(name).stem
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_-")
    return slug[:80] or "imported_dataset"


def new_dataset_directory(parent: Path, name: str) -> Path:
    """Create a unique dataset directory without replacing existing contents."""
    parent.mkdir(parents=True, exist_ok=True)
    candidate = parent / name
    suffix = 2
    while True:
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            candidate = parent / f"{name}_{suffix}"
            suffix += 1


def import_dataset_zip(
    data: bytes | bytearray | BinaryIO,
    archive_name: str,
    *,
    raw_root: Path = RAW_DATA_DIR,
    training_root: Path = TRAINING_DATA_DIR,
) -> DatasetImportResult:
    """Extract a ZIP without overwriting files and route it by training readiness."""
    try:
        archive_source = BytesIO(data) if isinstance(data, (bytes, bytearray)) else data
        with ZipFile(archive_source) as archive:
            members = _validated_members(archive)
            example_count = _count_training_examples(archive, members)
            training_ready = example_count > 0
            parent = training_root if training_ready else raw_root
            destination = new_dataset_directory(parent, dataset_folder_name(archive_name))

            extracted = False
            try:
                for info, relative_path in members:
                    output_path = destination.joinpath(*PurePosixPath(relative_path).parts)
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(info) as source, output_path.open("xb") as target:
                        shutil.copyfileobj(source, target)
                extracted = True
            finally:
                if not extracted:
                    shutil.rmtree(destination)

    except BadZipFile as exc:
        raise ValueError("This file is not a valid ZIP archive or is corrupted.") from exc

    return DatasetImportResult(
        destination=destination,
        training_ready=training_ready,
        file_count=len(members),
        training_example_count=example_count,
    )
