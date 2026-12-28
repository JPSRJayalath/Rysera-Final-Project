"""Import local ZIP, Parquet, and directory datasets into Rysera's data layout."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shlex
import shutil
import subprocess
import sys
from typing import BinaryIO, Callable

from src.dataset_import import (
    DatasetImportResult,
    MAX_ARCHIVE_FILES,
    MAX_UNCOMPRESSED_BYTES,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    TRAINING_DATA_DIR,
    dataset_folder_name,
    import_dataset_zip,
    new_dataset_directory,
)
from src.training_jobs import has_training_pairs

DATA_DIR = PROJECT_ROOT / "data"
IMPORT_DIR = DATA_DIR / "importDatasets"
MANIFEST_NAME = ".rysera_imports.json"
OutputCallback = Callable[[str], None]


@dataclass(frozen=True)
class ImportSource:
    key: str
    name: str
    kind: str
    paths: tuple[Path, ...]


@dataclass(frozen=True)
class ImportOutcome:
    source_name: str
    destinations: tuple[Path, ...] = ()
    training_examples: int = 0
    skipped: bool = False
    error: str | None = None
    training_ready: bool = False
    cleanup_error: str | None = None


def discover_import_sources(import_dir: Path = IMPORT_DIR) -> list[ImportSource]:
    """List top-level folders and ZIPs, grouping standalone Parquet shards."""
    import_dir.mkdir(parents=True, exist_ok=True)
    sources: list[ImportSource] = []
    parquet_paths: list[Path] = []

    for path in sorted(import_dir.iterdir(), key=lambda item: item.name.casefold()):
        if path.name.startswith(".") or path.is_symlink():
            continue
        if path.is_dir():
            sources.append(ImportSource(path.name, path.name, "folder", (path,)))
        elif path.is_file() and path.suffix.lower() == ".zip":
            sources.append(ImportSource(path.name, path.name, "ZIP archive", (path,)))
        elif path.is_file() and path.suffix.lower() == ".parquet":
            parquet_paths.append(path)

    if parquet_paths:
        name = dataset_folder_name(parquet_paths[0].stem) if len(parquet_paths) == 1 else "parquet_shards"
        key = "parquet:" + "|".join(path.name for path in parquet_paths)
        sources.append(ImportSource(key, name, "Parquet files", tuple(parquet_paths)))

    return sorted(sources, key=lambda source: source.name.casefold())


def _source_files(folder: Path) -> list[Path]:
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Dataset folders must be real directories, not symbolic links.")

    files: list[Path] = []
    total_size = 0
    for current, dirnames, filenames in os.walk(folder, followlinks=False):
        current_path = Path(current)
        for dirname in dirnames:
            if (current_path / dirname).is_symlink():
                raise ValueError("Dataset folders must not contain symbolic links.")
        for filename in filenames:
            path = current_path / filename
            if path.is_symlink() or not path.is_file():
                raise ValueError("Dataset folders may contain only regular files.")
            files.append(path)
            total_size += path.stat().st_size
            if len(files) > MAX_ARCHIVE_FILES:
                raise ValueError(f"Dataset folders may contain at most {MAX_ARCHIVE_FILES} files.")
            if total_size > MAX_UNCOMPRESSED_BYTES:
                raise ValueError("Dataset contents exceed the 2 GB import limit.")
    if not files:
        raise ValueError("This dataset folder is empty.")
    return sorted(files)


def _fingerprint(source: ImportSource, import_dir: Path) -> str:
    digest = hashlib.sha256()
    file_count = 0
    total_size = 0
    for path in source.paths:
        if path.is_dir():
            files = _source_files(path)
        else:
            files = [path]
        for file_path in files:
            stat_result = file_path.stat()
            file_count += 1
            total_size += stat_result.st_size
            if file_count > MAX_ARCHIVE_FILES:
                raise ValueError(f"Dataset sources may contain at most {MAX_ARCHIVE_FILES} files.")
            if total_size > MAX_UNCOMPRESSED_BYTES:
                raise ValueError("Dataset source files exceed the 2 GB import limit.")
            relative = file_path.relative_to(import_dir).as_posix()
            digest.update(relative.encode("utf-8"))
            digest.update(str(stat_result.st_size).encode("ascii"))
            digest.update(str(stat_result.st_mtime_ns).encode("ascii"))
    return digest.hexdigest()


def _load_manifest(import_dir: Path) -> dict:
    manifest_path = import_dir / MANIFEST_NAME
    if not manifest_path.exists():
        return {}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read the import history file: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("The import history file has an invalid format.")
    if any(
        not isinstance(key, str)
        or not isinstance(value, dict)
        or not isinstance(value.get("fingerprint"), str)
        or not isinstance(value.get("destinations", []), list)
        or any(not isinstance(path, str) for path in value.get("destinations", []))
        or not isinstance(value.get("training_ready", False), bool)
        or not isinstance(value.get("training_examples", 0), int)
        or (
            "cleanup_error" in value
            and value["cleanup_error"] is not None
            and not isinstance(value["cleanup_error"], str)
        )
        for key, value in manifest.items()
    ):
        raise ValueError("The import history file has an invalid format.")
    return manifest


def _save_manifest(import_dir: Path, manifest: dict) -> None:
    manifest_path = import_dir / MANIFEST_NAME
    temporary_path = import_dir / f"{MANIFEST_NAME}.tmp"
    if not manifest:
        manifest_path.unlink(missing_ok=True)
        temporary_path.unlink(missing_ok=True)
        return
    temporary_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temporary_path.replace(manifest_path)


def _remove_import_source(source: ImportSource, import_dir: Path) -> None:
    if import_dir.is_symlink():
        raise ValueError("The import folder must not be a symbolic link.")
    root = import_dir.resolve()
    for path in source.paths:
        if path.parent.resolve() != root:
            raise ValueError(f"Refusing to remove an item outside the import folder: {path}")
        if path.is_symlink():
            raise ValueError(f"Refusing to remove a symbolic link: {path}")
        if not path.exists():
            continue
        if path.is_dir():
            shutil.rmtree(path)
        elif path.is_file():
            path.unlink()
        else:
            raise ValueError(f"Refusing to remove a non-file dataset item: {path}")


def _find_suchinthana_source(folder: Path, files: list[Path]) -> Path | None:
    csv_files = [path for path in files if path.suffix.lower() == ".csv"]
    for csv_path in csv_files:
        source = csv_path.parent
        siblings = [path for path in csv_files if path.parent == source]
        output_dir = source / "out"
        if len(siblings) != 1 or not output_dir.is_dir():
            continue
        try:
            with csv_path.open(encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                if not {"Filename", "Text"} <= set(reader.fieldnames or []):
                    continue
                for row in reader:
                    filename = (row.get("Filename") or "").strip().replace("\\", "/")
                    text = (row.get("Text") or "").strip()
                    relative = PurePosixPath(filename)
                    windows_path = PureWindowsPath(filename)
                    if (
                        not filename
                        or not text
                        or relative.is_absolute()
                        or windows_path.is_absolute()
                        or windows_path.drive
                        or any(part in ("..", ".") for part in relative.parts)
                    ):
                        continue
                    image = (output_dir.joinpath(*relative.parts)).resolve()
                    image.relative_to(output_dir.resolve())
                    if image.is_file():
                        return source
        except (OSError, UnicodeDecodeError, ValueError):
            continue
    return None


def _emit_output(on_output: OutputCallback | None, line: str) -> None:
    if on_output is not None:
        on_output(line)


def _run_preparer(
    command: list[str],
    label: str,
    on_output: OutputCallback | None = None,
) -> str:
    _emit_output(on_output, f"$ {shlex.join(command)}")
    process = subprocess.Popen(
        command,
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    if process.stdout is None:
        raise RuntimeError(f"{label} did not provide an output stream.")
    output_lines = []
    with process.stdout as stdout:
        for line in stdout:
            line = line.rstrip("\r\n")
            output_lines.append(line)
            _emit_output(on_output, line)
    return_code = process.wait()
    output = "\n".join(output_lines).strip()
    if return_code:
        raise RuntimeError(f"{label} failed:\n{output[-4000:]}")
    return output


def _prepare_suchinthana(
    source: Path,
    name: str,
    on_output: OutputCallback | None = None,
) -> Path:
    training_output = new_dataset_directory(
        TRAINING_DATA_DIR,
        f"sinhala_suchinthana_{dataset_folder_name(name)}",
    )
    try:
        command = [
            sys.executable,
            "-u",
            str(PROJECT_ROOT / "scripts" / "prepare_suchinthana.py"),
            "--source",
            str(source),
            "--output",
            str(training_output),
        ]
        output = _run_preparer(command, "Suchinthana preparation", on_output)
        if not has_training_pairs(training_output):
            raise ValueError(f"No usable labeled images were prepared. {output}")
        return training_output
    except (OSError, RuntimeError, ValueError):
        if training_output.exists():
            shutil.rmtree(training_output)
        raise


def _prepare_parquet(
    paths: tuple[Path, ...],
    name: str,
    on_output: OutputCallback | None = None,
) -> Path:
    output = new_dataset_directory(TRAINING_DATA_DIR, dataset_folder_name(name))
    groups: dict[str, list[Path]] = {"train": [], "validation": [], "test": []}
    for path in paths:
        stem = path.stem.lower()
        if re.search(r"(^|[-_.])(test|testing|eval)([-_.]|$)", stem):
            split = "test"
        elif re.search(r"(^|[-_.])(valid|validation|dev)([-_.]|$)", stem):
            split = "validation"
        else:
            split = "train"
        groups[split].append(path)

    try:
        for split, split_paths in groups.items():
            if not split_paths:
                continue
            command = [
                sys.executable,
                "-u",
                str(PROJECT_ROOT / "scripts" / "prepare_surya_parquet.py"),
                "--input",
                *[str(path) for path in split_paths],
                "--output",
                str(output),
                "--split",
                split,
            ]
            _run_preparer(command, f"Parquet preparation ({split})", on_output)
        if not has_training_pairs(output):
            raise ValueError("No usable image/text records were found in the Parquet files.")
        return output
    except (OSError, RuntimeError, ValueError):
        if output.exists():
            shutil.rmtree(output)
        raise


def _import_folder(
    folder: Path,
    name: str,
    *,
    keep_raw: bool = False,
    on_output: OutputCallback | None = None,
) -> ImportOutcome:
    files = _source_files(folder)
    if has_training_pairs(folder):
        _emit_output(on_output, f"Copying reviewed training pairs from {folder.name}.")
        destination = new_dataset_directory(TRAINING_DATA_DIR, dataset_folder_name(name))
        try:
            shutil.copytree(folder, destination, dirs_exist_ok=True)
            return ImportOutcome(name, (destination,), training_ready=True)
        except OSError:
            if destination.exists():
                shutil.rmtree(destination)
            raise

    suchinthana_source = _find_suchinthana_source(folder, files)
    parquet_paths = tuple(path for path in files if path.suffix.lower() == ".parquet")
    if suchinthana_source and parquet_paths:
        raise ValueError("This folder mixes Suchinthana and Parquet data. Import the formats separately.")
    if suchinthana_source:
        output = _prepare_suchinthana(
            suchinthana_source,
            dataset_folder_name(name),
            on_output,
        )
        return ImportOutcome(name, (output,), training_ready=True)
    if parquet_paths:
        output = _prepare_parquet(parquet_paths, name, on_output)
        return ImportOutcome(name, (output,), training_ready=True)

    if keep_raw:
        _emit_output(on_output, f"Keeping extracted source files under {folder}.")
        return ImportOutcome(name, (folder,))

    _emit_output(on_output, f"Copying unprepared source data from {folder.name}.")
    destination = new_dataset_directory(RAW_DATA_DIR, dataset_folder_name(name))
    try:
        shutil.copytree(folder, destination, dirs_exist_ok=True)
        return ImportOutcome(name, (destination,))
    except OSError:
        if destination.exists():
            shutil.rmtree(destination)
        raise


def _import_source(
    source: ImportSource,
    on_output: OutputCallback | None = None,
) -> ImportOutcome:
    if source.kind == "ZIP archive":
        _emit_output(on_output, f"Extracting {source.name}.")
        with source.paths[0].open("rb") as archive_file:
            imported = import_dataset_zip(
                archive_file,
                source.name,
                raw_root=RAW_DATA_DIR,
                training_root=TRAINING_DATA_DIR,
            )
        return _route_extracted_zip(
            imported,
            source.name,
            source.paths[0].stem,
            on_output,
        )

    if source.kind == "Parquet files":
        destination = _prepare_parquet(source.paths, source.name, on_output)
        return ImportOutcome(source.name, (destination,), training_ready=True)

    return _import_folder(source.paths[0], source.name, on_output=on_output)


def _route_extracted_zip(
    imported: DatasetImportResult,
    archive_name: str,
    dataset_name: str,
    on_output: OutputCallback | None = None,
) -> ImportOutcome:
    if imported.training_ready:
        return ImportOutcome(
            archive_name,
            (imported.destination,),
            imported.training_example_count,
            training_ready=True,
        )
    try:
        extracted = _import_folder(
            imported.destination,
            dataset_name,
            keep_raw=True,
            on_output=on_output,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise RuntimeError(
            f"ZIP contents were extracted to {imported.destination}, but automatic preparation failed: {exc}"
        ) from exc
    return ImportOutcome(
        archive_name,
        tuple(dict.fromkeys((imported.destination, *extracted.destinations))),
        extracted.training_examples,
        training_ready=extracted.training_ready,
    )


def import_uploaded_zip(
    data: bytes | bytearray | BinaryIO,
    archive_name: str,
    on_output: OutputCallback | None = None,
) -> ImportOutcome:
    """Import one uploaded ZIP and prepare recognized source formats."""
    _emit_output(on_output, f"Extracting uploaded archive {archive_name}.")
    imported = import_dataset_zip(
        data,
        archive_name,
        raw_root=RAW_DATA_DIR,
        training_root=TRAINING_DATA_DIR,
    )
    return _route_extracted_zip(
        imported,
        archive_name,
        Path(archive_name).stem,
        on_output,
    )


def import_available_sources(
    import_dir: Path = IMPORT_DIR,
    on_output: OutputCallback | None = None,
) -> list[ImportOutcome]:
    """Import each supported item in the intake directory once per source version."""
    sources = discover_import_sources(import_dir)
    manifest = _load_manifest(import_dir)
    outcomes: list[ImportOutcome] = []

    for source in sources:
        try:
            _emit_output(on_output, f"Starting {source.kind} import: {source.name}")
            fingerprint = _fingerprint(source, import_dir)
            previous = manifest.get(source.key, {})
            if previous.get("fingerprint") == fingerprint:
                try:
                    _remove_import_source(source, import_dir)
                except (OSError, ValueError) as exc:
                    previous["cleanup_error"] = str(exc)
                    _save_manifest(import_dir, manifest)
                    outcomes.append(ImportOutcome(
                        source.name,
                        tuple(Path(path) for path in previous.get("destinations", [])),
                        training_examples=previous.get("training_examples", 0),
                        skipped=True,
                        training_ready=previous.get("training_ready", False),
                        cleanup_error=str(exc),
                    ))
                    _emit_output(on_output, f"Could not remove {source.name}: {exc}")
                else:
                    manifest.pop(source.key, None)
                    _save_manifest(import_dir, manifest)
                    outcomes.append(ImportOutcome(
                        source.name,
                        tuple(Path(path) for path in previous.get("destinations", [])),
                        training_examples=previous.get("training_examples", 0),
                        skipped=True,
                        training_ready=previous.get("training_ready", False),
                    ))
                    _emit_output(on_output, f"Already imported; removed source items for {source.name}.")
                continue
            outcome = _import_source(source, on_output)
            destinations = [str(path) for path in outcome.destinations]
            manifest[source.key] = {
                "fingerprint": fingerprint,
                "destinations": destinations,
                "training_ready": outcome.training_ready,
                "training_examples": outcome.training_examples,
            }
            _save_manifest(import_dir, manifest)
            try:
                if _fingerprint(source, import_dir) != fingerprint:
                    raise ValueError("Source changed during import; it was retained for a later import.")
                _remove_import_source(source, import_dir)
            except (OSError, ValueError) as exc:
                manifest[source.key]["cleanup_error"] = str(exc)
                _save_manifest(import_dir, manifest)
                outcomes.append(ImportOutcome(
                    outcome.source_name,
                    outcome.destinations,
                    outcome.training_examples,
                    error=outcome.error,
                    training_ready=outcome.training_ready,
                    cleanup_error=str(exc),
                ))
                _emit_output(on_output, f"Imported {source.name}, but source cleanup failed: {exc}")
            else:
                manifest.pop(source.key, None)
                _save_manifest(import_dir, manifest)
                outcomes.append(outcome)
                _emit_output(on_output, f"Import finished; removed source items for {source.name}.")
        except (OSError, RuntimeError, ValueError) as exc:
            outcomes.append(ImportOutcome(source.name, error=str(exc)))
            _emit_output(on_output, f"Import failed for {source.name}: {exc}")

    return outcomes
