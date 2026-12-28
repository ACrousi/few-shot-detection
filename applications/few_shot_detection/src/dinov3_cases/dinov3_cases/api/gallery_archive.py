"""Validate an exported gallery in isolation before merging it into the live gallery."""

import os
import shutil
import stat
import zipfile
import zlib
from contextlib import ExitStack
from pathlib import Path

from dinov3_cases.recognition.gallery_files import EXTENSIONS, group_path, load_image


MAX_ARCHIVE_BYTES = 2 * 1024**3
MAX_ENTRIES = 50_000


def stage_gallery(stream, staging):
    try:
        with zipfile.ZipFile(stream) as archive:
            entries = archive.infolist()
            if not entries:
                raise ValueError("The ZIP contains no label folders.")
            if len(entries) > MAX_ENTRIES or sum(item.file_size for item in entries) > MAX_ARCHIVE_BYTES:
                raise ValueError("The ZIP exceeds 50,000 entries or 2 GiB of unpacked data.")

            for item in entries:
                group, separator, name = item.filename.partition("/")
                if (not separator or "/" in name or "\\" in name or item.orig_filename != item.filename
                        or stat.S_ISLNK(item.external_attr >> 16) or item.flag_bits & 1
                        or item.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)):
                    raise ValueError("Choose a ZIP exported by the image manager.")
                folder = group_path(staging, group)
                folder.mkdir(exist_ok=True)
                if item.is_dir() and not item.file_size:
                    continue
                if Path(name).suffix.lower() not in EXTENSIONS or len(os.fsencode(name)) > 255:
                    raise ValueError("Each label folder must contain only supported image files.")
                path = folder / name
                with archive.open(item) as source, path.open("xb") as target:
                    shutil.copyfileobj(source, target)
                # Decode for validation only. Preserve original file bytes and metadata.
                load_image(path).close()
    except FileExistsError as error:
        raise ValueError("The ZIP contains duplicate image paths.") from error
    except (zipfile.BadZipFile, EOFError, NotImplementedError, zlib.error) as error:
        raise ValueError("Invalid or damaged gallery ZIP.") from error


def merge_gallery(staging, root):
    """Publish validated files without replacing existing ones. Caller holds the gallery lock."""
    changed_groups = set()
    imported = 0
    skipped = 0
    created = 0
    with ExitStack() as rollback:
        for folder in sorted(staging.iterdir()):
            destination = group_path(root, folder.name)
            if not destination.exists():
                destination.mkdir()
                rollback.callback(destination.rmdir)
                created += 1
            elif not destination.is_dir():
                raise ValueError("A label name conflicts with an existing file.")
            for path in folder.iterdir():
                target = destination / path.name
                try:
                    # Staging is on the same filesystem. Linking is atomic and never overwrites.
                    target.hardlink_to(path)
                except FileExistsError:
                    skipped += 1
                else:
                    rollback.callback(target.unlink)
                    imported += 1
                    changed_groups.add(folder.name)
        rollback.pop_all()
    return dict(created=created, imported=imported, skipped=skipped), changed_groups
