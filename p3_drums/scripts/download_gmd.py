"""Download the MIDI-only archive of the Groove MIDI Dataset into p3_drums/data/raw/ and unpack it.

Licence and URL were confirmed on the dataset's own page before first use; see p3_drums/DATA.md.
Usage (from the workspace root):  uv run --package p3-drums python p3_drums/scripts/download_gmd.py
"""
from __future__ import annotations

import hashlib
import pathlib
import sys
import urllib.request
import zipfile

URL = "https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0-midionly.zip"
SHA256 = "651cbc524ffb891be1a3e46d89dc82a1cecb09a57c748c7b45b844c4841dcc1e"   # as printed on the dataset page
RAW_DIR = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw"


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    archive = RAW_DIR / URL.rsplit("/", 1)[1]
    if not archive.exists():
        print(f"downloading {URL}")
        tmp = archive.with_suffix(".part")
        with urllib.request.urlopen(URL, timeout=120) as resp, open(tmp, "wb") as f:
            while chunk := resp.read(1 << 16):
                f.write(chunk)
        tmp.replace(archive)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != SHA256:
        print(f"SHA256 mismatch: got {digest}, expected {SHA256}; delete {archive} and retry", file=sys.stderr)
        return 1
    with zipfile.ZipFile(archive) as z:
        root = RAW_DIR.resolve()
        for name in z.namelist():
            if not (RAW_DIR / name).resolve().is_relative_to(root):
                print(f"refusing archive member outside the target folder: {name}", file=sys.stderr)
                return 1
        # The archive carries macOS "Icon\r" entries whose names are invalid on Windows; they hold no data.
        skipped = [n for n in z.namelist() if any(c in n for c in "\r\n")]
        z.extractall(RAW_DIR, members=[n for n in z.namelist() if n not in skipped])
        if skipped:
            print(f"skipped {len(skipped)} archive entries with control characters in the name: {skipped!r}")
    midis = [p for p in RAW_DIR.rglob("*") if p.suffix.lower() in (".mid", ".midi")]
    print(f"archive: {archive.name}  bytes: {archive.stat().st_size}  sha256 ok: {digest}")
    print(f"unpacked to: {RAW_DIR}")
    print(f"MIDI files: {len(midis)}")
    print(f"info.csv present: {any(RAW_DIR.rglob('info.csv'))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
