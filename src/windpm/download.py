"""Download the CARE to Compare dataset from Zenodo.

The Zenodo archive ``CARE_To_Compare.zip`` (about 5.5 GB) contains one stored
(uncompressed) zip file per wind farm. Farm C alone is about 4.9 GB, so this
module reads the central directory of the outer archive with HTTP range
requests and downloads only the inner archives for the requested farms.

Dataset: Gück, C. & Roelofs, C. (2024). Wind Turbine SCADA Data For Early Fault
Detection. Zenodo. https://doi.org/10.5281/zenodo.14006163 (CC BY-SA 4.0)
"""

from __future__ import annotations

import argparse
import io
import struct
import sys
import zipfile
import zlib
from pathlib import Path

import requests

RECORD_ID = "14006163"
ARCHIVE_URL = (
    f"https://zenodo.org/records/{RECORD_ID}/files/CARE_To_Compare.zip?download=1"
)
FARMS = ("A", "B", "C")
DEFAULT_FARMS = ("A", "B")
LOCAL_HEADER = struct.Struct("<4sHHHHHIIIHH")
CHUNK = 1 << 20


class HttpRangeFile(io.RawIOBase):
    """Minimal seekable, read-only file object backed by HTTP range requests."""

    def __init__(self, url: str, session: requests.Session | None = None) -> None:
        self.url = url
        self.session = session or requests.Session()
        head = self.session.head(url, allow_redirects=True, timeout=60)
        head.raise_for_status()
        self.size = int(head.headers["Content-Length"])
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def read_range(self, start: int, length: int) -> bytes:
        headers = {"Range": f"bytes={start}-{start + length - 1}"}
        resp = self.session.get(self.url, headers=headers, timeout=120)
        resp.raise_for_status()
        if resp.status_code != 206:
            raise RuntimeError("Server ignored the Range header")
        return resp.content

    def read(self, size: int | None = -1) -> bytes:
        if size is None or size < 0:
            size = self.size - self.pos
        size = min(size, self.size - self.pos)
        if size <= 0:
            return b""
        data = self.read_range(self.pos, size)
        self.pos += len(data)
        return data


def data_offset(remote: HttpRangeFile, info: zipfile.ZipInfo) -> int:
    """Return the byte offset of a member's data inside the outer archive."""
    header = remote.read_range(info.header_offset, LOCAL_HEADER.size)
    fields = LOCAL_HEADER.unpack(header)
    if fields[0] != b"PK\x03\x04":
        raise RuntimeError(f"Unexpected local header for {info.filename}")
    name_len, extra_len = fields[9], fields[10]
    return info.header_offset + LOCAL_HEADER.size + name_len + extra_len


def fetch_member(remote: HttpRangeFile, info: zipfile.ZipInfo, target: Path) -> None:
    """Stream one stored archive member to ``target`` and verify its CRC32."""
    if info.compress_type != zipfile.ZIP_STORED:
        raise RuntimeError(f"{info.filename} is compressed; expected a stored member")
    start = data_offset(remote, info)
    end = start + info.compress_size - 1
    tmp = target.with_suffix(target.suffix + ".part")
    crc = 0
    done = 0
    with remote.session.get(
        remote.url, headers={"Range": f"bytes={start}-{end}"}, stream=True, timeout=120
    ) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in resp.iter_content(CHUNK):
                fh.write(chunk)
                crc = zlib.crc32(chunk, crc)
                done += len(chunk)
                pct = 100 * done / info.compress_size
                print(f"\r  {info.filename}: {done / 1e6:7.1f} MB ({pct:5.1f} %)", end="")
    print()
    if done != info.compress_size or crc != info.CRC:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Integrity check failed for {info.filename}")
    tmp.rename(target)


def download(farms: tuple[str, ...], data_dir: Path, keep_zip: bool = False) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    remote = HttpRangeFile(ARCHIVE_URL)
    outer = zipfile.ZipFile(remote)
    for name in ("README.md",):
        (data_dir / name).write_bytes(outer.read(name))
    for farm in farms:
        member = f"Wind Farm {farm}.zip"
        farm_dir = data_dir / f"Wind Farm {farm}"
        if (farm_dir / "event_info.csv").exists():
            print(f"Wind farm {farm}: already present, skipping")
            continue
        info = outer.getinfo(member)
        print(f"Wind farm {farm}: downloading {info.compress_size / 1e6:.0f} MB")
        zip_path = data_dir / member
        fetch_member(remote, info, zip_path)
        with zipfile.ZipFile(zip_path) as inner:
            root = _common_root(inner.namelist())
            target = data_dir if root == f"Wind Farm {farm}" else farm_dir
            _safe_extract(inner, target)
        if not keep_zip:
            zip_path.unlink()
        print(f"Wind farm {farm}: extracted to {farm_dir}")


def _common_root(names: list[str]) -> str:
    roots = {n.split("/", 1)[0] for n in names if n.strip("/")}
    return roots.pop() if len(roots) == 1 else ""


def _safe_extract(archive: zipfile.ZipFile, target: Path) -> None:
    target = target.resolve()
    for member in archive.infolist():
        dest = (target / member.filename).resolve()
        if not dest.is_relative_to(target):
            raise RuntimeError(f"Refusing to extract {member.filename} outside {target}")
    archive.extractall(target)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--farms",
        nargs="+",
        choices=FARMS,
        default=list(DEFAULT_FARMS),
        help="Wind farms to download (default: A B, about 550 MB; C adds 4.9 GB)",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--keep-zip", action="store_true")
    args = parser.parse_args(argv)
    download(tuple(args.farms), args.data_dir, args.keep_zip)
    return 0


if __name__ == "__main__":
    sys.exit(main())
