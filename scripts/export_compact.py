#!/usr/bin/env python
"""Compact a catalogue prefix into a new export prefix, for the NCEDC transfer.

Copy-on-write: the source is only read, never modified or deleted. The export
holds the same picks in far fewer objects:

    <dest>/picks/network=<NET>/year=<YYYY>/part-<k>.parquet   ~--target-mb each
    <dest>/stations.parquet, runs/, availability/              copied as is
    <dest>/manifests/                                          `files` dropped (names changed)
    <dest>/_checksums/<NET>-<YYYY>.json                        per partition, written after verify
    <dest>/CHECKSUMS.json                                      totals, written by --finalize

Each network-year is read whole, sorted by (tid, peak) and written in 32k-row
row groups, so Parquet statistics on `tid` let a single-station query read one
or two row groups. Files roll over at the target size. Memory is one
network-year at a time: run on an instance sized for the largest partition.

Verification per partition, before its checksum file is written: the output is
re-read and its row count and content hash must equal the source's. The hash is
an order-independent sum of per-row hashes over every column. A partition with
a checksum file is skipped on rerun, so the export resumes after interruption.

    python scripts/export_compact.py --source s3://quakescope-picks-2026/obs \\
        --dest s3://quakescope-picks-2026/_export/ncedc/obs --dry-run
    python scripts/export_compact.py --source ... --dest ... [--networks 7D,X9]
    python scripts/export_compact.py --source ... --dest ... --finalize

Supersedes running sb_catalog/src/parquet_compact.py in place, which deletes its
inputs and has never run on a real prefix (docs/rerun_2026/OPTIMISE.md).
"""
from __future__ import annotations

import argparse
import collections
import datetime
import io
import json
import logging
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sb_catalog.src.parquet_writer import PICK_SCHEMA  # noqa: E402

log = logging.getLogger("export")

PART_RE = re.compile(r"picks/network=([^/]+)/year=(\d{4})/month=(\d{2})/[^/]+\.parquet$")
COPY_DIRS = ("runs/", "availability/")
COPY_FILES = ("stations.parquet", "README.json")
ROW_GROUP = 32_768
WRITE_KW = dict(compression="zstd", use_dictionary=True)


def content_hash(table: pa.Table) -> int:
    """Order-independent hash of every row: sum of per-row uint64 hashes, mod 2**64."""
    if table.num_rows == 0:
        return 0
    h = pd.util.hash_pandas_object(table.to_pandas(), index=False).to_numpy(np.uint64)
    with np.errstate(over="ignore"):
        return int(h.sum(dtype=np.uint64))


def add_hash(a: int, b: int) -> int:
    return (a + b) % (1 << 64)


def conform(table: pa.Table) -> pa.Table:
    """Cast to PICK_SCHEMA (column order and types); missing columns become nulls."""
    cols = []
    for f in PICK_SCHEMA:
        if f.name in table.column_names:
            cols.append(table[f.name].cast(f.type))
        else:
            cols.append(pa.nulls(table.num_rows, f.type))
    return pa.Table.from_arrays(cols, schema=PICK_SCHEMA)


def group_sources(keys: list[str]) -> dict[tuple[str, str], dict[str, list[str]]]:
    """{(net, year): {month: [keys]}} from pick object keys."""
    out: dict = collections.defaultdict(lambda: collections.defaultdict(list))
    for k in keys:
        m = PART_RE.search(k)
        if m:
            out[(m.group(1), m.group(2))][m.group(3)].append(k)
    return out


class RollingWriter:
    """Parquet files under one partition, rolling to a new part at ~target bytes."""

    def __init__(self, fs, prefix: str, target_bytes: int):
        self.fs, self.prefix, self.target = fs, prefix, target_bytes
        self.paths: list[str] = []
        self._w = self._fh = None
        self._buf = None

    def _open(self):
        path = f"{self.prefix}/part-{len(self.paths):04d}.parquet"
        self.paths.append(path)
        self._buf = io.BytesIO()
        self._w = pq.ParquetWriter(self._buf, PICK_SCHEMA, **WRITE_KW)

    def write(self, table: pa.Table):
        for start in range(0, table.num_rows, ROW_GROUP):
            if self._w is None:
                self._open()
            self._w.write_table(table.slice(start, ROW_GROUP), row_group_size=ROW_GROUP)
            if self._buf.tell() >= self.target:
                self._flush()

    def _flush(self):
        self._w.close()
        self.fs.pipe(self.paths[-1], self._buf.getvalue())
        self._w = self._buf = None

    def close(self) -> list[str]:
        if self._w is not None:
            self._flush()
        return self.paths


def read_many(fs, keys: list[str], workers: int) -> pa.Table:
    def one(k):
        return conform(pq.read_table(io.BytesIO(fs.cat(k))))
    with ThreadPoolExecutor(workers) as ex:
        tables = list(ex.map(one, keys))
    return pa.concat_tables(tables) if tables else PICK_SCHEMA.empty_table()


def export_partition(fs, net: str, year: str, months: dict[str, list[str]], dest: str,
                     target_bytes: int, workers: int) -> dict:
    prefix = f"{dest}/picks/network={net}/year={year}"
    stale = fs.glob(f"{prefix}/*.parquet")
    if stale:                       # an interrupted earlier attempt: replace it
        fs.rm(stale)
    writer = RollingWriter(fs, prefix, target_bytes)
    keys = [k for month in sorted(months) for k in months[month]]
    t = read_many(fs, keys, workers)
    n_src, rows_in, hash_in = len(keys), t.num_rows, content_hash(t)
    # One sort over the whole network-year: a station's picks then sit in one or
    # two row groups. Sorting month by month left them in 7 of 23 (7D 2014).
    writer.write(t.sort_by([("tid", "ascending"), ("peak", "ascending")]))
    del t
    paths = writer.close()

    rows_out, hash_out = 0, 0
    for p in paths:
        t = pq.read_table(io.BytesIO(fs.cat(p)))
        if t.schema != PICK_SCHEMA:
            raise RuntimeError(f"{p}: schema changed on write")
        rows_out += t.num_rows
        hash_out = add_hash(hash_out, content_hash(t))
    if (rows_in, hash_in) != (rows_out, hash_out):
        raise RuntimeError(f"{net} {year}: rows {rows_in}->{rows_out}, "
                           f"hash {hash_in}->{hash_out}; checksum not written")
    rec = {"network": net, "year": int(year), "source_objects": n_src, "rows": rows_in,
           "content_hash": str(hash_in), "files": [p.split("/picks/", 1)[1] for p in paths],
           "bytes": int(sum(fs.size(p) for p in paths)),
           "verified": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    fs.pipe(f"{dest}/_checksums/{net}-{year}.json", json.dumps(rec, indent=1).encode())
    return rec


def copy_metadata(fs, source: str, dest: str, workers: int) -> int:
    """Copy stations, runs, availability, README; manifests with `files` dropped."""
    jobs = []
    for f in COPY_FILES:
        if fs.exists(f"{source}/{f}"):
            jobs.append((f"{source}/{f}", f"{dest}/{f}", False))
    for d in COPY_DIRS + ("manifests/",):
        for k in fs.find(f"{source}/{d}"):
            rel = k.split(f"{source.split('://', 1)[-1]}/", 1)[1]
            jobs.append((k, f"{dest}/{rel}", d == "manifests/" and k.endswith(".json")))

    def one(job):
        src, dst, strip = job
        body = fs.cat(src)
        if strip:
            m = json.loads(body)
            m.pop("files", None)
            body = json.dumps(m).encode()
        fs.pipe(dst, body)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, jobs))
    return len(jobs)


def finalize(fs, dest: str, expected: set[tuple[str, str]]) -> dict:
    recs = [json.loads(fs.cat(k)) for k in fs.glob(f"{dest}/_checksums/*.json")]
    done = {(r["network"], str(r["year"])) for r in recs}
    missing = sorted(expected - done)
    if missing:
        raise SystemExit(f"{len(missing)} partitions not exported yet, e.g. {missing[:5]}")
    total = {"partitions": len(recs), "rows": sum(r["rows"] for r in recs),
             "source_objects": sum(r["source_objects"] for r in recs),
             "files": sum(len(r["files"]) for r in recs),
             "bytes": sum(r["bytes"] for r in recs),
             "content_hash": str(sum(int(r["content_hash"]) for r in recs) % (1 << 64)),
             "written": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    fs.pipe(f"{dest}/CHECKSUMS.json", json.dumps({"total": total, "partitions": recs}, indent=1).encode())
    return total


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="catalogue prefix, s3://bucket/name")
    ap.add_argument("--dest", required=True, help="export prefix, s3://bucket/_export/ncedc/<name>")
    ap.add_argument("--target-mb", type=float, default=64.0)
    ap.add_argument("--networks", default="", help="comma list; default all")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--finalize", action="store_true", help="write CHECKSUMS.json and copy metadata")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")

    source, dest = a.source.rstrip("/"), a.dest.rstrip("/")
    if dest.startswith(source + "/") or source.startswith(dest + "/") or source == dest:
        raise SystemExit("source and dest must not overlap")
    import s3fs
    fs = s3fs.S3FileSystem()

    keys = [k for k in fs.find(f"{source}/picks/") if k.endswith(".parquet")]
    groups = group_sources(keys)
    if a.networks:
        keep = set(a.networks.split(","))
        groups = {k: v for k, v in groups.items() if k[0] in keep}
    done = {Path(k).stem for k in fs.glob(f"{dest}/_checksums/*.json")}
    todo = sorted(k for k in groups if f"{k[0]}-{k[1]}" not in done)
    log.info(f"{source}: {len(keys):,} pick objects, {len(groups)} network-years, "
             f"{len(todo)} to export, {len(groups) - len(todo)} already verified")

    if a.finalize:
        n = copy_metadata(fs, source, dest, a.workers)
        log.info(f"copied {n} metadata objects")
        log.info(f"CHECKSUMS.json: {finalize(fs, dest, set(groups))}")
        return
    if a.dry_run:
        sizes = collections.Counter()
        for k in keys:
            m = PART_RE.search(k)
            if m:
                sizes[(m.group(1), m.group(2))] += 1
        for g, n in sorted(sizes.items(), key=lambda kv: -kv[1])[:10]:
            log.info(f"  {g[0]} {g[1]}: {n} source objects")
        return

    for i, (net, year) in enumerate(todo, 1):
        rec = export_partition(fs, net, year, groups[(net, year)], dest,
                               int(a.target_mb * 2**20), a.workers)
        log.info(f"[{i}/{len(todo)}] {net} {year}: {rec['source_objects']} -> "
                 f"{len(rec['files'])} files, {rec['rows']:,} rows verified")


if __name__ == "__main__":
    main()
