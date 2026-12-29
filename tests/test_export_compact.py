import datetime
import importlib.util
import io
import json
from pathlib import Path

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

spec = importlib.util.spec_from_file_location(
    "export_compact", Path(__file__).resolve().parents[1] / "scripts" / "export_compact.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def picks(n, tid0=0, month=1):
    t0 = datetime.datetime(2020, month, 1)
    return pa.table({
        "tid": [f"XX.S{(tid0 + i) % 7}." for i in range(n)],
        "cha": ["HH"] * n, "pha": ["P", "S"] * (n // 2) + ["P"] * (n % 2),
        "start": [t0 + datetime.timedelta(seconds=i) for i in range(n)],
        "peak": [t0 + datetime.timedelta(seconds=i + 1) for i in range(n)],
        "end": [t0 + datetime.timedelta(seconds=i + 2) for i in range(n)],
        "conf": [0.5] * n, "amp": [None] * n, "amp_vel": [1.0] * n, "rid": ["r"] * n,
    })


@pytest.fixture
def fs():
    f = fsspec.filesystem("memory")
    f.store.clear()
    f.pseudo_dirs.clear()
    f.pseudo_dirs.append("")
    return f


def put(fs, path, table):
    buf = io.BytesIO()
    pq.write_table(m.conform(table), buf)
    fs.pipe(path, buf.getvalue())


def seed(fs):
    months = {}
    for mo in (1, 2):
        keys = []
        for j in range(5):
            k = f"/src/picks/network=XX/year=2020/month={mo:02d}/f{j}.parquet"
            put(fs, k, picks(300, tid0=j, month=mo))
            keys.append(k)
        months[f"{mo:02d}"] = keys
    return months


def test_hash_is_order_independent_and_content_sensitive():
    t = m.conform(picks(50))
    assert m.content_hash(t) == m.content_hash(t.sort_by([("tid", "descending")]))
    changed = t.set_column(t.schema.get_field_index("conf"), "conf",
                           pa.array([0.6] * 50, pa.float32()))
    assert m.content_hash(t) != m.content_hash(changed)


def test_group_sources():
    g = m.group_sources(["b/picks/network=CI/year=2020/month=03/a.parquet",
                         "b/picks/network=CI/year=2020/month=04/b.parquet",
                         "b/manifests/x.json"])
    assert {k: dict(v) for k, v in g.items()} == {
        ("CI", "2020"): {"03": ["b/picks/network=CI/year=2020/month=03/a.parquet"],
                         "04": ["b/picks/network=CI/year=2020/month=04/b.parquet"]}}


def test_export_partition_preserves_rows_and_rolls_files(fs, monkeypatch):
    monkeypatch.setattr(m, "ROW_GROUP", 500)          # several row groups, so files can roll
    months = seed(fs)
    rec = m.export_partition(fs, "XX", "2020", months, "/dst", target_bytes=1, workers=2)
    assert rec["rows"] == 3000 and rec["source_objects"] == 10
    assert len(rec["files"]) > 1                       # tiny target: rolled
    out = pa.concat_tables([pq.read_table(io.BytesIO(fs.cat("/dst/picks/" + f))) for f in rec["files"]])
    src = pa.concat_tables([m.conform(pq.read_table(io.BytesIO(fs.cat(k))))
                            for ks in months.values() for k in ks])
    assert out.schema == m.PICK_SCHEMA
    assert m.content_hash(out) == m.content_hash(src) == int(rec["content_hash"])
    assert json.loads(fs.cat("/dst/_checksums/XX-2020.json"))["rows"] == 3000
    assert fs.exists(months["01"][0])                  # source untouched


def test_year_sorted_by_station(fs):
    months = seed(fs)
    rec = m.export_partition(fs, "XX", "2020", months, "/dst", 1 << 30, 2)
    t = pq.read_table(io.BytesIO(fs.cat("/dst/picks/" + rec["files"][0])))
    assert t["tid"].to_pylist() == sorted(t["tid"].to_pylist())


def test_metadata_copy_strips_manifest_files(fs):
    fs.pipe("/src/stations.parquet", b"x")
    fs.pipe("/src/runs/r.json", b"{}")
    fs.pipe("/src/manifests/a.json", json.dumps({"files": ["p"], "records": [1]}).encode())
    fs.pipe("/src/.backup/old.json", b"no")
    assert m.copy_metadata(fs, "/src", "/dst", 2) == 3
    assert json.loads(fs.cat("/dst/manifests/a.json")) == {"records": [1]}
    assert not fs.exists("/dst/.backup/old.json")


def test_finalize_refuses_incomplete(fs):
    with pytest.raises(SystemExit):
        m.finalize(fs, "/dst", {("XX", "2020")})
