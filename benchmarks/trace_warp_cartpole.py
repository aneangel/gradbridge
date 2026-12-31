"""Measure CUDA activities inside synchronized CartPole ranges."""

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("trace", type=Path)
trace = parser.parse_args().trace
db = sqlite3.connect(trace.resolve().as_uri() + "?mode=ro", uri=True)
rows = {}
for start, end, label in db.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE 'cart_%'"):
    kernels = list(
        db.execute("SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start>=? AND end<=?", (start, end))
    )
    copies = list(
        db.execute(
            "SELECT copyKind,bytes,end-start FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start>=? AND end<=?",
            (start, end),
        )
    )
    calls = list(
        db.execute(
            "SELECT value,end-start FROM CUPTI_ACTIVITY_KIND_RUNTIME JOIN StringIds ON id=nameId WHERE start>=? AND end<=?",
            (start, end),
        )
    )
    clears = db.execute(
        "SELECT count(*) FROM CUPTI_ACTIVITY_KIND_MEMSET WHERE start>=? AND end<=?", (start, end)
    ).fetchone()[0]
    launch = [dt for name, dt in calls if "LaunchKernel" in name or "GraphLaunch" in name]
    sync = [dt for name, dt in calls if "Synchronize" in name]
    rec = dict(
        memsets=clears,
        copies=len(copies),
        graph_launches=sum("GraphLaunch" in n for n, _ in calls),
        runtime_calls=len(calls),
        kernels=len(kernels),
        kernel_us=sum(b - a for a, b in kernels) / 1000,
        copy_us=sum(t for _, _, t in copies) / 1000,
        host_copy_bytes=sum(b for k, b, _ in copies if k in (1, 2)),
        device_copy_bytes=sum(b for k, b, _ in copies if k == 8),
        launches=len(launch),
        launch_api_us=sum(launch) / 1000,
        syncs=len(sync),
        sync_api_us=sum(sync) / 1000,
        wall_us=(end - start) / 1000,
    )
    rows.setdefault(label, []).append(rec)
for key, items in rows.items():
    print(key, {k: round(float(np.median([item[k] for item in items])), 3) for k in items[0]})
    assert len(items) == 5
if "cart_fused" in rows:
    assert set(rows) == {"cart_whole", "cart_direct", "cart_fused", "cart_same_kernel"}
    for row in rows["cart_fused"] + rows["cart_same_kernel"]:
        assert row["kernels"] == 1
    checked = [row for items in rows.values() for row in items]
else:
    assert set(rows) == {"cart_whole", "cart_direct", "cart_bridge"}
    checked = rows["cart_whole"]
for row in checked:
    assert row["launches"] == row["graph_launches"] == 1
    assert row["host_copy_bytes"] == row["syncs"] == 0
    assert row["kernels"] > 0
trace.with_suffix(".json").write_text(json.dumps(rows, indent=2))
