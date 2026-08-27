from __future__ import annotations

from pathlib import Path

import pytest

from examples.cross_sectional_alpha_v5_infra_clean_120m.profile_runtime import (
    _cgroup_evidence,
    _cgroup_v2_snapshot,
    _read_smaps_rollup,
)
from qlib.contrib.model.cross_sectional_alpha_v5_execution import V5ExecutionError


def _write_cgroup_level(path: Path, *, current: int, high_events: int = 0) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "memory.current").write_text(str(current), encoding="utf-8")
    (path / "memory.max").write_text("max", encoding="utf-8")
    (path / "memory.high").write_text("max", encoding="utf-8")
    (path / "memory.swap.current").write_text("0", encoding="utf-8")
    (path / "memory.swap.max").write_text("max", encoding="utf-8")
    (path / "memory.events.local").write_text(
        f"low 0\nhigh {high_events}\nmax 0\noom 0\noom_kill 0\n",
        encoding="utf-8",
    )


def test_smaps_rollup_requires_complete_pss_uss_fields(tmp_path: Path) -> None:
    proc = tmp_path / "proc"
    pid_root = proc / "123"
    pid_root.mkdir(parents=True)
    complete = (
        "Rss: 100 kB\n"
        "Pss: 60 kB\n"
        "Pss_Anon: 30 kB\n"
        "Pss_File: 30 kB\n"
        "Pss_Shmem: 0 kB\n"
        "Private_Clean: 10 kB\n"
        "Private_Dirty: 20 kB\n"
        "Private_Hugetlb: 0 kB\n"
    )
    (pid_root / "smaps_rollup").write_text(complete, encoding="utf-8")
    values = _read_smaps_rollup(123, proc_root=proc)
    assert values["Pss"] == 60 * 1024

    (pid_root / "smaps_rollup").write_text(
        complete.replace("Pss_File: 30 kB\n", ""), encoding="utf-8"
    )
    with pytest.raises(V5ExecutionError, match="fields missing"):
        _read_smaps_rollup(123, proc_root=proc)


def test_cgroup_v2_evidence_uses_host_fallback_and_detects_events(
    tmp_path: Path,
) -> None:
    proc = tmp_path / "proc"
    pid_root = proc / "123"
    pid_root.mkdir(parents=True)
    (pid_root / "cgroup").write_text("0::/test.slice\n", encoding="utf-8")
    cgroup = tmp_path / "cgroup"
    cgroup.mkdir()
    (cgroup / "cgroup.controllers").write_text("cpu memory\n", encoding="utf-8")
    level = cgroup / "test.slice"
    _write_cgroup_level(level, current=10_000)
    before = _cgroup_v2_snapshot(123, proc_root=proc, cgroup_root=cgroup)
    _write_cgroup_level(level, current=20_000)
    after = _cgroup_v2_snapshot(123, proc_root=proc, cgroup_root=cgroup)
    evidence = _cgroup_evidence(before, after, host_available_bytes=1_000_000)
    assert evidence["effective_headroom_bytes"] == 1_000_000
    assert evidence["effective_headroom_source"] == "host_mem_available"
    assert evidence["events_local_deltas_zero"] is True
    assert evidence["maximum_swap_current_bytes"] == 0

    _write_cgroup_level(level, current=20_000, high_events=1)
    event_after = _cgroup_v2_snapshot(123, proc_root=proc, cgroup_root=cgroup)
    event_evidence = _cgroup_evidence(
        before, event_after, host_available_bytes=1_000_000
    )
    assert event_evidence["events_local_deltas_zero"] is False
    assert event_evidence["levels"][0]["events_local_delta"]["high"] == 1
