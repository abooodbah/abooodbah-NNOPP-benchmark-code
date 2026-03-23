from __future__ import annotations

import json
import os
import signal
import socket
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

from runtime_paths import ROOT
from runtime_common import (
    command_exists,
    ensure_dir,
    read_json,
    safe_run,
    utc_now,
    write_json,
)


DEFAULT_TELEMETRY_PROFILE = (
    ROOT / "tools" / "assets" / "observed" / "telemetry" / "h100_sxm_capability_v1.json"
)

DCGM_FIELDS: tuple[tuple[str, int, str], ...] = (
    ("DRAMA", 1005, "dram_active"),
    ("PCITX", 1009, "pcie_tx_bytes"),
    ("PCIRX", 1010, "pcie_rx_bytes"),
    ("NVLTX", 1011, "nvlink_tx_bytes"),
    ("NVLRX", 1012, "nvlink_rx_bytes"),
)


def resolve_profile_path(profile_path: str | Path | None) -> Path:
    if profile_path is None:
        return DEFAULT_TELEMETRY_PROFILE
    path = Path(profile_path)
    if not path.is_absolute():
        path = ROOT / path
    return path


def load_telemetry_profile(profile_path: str | Path | None) -> dict[str, Any]:
    path = resolve_profile_path(profile_path)
    return read_json(path)


def visible_gpu_ids(visible_gpu_count: int) -> list[int]:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    parsed: list[int] = []
    if raw:
        for token in raw.split(","):
            stripped = token.strip()
            if stripped.isdigit():
                parsed.append(int(stripped))
    if parsed:
        return parsed[:visible_gpu_count] if visible_gpu_count > 0 else parsed
    return list(range(max(visible_gpu_count, 0)))


def capture_command(path: Path, command: list[str]) -> dict[str, Any]:
    code, out, err = safe_run(command)
    payload = {
        "captured_at": utc_now(),
        "command": command,
        "returncode": code,
        "stdout": out,
        "stderr": err,
    }
    write_json(path, payload)
    return payload


def read_infiniband_rates() -> list[str]:
    rates: list[str] = []
    for rate_path in Path("/sys/class/infiniband").glob("*/ports/*/rate"):
        try:
            value = rate_path.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if value:
            rates.append(value)
    return sorted(set(rates))


def parse_hca_names(ibv_list_payload: dict[str, Any]) -> list[str]:
    output = "\n".join(
        part for part in (ibv_list_payload.get("stdout"), ibv_list_payload.get("stderr")) if part
    )
    hcas: list[str] = []
    for line in output.splitlines():
        stripped = line.strip()
        if stripped.startswith("mlx"):
            hcas.append(stripped)
    return hcas


def collect_node_fabric_inventory(
    node_dir: Path,
    expected_visible_gpu_count: int,
) -> dict[str, Any]:
    ensure_dir(node_dir)
    summary: dict[str, Any] = {
        "captured_at": utc_now(),
        "hostname": socket.gethostname(),
        "expected_visible_gpu_count": expected_visible_gpu_count,
        "status": "captured",
        "tool_refs": {},
        "hca_names": [],
        "infiniband_link_rates": read_infiniband_rates(),
    }

    if command_exists("nvidia-smi"):
        topo_payload = capture_command(node_dir / "nvidia_topology.json", ["nvidia-smi", "topo", "-m"])
        summary["tool_refs"]["nvidia_topology"] = "nvidia_topology.json"
        summary["nvidia_topology_status"] = "captured" if topo_payload["returncode"] == 0 else "failed"
    else:
        summary["nvidia_topology_status"] = "missing"

    if command_exists("ibv_devinfo"):
        ibv_payload = capture_command(node_dir / "ibv_devinfo_list.json", ["ibv_devinfo", "-l"])
        summary["tool_refs"]["ibv_devinfo"] = "ibv_devinfo_list.json"
        summary["hca_names"] = parse_hca_names(ibv_payload)
    else:
        ibv_payload = {"returncode": 127, "stdout": "", "stderr": "missing"}

    if command_exists("ibstat"):
        ibstat_payload = capture_command(node_dir / "ibstat.json", ["ibstat"])
        summary["tool_refs"]["ibstat"] = "ibstat.json"
        summary["ibstat_status"] = "captured" if ibstat_payload["returncode"] == 0 else "failed"
    else:
        summary["ibstat_status"] = "missing"

    first_hca = summary["hca_names"][0] if summary["hca_names"] else None
    if command_exists("perfquery") and first_hca:
        perfquery_payload = capture_command(
            node_dir / "perfquery_probe.json",
            ["perfquery", "-x", "-C", first_hca, "-P", "1"],
        )
        joined_output = "\n".join(
            part for part in (perfquery_payload.get("stdout"), perfquery_payload.get("stderr")) if part
        ).lower()
        if perfquery_payload["returncode"] == 0:
            perfquery_status = "captured"
            reason = "perfquery returned successfully."
        elif "umad" in joined_output or "failed to open" in joined_output:
            perfquery_status = "permission_blocked"
            reason = "perfquery could not open the UMAD port from the user worker shell."
        else:
            perfquery_status = "failed"
            reason = joined_output or "perfquery returned a non-zero exit code."
        summary["tool_refs"]["perfquery_probe"] = "perfquery_probe.json"
    elif command_exists("perfquery"):
        perfquery_status = "not_applicable"
        reason = "No HCA name was discovered for the node."
    else:
        perfquery_status = "missing"
        reason = "perfquery is not installed on the worker image."
    summary["perfquery_probe"] = {
        "status": perfquery_status,
        "reason": reason,
        "hca_name": first_hca,
    }
    return summary


def _numeric_matrix_values(testcase: dict[str, Any]) -> list[float]:
    values: list[float] = []
    for row in testcase.get("bandwidth_matrix", []):
        for value in row:
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                continue
            values.append(numeric)
    return values


def _nvbandwidth_tests(visible_gpu_count: int) -> list[str]:
    tests = [
        "host_to_device_memcpy_ce",
        "device_to_host_memcpy_ce",
    ]
    if visible_gpu_count >= 2:
        tests.extend(
            [
                "device_to_device_memcpy_write_ce",
                "device_to_device_bidirectional_memcpy_write_ce",
            ]
        )
    return tests


def run_nvbandwidth_suite(node_dir: Path, visible_gpu_count: int) -> dict[str, Any]:
    raw_dir = node_dir / "nvbandwidth"
    ensure_dir(raw_dir)
    if not command_exists("nvbandwidth"):
        return {
            "captured_at": utc_now(),
            "hostname": socket.gethostname(),
            "status": "tool_missing",
            "collector": "nvbandwidth",
            "reason": "nvbandwidth is not installed on the worker image.",
            "avg_memory_bandwidth_gbps": None,
            "local_bandwidth_scope": "unavailable",
            "per_test": [],
        }

    per_test: list[dict[str, Any]] = []
    host_to_device = None
    device_to_host = None
    peer_write = None
    peer_bidirectional = None
    version = None
    driver_version = None
    cuda_runtime_version = None

    for testcase in _nvbandwidth_tests(visible_gpu_count):
        command = ["nvbandwidth", "-t", testcase, "-b", "64", "-i", "1", "-j"]
        code, out, err = safe_run(command)
        payload: dict[str, Any] = {
            "captured_at": utc_now(),
            "command": command,
            "returncode": code,
            "stdout": out,
            "stderr": err,
        }
        parsed_payload: dict[str, Any] | None = None
        if out.strip().startswith("{"):
            try:
                parsed_payload = json.loads(out)
            except json.JSONDecodeError:
                parsed_payload = None
        if parsed_payload is not None:
            payload["parsed"] = parsed_payload
            nv_payload = parsed_payload.get("nvbandwidth", {})
            version = version or nv_payload.get("version") or nv_payload.get("git_version")
            driver_version = driver_version or nv_payload.get("Driver Version")
            cuda_runtime_version = cuda_runtime_version or nv_payload.get("CUDA Runtime Version")
            testcase_payload = (nv_payload.get("testcases") or [{}])[0]
            numeric_values = _numeric_matrix_values(testcase_payload)
            mean_gbps = statistics.mean(numeric_values) if numeric_values else None
            test_status = testcase_payload.get("status")
            if testcase == "host_to_device_memcpy_ce":
                host_to_device = mean_gbps
            elif testcase == "device_to_host_memcpy_ce":
                device_to_host = mean_gbps
            elif testcase == "device_to_device_memcpy_write_ce":
                peer_write = mean_gbps
            elif testcase == "device_to_device_bidirectional_memcpy_write_ce":
                peer_bidirectional = mean_gbps
        else:
            test_status = "failed"
            mean_gbps = None
        raw_name = f"{testcase}.json"
        write_json(raw_dir / raw_name, payload)
        per_test.append(
            {
                "name": testcase,
                "status": test_status,
                "mean_gbps": mean_gbps,
                "raw_ref": f"node_telemetry/{socket.gethostname()}/nvbandwidth/{raw_name}",
            }
        )

    best_metric = peer_bidirectional or peer_write or host_to_device or device_to_host
    if peer_bidirectional or peer_write:
        local_scope = "local_peer_interconnect"
        status = "captured"
        evidence_tier = "bandwidth_complete"
    elif host_to_device or device_to_host:
        local_scope = "host_device_only"
        status = "captured"
        evidence_tier = "bounded_unavailable"
    else:
        local_scope = "unavailable"
        status = "unavailable"
        evidence_tier = "communication_only"

    return {
        "captured_at": utc_now(),
        "hostname": socket.gethostname(),
        "collector": "nvbandwidth",
        "status": status,
        "reason": "nvbandwidth produced numeric local bandwidth output." if best_metric is not None else "nvbandwidth did not produce a numeric bandwidth metric.",
        "tool_version": version,
        "driver_version": driver_version,
        "cuda_runtime_version": cuda_runtime_version,
        "visible_gpu_count": visible_gpu_count,
        "avg_memory_bandwidth_gbps": best_metric,
        "host_to_device_gbps": host_to_device,
        "device_to_host_gbps": device_to_host,
        "device_to_device_write_gbps_mean": peer_write,
        "device_to_device_bidirectional_write_gbps_mean": peer_bidirectional,
        "local_bandwidth_scope": local_scope,
        "evidence_tier": evidence_tier,
        "per_test": per_test,
    }


class DcgmSampler:
    def __init__(self, node_dir: Path, poll_interval_ms: int, gpu_ids: list[int]) -> None:
        self.node_dir = node_dir
        self.poll_interval_ms = poll_interval_ms
        self.gpu_ids = gpu_ids
        self.dcgm_dir = node_dir / "dcgm"
        self.hostengine_proc: subprocess.Popen[str] | None = None
        self.dmon_proc: subprocess.Popen[str] | None = None
        self.output_handle: Any = None
        self.hostengine_log_handle: Any = None
        self.sock_path = self.dcgm_dir / "dcgm.sock"
        self.pid_path = self.dcgm_dir / "hostengine.pid"
        self.hostengine_log_path = self.dcgm_dir / "hostengine.log"
        self.raw_dmon_path = self.dcgm_dir / "dmon_raw.txt"
        self.discovery_ref = None
        self.profile_ref = None
        self.error: str | None = None
        self.started = False

    def _read_hostengine_pid(self) -> int | None:
        if not self.pid_path.exists():
            return None
        try:
            return int(self.pid_path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            return None

    def _kill_pid(self, pid: int | None) -> None:
        if pid is None:
            return
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        except PermissionError:
            return
        deadline = time.time() + 5
        while time.time() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.2)
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        except PermissionError:
            return

    def start(self) -> None:
        ensure_dir(self.dcgm_dir)
        if not command_exists("dcgmi") or not command_exists("nv-hostengine"):
            self.error = "dcgmi or nv-hostengine is unavailable."
            return
        self.hostengine_log_handle = self.hostengine_log_path.open("w", encoding="utf-8")
        self.hostengine_proc = subprocess.Popen(
            [
                "nv-hostengine",
                "-n",
                "--pid",
                str(self.pid_path),
                "-d",
                str(self.sock_path),
            ],
            stdout=self.hostengine_log_handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
        time.sleep(3)
        host = f"unix://{self.sock_path}"
        discovery_payload = capture_command(
            self.dcgm_dir / "discovery.json",
            ["dcgmi", "discovery", "--host", host, "-l"],
        )
        self.discovery_ref = "node_telemetry/{}/dcgm/discovery.json".format(socket.gethostname())
        profile_payload = capture_command(
            self.dcgm_dir / "profile_fields.json",
            ["dcgmi", "profile", "--host", host, "-l"],
        )
        self.profile_ref = "node_telemetry/{}/dcgm/profile_fields.json".format(socket.gethostname())
        if discovery_payload["returncode"] != 0:
            self.error = discovery_payload["stderr"] or discovery_payload["stdout"] or "dcgmi discovery failed."
            self.stop()
            return
        entity_ids = self.gpu_ids or [0]
        self.output_handle = self.raw_dmon_path.open("w", encoding="utf-8")
        self.dmon_proc = subprocess.Popen(
            [
                "dcgmi",
                "dmon",
                "--host",
                host,
                "-i",
                ",".join(str(item) for item in entity_ids),
                "-e",
                ",".join(str(field_id) for _, field_id, _ in DCGM_FIELDS),
                "-d",
                str(self.poll_interval_ms),
            ],
            stdout=self.output_handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
        time.sleep(1)
        self.started = True

    def _terminate(self, proc: subprocess.Popen[str] | None) -> None:
        if proc is None or proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)

    def stop(self) -> dict[str, Any]:
        if self.dmon_proc is not None:
            self._terminate(self.dmon_proc)
            self.dmon_proc = None
        if self.output_handle is not None:
            self.output_handle.close()
            self.output_handle = None
        if self.hostengine_proc is not None:
            self._terminate(self.hostengine_proc)
            self.hostengine_proc = None
        self._kill_pid(self._read_hostengine_pid())
        if self.hostengine_log_handle is not None:
            self.hostengine_log_handle.close()
            self.hostengine_log_handle = None
        for path in (self.pid_path, self.sock_path):
            try:
                path.unlink()
            except FileNotFoundError:
                pass
            except OSError:
                pass
        return self.summary()

    def summary(self) -> dict[str, Any]:
        if self.error:
            return {
                "captured_at": utc_now(),
                "hostname": socket.gethostname(),
                "status": "failed",
                "reason": self.error,
                "field_ids": [field_id for _, field_id, _ in DCGM_FIELDS],
                "raw_ref": f"node_telemetry/{socket.gethostname()}/dcgm/dmon_raw.txt",
                "discovery_ref": self.discovery_ref,
                "profile_fields_ref": self.profile_ref,
            }
        if not self.raw_dmon_path.exists():
            return {
                "captured_at": utc_now(),
                "hostname": socket.gethostname(),
                "status": "not_started",
                "reason": "DCGM sampler was not started.",
                "field_ids": [field_id for _, field_id, _ in DCGM_FIELDS],
                "raw_ref": f"node_telemetry/{socket.gethostname()}/dcgm/dmon_raw.txt",
                "discovery_ref": self.discovery_ref,
                "profile_fields_ref": self.profile_ref,
            }

        field_values: dict[str, list[float]] = {field_name: [] for _, _, field_name in DCGM_FIELDS}
        raw_text = self.raw_dmon_path.read_text(encoding="utf-8")
        for raw_line in raw_text.splitlines():
            stripped = raw_line.strip()
            if not stripped.startswith("GPU"):
                continue
            parts = stripped.split()
            if len(parts) < 2 + len(DCGM_FIELDS):
                continue
            values = parts[2 : 2 + len(DCGM_FIELDS)]
            for (_, _, field_name), value in zip(DCGM_FIELDS, values, strict=False):
                if value == "N/A":
                    continue
                try:
                    field_values[field_name].append(float(value))
                except ValueError:
                    continue

        aggregates: dict[str, Any] = {}
        any_numeric = False
        for _, _, field_name in DCGM_FIELDS:
            values = field_values[field_name]
            if values:
                any_numeric = True
                aggregates[field_name] = {
                    "mean": statistics.mean(values),
                    "max": max(values),
                    "sample_count": len(values),
                }
            else:
                aggregates[field_name] = {
                    "mean": None,
                    "max": None,
                    "sample_count": 0,
                }
        return {
            "captured_at": utc_now(),
            "hostname": socket.gethostname(),
            "status": "captured" if any_numeric else "captured_no_numeric",
            "reason": "DCGM dmon sampled bandwidth-adjacent counters." if any_numeric else "DCGM dmon started but did not yield numeric samples.",
            "field_ids": [field_id for _, field_id, _ in DCGM_FIELDS],
            "field_aggregates": aggregates,
            "raw_ref": f"node_telemetry/{socket.gethostname()}/dcgm/dmon_raw.txt",
            "discovery_ref": self.discovery_ref,
            "profile_fields_ref": self.profile_ref,
        }


def start_node_telemetry(
    output_dir: Path,
    profile: dict[str, Any],
    visible_gpu_count: int,
    dcgm_poll_ms: int,
) -> dict[str, Any]:
    hostname = socket.gethostname()
    node_dir = output_dir / "node_telemetry" / hostname
    ensure_dir(node_dir)
    fabric_inventory = collect_node_fabric_inventory(node_dir, visible_gpu_count)
    write_json(node_dir / "fabric_inventory_node.json", fabric_inventory)
    bandwidth_summary = run_nvbandwidth_suite(node_dir, visible_gpu_count)
    write_json(node_dir / "nvbandwidth_summary.json", bandwidth_summary)
    dcgm_sampler = DcgmSampler(node_dir=node_dir, poll_interval_ms=dcgm_poll_ms, gpu_ids=visible_gpu_ids(visible_gpu_count))
    dcgm_sampler.start()
    write_json(
        node_dir / "telemetry_profile.json",
        {
            "captured_at": utc_now(),
            "hostname": hostname,
            "profile_path": str(resolve_profile_path(None).relative_to(ROOT)).replace("\\", "/"),
            "profile_id": profile.get("profile_id"),
        },
    )
    return {
        "hostname": hostname,
        "node_dir": node_dir,
        "fabric_inventory": fabric_inventory,
        "bandwidth_summary": bandwidth_summary,
        "dcgm_sampler": dcgm_sampler,
    }


def finish_node_telemetry(context: dict[str, Any]) -> dict[str, Any]:
    dcgm_summary = context["dcgm_sampler"].stop()
    write_json(context["node_dir"] / "dcgm_metrics.json", dcgm_summary)
    return dcgm_summary


def aggregate_run_telemetry(
    output_dir: Path,
    profile: dict[str, Any],
    world_size: int,
    node_count: int,
    profiler_summary: dict[str, Any],
) -> dict[str, Any]:
    node_root = output_dir / "node_telemetry"
    node_dirs = sorted(child for child in node_root.iterdir() if child.is_dir()) if node_root.exists() else []
    nodes: list[dict[str, Any]] = []
    local_bandwidth_values: list[float] = []
    dcgm_statuses: list[str] = []
    perfquery_statuses: list[str] = []
    tool_refs: dict[str, Any] = {}

    for node_dir in node_dirs:
        fabric_path = node_dir / "fabric_inventory_node.json"
        bandwidth_path = node_dir / "nvbandwidth_summary.json"
        dcgm_path = node_dir / "dcgm_metrics.json"
        if not fabric_path.exists() or not bandwidth_path.exists():
            continue
        fabric = read_json(fabric_path)
        bandwidth = read_json(bandwidth_path)
        dcgm = read_json(dcgm_path) if dcgm_path.exists() else {
            "status": "missing",
            "reason": "dcgm_metrics.json was not produced.",
        }
        if bandwidth.get("avg_memory_bandwidth_gbps") is not None:
            local_bandwidth_values.append(float(bandwidth["avg_memory_bandwidth_gbps"]))
        dcgm_statuses.append(str(dcgm.get("status")))
        perfquery_statuses.append(str(fabric.get("perfquery_probe", {}).get("status")))
        tool_refs[node_dir.name] = {
            "fabric_inventory": f"node_telemetry/{node_dir.name}/fabric_inventory_node.json",
            "nvbandwidth_summary": f"node_telemetry/{node_dir.name}/nvbandwidth_summary.json",
            "dcgm_metrics": f"node_telemetry/{node_dir.name}/dcgm_metrics.json",
        }
        nodes.append(
            {
                "hostname": node_dir.name,
                "fabric_inventory_ref": tool_refs[node_dir.name]["fabric_inventory"],
                "nvbandwidth_summary_ref": tool_refs[node_dir.name]["nvbandwidth_summary"],
                "dcgm_metrics_ref": tool_refs[node_dir.name]["dcgm_metrics"],
                "local_bandwidth_gbps": bandwidth.get("avg_memory_bandwidth_gbps"),
                "local_bandwidth_scope": bandwidth.get("local_bandwidth_scope"),
                "perfquery_probe": fabric.get("perfquery_probe"),
                "infiniband_link_rates": fabric.get("infiniband_link_rates", []),
                "hca_names": fabric.get("hca_names", []),
                "dcgm_status": dcgm.get("status"),
            }
        )

    local_bandwidth_status = (
        "captured"
        if len(local_bandwidth_values) == node_count and node_count > 0
        else "partial"
        if local_bandwidth_values
        else "unavailable"
    )
    if node_count == 1 and local_bandwidth_status == "captured":
        evidence_tier = "bandwidth_complete"
    elif local_bandwidth_values:
        evidence_tier = "bounded_unavailable"
    elif profiler_summary.get("status") == "captured":
        evidence_tier = "communication_only"
    else:
        evidence_tier = "bounded_unavailable"

    if node_count == 1:
        inter_node_counter_status = "not_applicable"
        inter_node_counter_reason = "Inter-node fabric counters do not apply to single-node runs."
    elif any(status == "captured" for status in perfquery_statuses):
        inter_node_counter_status = "captured"
        inter_node_counter_reason = "A fabric counter collector returned successfully."
    elif any(status == "permission_blocked" for status in perfquery_statuses):
        inter_node_counter_status = "permission_blocked"
        inter_node_counter_reason = "perfquery is installed but cannot open the UMAD port under the worker job shell."
    elif any(status == "missing" for status in perfquery_statuses):
        inter_node_counter_status = "missing"
        inter_node_counter_reason = "No inter-node counter collector is installed."
    else:
        inter_node_counter_status = "unavailable"
        inter_node_counter_reason = "No inter-node fabric counter result was produced."

    if any(status == "captured" for status in dcgm_statuses):
        dcgm_status = "captured"
    elif any(status == "failed" for status in dcgm_statuses):
        dcgm_status = "failed"
    elif any(status == "captured_no_numeric" for status in dcgm_statuses):
        dcgm_status = "captured_no_numeric"
    else:
        dcgm_status = "missing"

    bandwidth_summary = {
        "generated_at": utc_now(),
        "profile_id": profile.get("profile_id"),
        "status": local_bandwidth_status,
        "reason": (
            "Validated local bandwidth metrics were captured from every expected node."
            if local_bandwidth_status == "captured"
            else "Bandwidth capture is partial or unavailable; inspect node-level sidecars."
        ),
        "avg_memory_bandwidth_gbps": statistics.mean(local_bandwidth_values) if local_bandwidth_values else None,
        "bandwidth_aggregate_gbps": {
            "mean": statistics.mean(local_bandwidth_values) if local_bandwidth_values else None,
            "min": min(local_bandwidth_values) if local_bandwidth_values else None,
            "max": max(local_bandwidth_values) if local_bandwidth_values else None,
            "sample_count": len(local_bandwidth_values),
        },
        "node_count_expected": node_count,
        "node_count_captured": len(local_bandwidth_values),
        "world_size": world_size,
        "local_bandwidth_scope": "local_memory_and_intra_node_peer_bandwidth",
        "inter_node_fabric_counter_status": inter_node_counter_status,
        "inter_node_fabric_counter_reason": inter_node_counter_reason,
        "dcgm_counter_status": dcgm_status,
        "evidence_tier": evidence_tier,
        "per_node_results": nodes,
        "tool_refs": tool_refs,
    }

    fabric_inventory = {
        "generated_at": utc_now(),
        "profile_id": profile.get("profile_id"),
        "status": "captured" if len(nodes) == node_count else "partial",
        "node_count_expected": node_count,
        "node_count_captured": len(nodes),
        "nodes": nodes,
    }

    dcgm_metrics = {
        "generated_at": utc_now(),
        "profile_id": profile.get("profile_id"),
        "status": dcgm_status,
        "reason": (
            "DCGM counters were captured on at least one node." if dcgm_status == "captured" else "DCGM counters were unavailable or non-numeric."
        ),
        "node_refs": [item["dcgm_metrics_ref"] for item in nodes],
    }

    telemetry_capability = {
        "generated_at": utc_now(),
        "profile_id": profile.get("profile_id"),
        "node_count_expected": node_count,
        "node_count_captured": len(nodes),
        "surfaces": {
            "local_bandwidth": {
                "status": local_bandwidth_status,
                "requirement_mode": "strict_numeric",
                "collector": "nvbandwidth",
                "scope": "local_memory_and_intra_node_peer_bandwidth",
                "reason": bandwidth_summary["reason"],
            },
            "fabric_inventory": {
                "status": fabric_inventory["status"],
                "requirement_mode": "required_metadata",
                "collectors": profile.get("surfaces", {}).get("fabric_inventory", {}).get("collectors", []),
                "reason": "Node-local fabric inventory sidecars were written."
                if nodes
                else "No node-local fabric inventory sidecars were found.",
            },
            "inter_node_fabric_counters": {
                "status": inter_node_counter_status,
                "requirement_mode": "bounded_if_permission_blocked" if node_count > 1 else "not_applicable",
                "collector": profile.get("surfaces", {}).get("inter_node_fabric_counters", {}).get("collector"),
                "reason": inter_node_counter_reason,
            },
            "dcgm_counters": {
                "status": dcgm_status,
                "requirement_mode": "advisory_optional",
                "collectors": profile.get("surfaces", {}).get("dcgm_counters", {}).get("collectors", []),
                "reason": dcgm_metrics["reason"],
            },
            "communication_isolation": {
                "status": profiler_summary.get("status"),
                "requirement_mode": "strict_numeric",
                "collector": "torch_profiler",
                "reason": "Torch profiler emitted compute-vs-communication timing." if profiler_summary.get("status") == "captured" else "Torch profiler did not produce a captured summary.",
            },
        },
        "node_refs": tool_refs,
    }

    return {
        "bandwidth_summary": bandwidth_summary,
        "fabric_inventory": fabric_inventory,
        "dcgm_metrics": dcgm_metrics,
        "telemetry_capability": telemetry_capability,
    }
