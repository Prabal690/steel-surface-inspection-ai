"""Read-only NVIDIA telemetry sampling for explicit GPU operations."""

from __future__ import annotations

import csv
import atexit
import json
import shutil
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any


def _query_nvidia_smi(fields: str) -> list[str] | None:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return None
    try:
        result = subprocess.run(
            [executable, f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=False)
    except (subprocess.TimeoutExpired, OSError):
        return None
    if result.returncode:
        return None
    try:
        return next(csv.reader([result.stdout.strip()], skipinitialspace=True))
    except (StopIteration, csv.Error):
        return None


def sample_gpu_telemetry() -> dict[str, Any]:
    fields = (
        "timestamp,utilization.gpu,temperature.gpu,clocks.current.sm,"
        "power.draw,pstate,clocks_throttle_reasons.hw_thermal_slowdown,"
        "clocks_throttle_reasons.sw_thermal_slowdown,"
        "clocks_throttle_reasons.hw_power_brake_slowdown")
    values = _query_nvidia_smi(fields)
    if values and len(values) == 9:
        parsed: dict[str, Any] = {
            "timestamp": values[0],
            "gpu_utilization_percent": _parse_number(values[1]),
            "temperature_c": _parse_number(values[2]),
            "sm_clock_mhz": _parse_number(values[3]),
            "power_w": _parse_number(values[4]),
            "power_state": values[5],
            "thermal_throttle": _active(values[6]) or _active(values[7]),
            "power_brake": _active(values[8]),
        }
        return parsed

    basic = _query_nvidia_smi(
        "timestamp,utilization.gpu,temperature.gpu,clocks.current.sm,power.draw,pstate")
    if basic and len(basic) == 6:
        return {
            "timestamp": basic[0],
            "gpu_utilization_percent": _parse_number(basic[1]),
            "temperature_c": _parse_number(basic[2]),
            "sm_clock_mhz": _parse_number(basic[3]),
            "power_w": _parse_number(basic[4]),
            "power_state": basic[5],
            "thermal_throttle": None,
            "power_brake": None,
        }
    return {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "gpu_utilization_percent": None,
        "temperature_c": None,
        "sm_clock_mhz": None,
        "power_w": None,
        "power_state": None,
        "thermal_throttle": None,
        "power_brake": None,
        "telemetry_available": False,
    }


def _parse_number(value: str) -> float | None:
    value = value.strip()
    if not value or value.lower() in {"[not supported]", "n/a"}:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _active(value: str) -> bool | None:
    normalized = value.strip().lower()
    if "not active" in normalized:
        return False
    if normalized in {"[not supported]", "n/a", ""}:
        return None
    if normalized == "active":
        return True
    return None


class HardwareTelemetry:
    """Poll hardware read-only and atomically persist samples to one JSON file."""

    def __init__(self, path: str | Path, interval_seconds: float = 2.0):
        if interval_seconds <= 0:
            raise ValueError("Telemetry interval must be positive")
        self.path = Path(path)
        self.interval_seconds = float(interval_seconds)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[dict[str, Any]] = []

    def __enter__(self) -> "HardwareTelemetry":
        self.start()
        return self

    def start(self) -> None:
        if self._thread is not None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(
            target=self._collect, name="gpu-telemetry", daemon=True)
        self._thread.start()
        atexit.register(self.stop)

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.stop()

    def stop(self) -> None:
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join(timeout=max(self.interval_seconds + 7, 10))
        self._persist()
        warnings = self.throttling_warnings()
        for warning in warnings:
            print(f"WARNING: {warning}", flush=True)
        self._thread = None

    def _collect(self) -> None:
        while not self._stop.is_set():
            sample = sample_gpu_telemetry()
            sample["elapsed_monotonic_seconds"] = time.monotonic()
            self.samples.append(sample)
            self._persist()
            self._stop.wait(self.interval_seconds)

    def _persist(self) -> None:
        document = {
            "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "sample_interval_seconds": self.interval_seconds,
            "samples": self.samples,
            "summary": self.summary(),
            "test_split_used": False,
        }
        temporary = self.path.with_name(self.path.name + ".tmp")
        temporary.write_text(json.dumps(document, indent=2), encoding="utf-8")
        temporary.replace(self.path)

    def summary(self) -> dict[str, Any]:
        temps = [row["temperature_c"] for row in self.samples
                 if row.get("temperature_c") is not None]
        clocks = [row["sm_clock_mhz"] for row in self.samples
                  if row.get("sm_clock_mhz") is not None]
        utilization = [row["gpu_utilization_percent"] for row in self.samples
                       if row.get("gpu_utilization_percent") is not None]
        throttle = [row["thermal_throttle"] for row in self.samples
                    if row.get("thermal_throttle") is not None]
        return {
            "sample_count": len(self.samples),
            "max_temperature_c": max(temps) if temps else None,
            "mean_sm_clock_mhz": sum(clocks) / len(clocks) if clocks else None,
            "mean_gpu_utilization_percent": (
                sum(utilization) / len(utilization) if utilization else None),
            "thermal_throttle_samples": sum(value is True for value in throttle),
            "power_brake_samples": sum(
                row.get("power_brake") is True for row in self.samples),
        }

    def throttling_warnings(self) -> list[str]:
        summary = self.summary()
        warnings = []
        if summary["thermal_throttle_samples"]:
            warnings.append(
                f"GPU reported thermal slowdown in "
                f"{summary['thermal_throttle_samples']} telemetry samples")
        if summary["power_brake_samples"]:
            warnings.append(
                f"GPU reported power-brake throttling in "
                f"{summary['power_brake_samples']} telemetry samples")
        if summary["max_temperature_c"] is not None \
                and summary["max_temperature_c"] >= 85:
            warnings.append(
                f"GPU reached {summary['max_temperature_c']:.1f} C; "
                "check cooling and clock stability")
        return warnings
