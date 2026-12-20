"""Atomic queue state, stale-process recovery, and a single-run process lock."""

from __future__ import annotations

import ctypes
import json
import os
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from src.config import PROJECT_ROOT

QUEUE_DIR = PROJECT_ROOT / "outputs" / "queue"
STATE_PATH = QUEUE_DIR / "state.json"
LOCK_PATH = QUEUE_DIR / "active.lock"

VALID_STATES = {
    "PENDING", "RUNNING", "PAUSED", "COMPLETED", "FAILED",
    "CANCELLED", "INTERRUPTED",
}


def atomic_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(temporary, path)


class QueueStore:
    def __init__(self, path: str | Path = STATE_PATH):
        self.path = Path(path)

    def load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"version": 1, "queues": []}
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if data.get("version") != 1 or not isinstance(data.get("queues"), list):
            raise ValueError(f"Unrecognized or corrupt queue state: {self.path}")
        return data

    def save(self, data: dict[str, Any]) -> None:
        data["updated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        atomic_json(self.path, data)

    def create_queue(self, name: str, jobs: list[dict[str, Any]],
                     config_path: str | None = None) -> str:
        state = self.load()
        queue_id = f"Q_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        queue = {
            "queue_id": queue_id,
            "queue_name": name,
            "status": "PENDING",
            "config_path": config_path,
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "jobs": [],
        }
        for position, job in enumerate(jobs, 1):
            record = dict(job)
            record.update({
                "status": "PENDING",
                "queue_id": queue_id,
                "queue_position": position,
                "queue_total": len(jobs),
                "attempts": 0,
            })
            queue["jobs"].append(record)
        state["queues"].append(queue)
        self.save(state)
        return queue_id

    def find_job(self, experiment_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        state = self.load()
        for queue in reversed(state["queues"]):
            for job in queue["jobs"]:
                if job.get("experiment_id") == experiment_id:
                    return queue, job
        raise KeyError(f"Experiment {experiment_id!r} is not registered in {self.path}")

    def update_job(self, experiment_id: str, **updates: Any) -> dict[str, Any]:
        queue, job = self.find_job(experiment_id)
        if "status" in updates and updates["status"] not in VALID_STATES:
            raise ValueError(f"Unsupported queue state: {updates['status']}")
        job.update(updates)
        if updates.get("status") in {"FAILED", "CANCELLED", "INTERRUPTED"}:
            queue["status"] = updates["status"]
        elif updates.get("status") == "RUNNING":
            queue["status"] = "RUNNING"
        elif all(item.get("status") == "COMPLETED" for item in queue["jobs"]):
            queue["status"] = "COMPLETED"
        state = self.load()
        for stored_queue in state["queues"]:
            if stored_queue["queue_id"] == queue["queue_id"]:
                stored_queue.update(queue)
                break
        self.save(state)
        return job

    def list_jobs(self) -> list[dict[str, Any]]:
        result = []
        for queue in self.load()["queues"]:
            result.extend(queue["jobs"])
        return result

    def recover_stale_jobs(self) -> list[str]:
        state = self.load()
        recovered = []
        for queue in state["queues"]:
            for job in queue["jobs"]:
                if job.get("status") not in {"RUNNING", "PAUSED"}:
                    continue
                pid = job.get("pid")
                if pid and process_is_alive(int(pid)):
                    continue
                job["status"] = "INTERRUPTED"
                job["recovered_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
                recovered.append(job["experiment_id"])
                queue["status"] = "INTERRUPTED"
        if recovered:
            self.save(state)
        return recovered


def process_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        return _windows_process_is_alive(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _windows_process_is_alive(pid: int) -> bool:
    """Query process exit status without sending it a signal or terminating it."""
    from ctypes import wintypes

    process_query_limited_information = 0x1000
    still_active = 259
    error_invalid_parameter = 87
    error_not_found = 1168
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    open_process = kernel32.OpenProcess
    open_process.argtypes = (
        wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    open_process.restype = wintypes.HANDLE
    get_exit_code = kernel32.GetExitCodeProcess
    get_exit_code.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    get_exit_code.restype = wintypes.BOOL
    close_handle = kernel32.CloseHandle
    close_handle.argtypes = (wintypes.HANDLE,)
    close_handle.restype = wintypes.BOOL

    handle = open_process(process_query_limited_information, False, pid)
    if not handle:
        # Access denied or an API error is treated conservatively as alive so
        # a process lock is never removed when its owner cannot be inspected.
        return ctypes.get_last_error() not in {
            error_invalid_parameter, error_not_found,
        }
    try:
        exit_code = wintypes.DWORD()
        if not get_exit_code(handle, ctypes.byref(exit_code)):
            return True
        return exit_code.value == still_active
    finally:
        close_handle(handle)


class ExperimentLock:
    """Prevent concurrent console jobs from contending for the single GPU."""

    def __init__(self, lock_path: str | Path = LOCK_PATH):
        self.path = Path(lock_path)
        self.token = uuid.uuid4().hex
        self.acquired = False

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({
            "pid": os.getpid(),
            "token": self.token,
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }).encode("utf-8")
        try:
            descriptor = os.open(
                self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            existing = json.loads(self.path.read_text(encoding="utf-8"))
            pid = int(existing.get("pid", -1))
            if process_is_alive(pid):
                raise RuntimeError(
                    f"Another experiment console process (PID {pid}) is active; "
                    "use `python console.py queue --status` or wait for it to finish.")
            self.path.unlink()
            descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        self.acquired = True

    def release(self) -> None:
        if not self.acquired or not self.path.is_file():
            return
        existing = json.loads(self.path.read_text(encoding="utf-8"))
        if existing.get("token") == self.token:
            self.path.unlink()
        self.acquired = False

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.release()


def write_control_file(path: str | Path, action: str) -> None:
    action = action.lower()
    if action not in {"run", "pause", "cancel"}:
        raise ValueError("Control action must be run, pause, or cancel")
    atomic_json(Path(path), {"action": action, "updated_at": time.time()})
