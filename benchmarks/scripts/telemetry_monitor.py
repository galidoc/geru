"""Out-of-process 100 Hz OS & GPU telemetry monitor (GIL-free subprocess).

Protocol (stdin line-by-line, UTF-8):
  - Prints `MONITOR_READY` (flushed) once imports and baseline probes complete.
  - `ATTACH_PID <pid>` : Add `<pid>` (and its recursive descendants) to tracked tree.
  - `START_WINDOW`     : Mark timed benchmark window start (`perf_counter_ns`).
  - `END_WINDOW`       : Mark timed benchmark window end (`perf_counter_ns`).
  - `STOP` (or EOF)    : Stop polling, compute summary, write `--out` JSON, exit 0.
"""

from __future__ import annotations

import argparse
import ctypes
import http.client
import json
import os
import queue
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import psutil


# Linux /proc helpers (Host RAM PSS/VmRSS/cgroup + CPU steal%)


def _read_linux_cpu_stat() -> tuple[int, int] | None:
    """Return `(steal_jiffies, total_jiffies)` from `/proc/stat` on Linux."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        with open("/proc/stat", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("cpu "):
                    parts = line.split()
                    vals = [int(x) for x in parts[1:] if x.isdigit()]
                    if len(vals) >= 8:
                        return vals[7], sum(vals)
                    return 0, sum(vals)
    except OSError:
        return None
    return None


def _compute_steal_pct(
    start_stat: tuple[int, int] | None,
    end_stat: tuple[int, int] | None,
) -> float | None:
    if start_stat is None or end_stat is None:
        return None
    d_steal = max(0, end_stat[0] - start_stat[0])
    d_total = end_stat[1] - start_stat[1]
    if d_total <= 0:
        return 0.0
    return (d_steal / d_total) * 100.0


def _collect_linux_proc_tree_children_file(root_pids: set[int]) -> tuple[set[int], bool]:
    """Traverse Linux descendants via `/proc/<pid>/task/*/children`; returns `(pids, supported)`."""
    out: set[int] = set()
    stack = list(root_pids)
    saw_children_file = False
    while stack:
        cur = stack.pop()
        if cur in out:
            continue
        task_dir = Path(f"/proc/{cur}/task")
        if not task_dir.is_dir():
            continue
        out.add(cur)
        try:
            for tid_entry in task_dir.iterdir():
                ch_file = tid_entry / "children"
                try:
                    raw = ch_file.read_text(encoding="utf-8", errors="ignore")
                    saw_children_file = True
                    for tok in raw.split():
                        if tok.isdigit():
                            cpid = int(tok)
                            if cpid not in out:
                                stack.append(cpid)
                except OSError:
                    continue
        except OSError:
            continue
    return out, saw_children_file


def _collect_linux_proc_tree(root_pids: set[int]) -> set[int]:
    """Collect all `root_pids` and recursive descendants from `/proc`."""
    if not root_pids:
        return set()
    fast_out, supported = _collect_linux_proc_tree_children_file(root_pids)
    if supported:
        return fast_out

    children_by_ppid: dict[int, list[int]] = {}
    try:
        for name in os.listdir("/proc"):
            if not name.isdigit():
                continue
            pid = int(name)
            try:
                with open(f"/proc/{pid}/stat", "r", encoding="utf-8", errors="ignore") as f:
                    st = f.read()
                rparen = st.rfind(")")
                if rparen < 0:
                    continue
                fields = st[rparen + 2 :].split()
                if len(fields) >= 2:
                    ppid = int(fields[1])
                    children_by_ppid.setdefault(ppid, []).append(pid)
            except (OSError, ValueError):
                continue
    except OSError:
        return set(root_pids)

    out: set[int] = set()
    stack = list(root_pids)
    while stack:
        cur = stack.pop()
        if cur in out:
            continue
        if os.path.exists(f"/proc/{cur}"):
            out.add(cur)
            for child in children_by_ppid.get(cur, []):
                if child not in out:
                    stack.append(child)
    return out


def _collect_psutil_tree(root_pids: set[int]) -> set[int]:
    """Collect `root_pids` and recursive descendants via `psutil`."""
    if not root_pids:
        return set()
    out: set[int] = set()
    for rpid in list(root_pids):
        try:
            proc = psutil.Process(rpid)
            if not proc.is_running():
                continue
            out.add(rpid)
            for child in proc.children(recursive=True):
                out.add(child.pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return out


def _collect_tree_pids(root_pids: set[int]) -> set[int]:
    if sys.platform.startswith("linux"):
        return _collect_linux_proc_tree(root_pids)
    return _collect_psutil_tree(root_pids)


def _read_linux_smaps_pss_mib(pid: int) -> tuple[float | None, bool]:
    """Return `(pss_mib, permission_denied)` from `/proc/<pid>/smaps_rollup`."""
    try:
        with open(f"/proc/{pid}/smaps_rollup", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("Pss:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(parts[1]) / 1024.0, False
        return None, False
    except PermissionError:
        return None, True
    except OSError:
        return None, False


def _read_linux_status_vmrss_mib(pid: int) -> tuple[float | None, bool]:
    """Return `(vmrss_mib, permission_denied)` from `/proc/<pid>/status`."""
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(parts[1]) / 1024.0, False
        return None, False
    except PermissionError:
        return None, True
    except OSError:
        return None, False


def _read_linux_cgroup_memstat_mib(pid: int) -> tuple[Path | None, float | None]:
    """Fallback reading cgroup v2 (`anon + file_mapped`) or v1 (`total_rss + total_mapped_file`)."""
    try:
        with open(f"/proc/{pid}/cgroup", "r", encoding="utf-8", errors="ignore") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
    except OSError:
        return None, None

    stat_candidates: list[tuple[Path, str]] = []
    for ln in lines:
        parts = ln.split(":", 2)
        if len(parts) != 3:
            continue
        _hid, controllers, cg_path = parts
        rel = cg_path.lstrip("/")
        if controllers == "":
            base = Path("/sys/fs/cgroup") / rel if rel else Path("/sys/fs/cgroup")
            stat_candidates.append((base / "memory.stat", "v2"))
        elif "memory" in controllers.split(","):
            base = Path("/sys/fs/cgroup/memory") / rel if rel else Path("/sys/fs/cgroup/memory")
            stat_candidates.append((base / "memory.stat", "v1"))

    for stat_path, ver in stat_candidates:
        if not stat_path.is_file():
            continue
        try:
            kv: dict[str, int] = {}
            with open(stat_path, "r", encoding="utf-8", errors="ignore") as sf:
                for sl in sf:
                    sp = sl.split()
                    if len(sp) == 2 and sp[1].isdigit():
                        kv[sp[0]] = int(sp[1])
            if ver == "v2" and ("anon" in kv or "file_mapped" in kv):
                total_bytes = kv.get("anon", 0) + kv.get("file_mapped", 0)
                return stat_path, total_bytes / (1024.0 * 1024.0)
            if ver == "v1" and ("total_rss" in kv or "total_mapped_file" in kv):
                total_bytes = kv.get("total_rss", 0) + kv.get("total_mapped_file", 0)
                return stat_path, total_bytes / (1024.0 * 1024.0)
        except OSError:
            continue
    return None, None


def _is_linux_pid_zombie(pid: int) -> bool:
    """Return True if `/proc/<pid>` is gone, zombie (`Z`/`X`), or has no mm (`VmRSS:` absent)."""
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8", errors="ignore") as f:
            saw_state = False
            for line in f:
                if line.startswith("State:"):
                    saw_state = True
                    state = line.split(":", 1)[1].strip()
                    if state.startswith(("Z", "X")):
                        return True
                elif line.startswith("VmRSS:"):
                    return False
            # Kernel thread or exiting task after exit_mm() has State but no VmRSS.
            return saw_state
    except ProcessLookupError:
        return True
    except OSError:
        return not os.path.exists(f"/proc/{pid}")


def _sample_host_ram_mib(tree_pids: set[int]) -> tuple[float | None, str]:
    """Sample total host RAM (MiB) across `tree_pids` and return `(ram_mib, ram_metric)`."""
    if not tree_pids:
        return None, "none"

    if sys.platform.startswith("linux"):
        # Never mix PSS from some PIDs with VmRSS from others in one sum.
        pss_vals: list[float] = []
        pss_complete = True
        for pid in tree_pids:
            pss, perm_err = _read_linux_smaps_pss_mib(pid)
            if pss is not None:
                pss_vals.append(pss)
            elif perm_err or (os.path.exists(f"/proc/{pid}") and not _is_linux_pid_zombie(pid)):
                pss_complete = False
                break
        if pss_complete:
            return (sum(pss_vals), "pss") if pss_vals else (None, "none")

        vmrss_vals: list[float] = []
        vmrss_complete = True
        for pid in tree_pids:
            vmrss, perm_err = _read_linux_status_vmrss_mib(pid)
            if vmrss is not None:
                vmrss_vals.append(vmrss)
            elif perm_err or (os.path.exists(f"/proc/{pid}") and not _is_linux_pid_zombie(pid)):
                vmrss_complete = False
                break
        if vmrss_complete:
            return (sum(vmrss_vals), "status_vmrss") if vmrss_vals else (None, "none")

        cg_total = 0.0
        any_cg = False
        seen_cgroups: set[Path] = set()
        for pid in tree_pids:
            cg_path, cg_mib = _read_linux_cgroup_memstat_mib(pid)
            if cg_path is not None and cg_mib is not None:
                if cg_path not in seen_cgroups:
                    seen_cgroups.add(cg_path)
                    cg_total += cg_mib
                any_cg = True
        if any_cg:
            return cg_total, "cgroup_memstat_first_touch_caveat"
        return None, "none"

    if sys.platform == "win32":
        total_bytes = 0
        any_read = False
        for pid in tree_pids:
            try:
                mi = psutil.Process(pid).memory_info()
                ws = getattr(mi, "wset", mi.rss)
                total_bytes += int(ws)
                any_read = True
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return (total_bytes / (1024.0 * 1024.0), "working_set") if any_read else (None, "none")

    if sys.platform == "darwin":
        total_bytes = 0
        any_read = False
        used_rss = False
        for pid in tree_pids:
            try:
                p = psutil.Process(pid)
                try:
                    mfi = p.memory_full_info()
                    total_bytes += int(mfi.uss)
                    any_read = True
                except (psutil.AccessDenied, AttributeError):
                    total_bytes += int(p.memory_info().rss)
                    any_read = True
                    used_rss = True
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        if not any_read:
            return None, "none"
        return total_bytes / (1024.0 * 1024.0), ("rss" if used_rss else "uss")

    return None, "none"


# Windows D3DKMTQueryStatistics (exact structures from src/telemetry.rs)


def _resolve_cuda_luid_from_uuid(target_uuid: str | None) -> tuple[int, int] | None:
    """Resolve Windows `(LowPart, HighPart)` Adapter LUID via `nvcuda.dll` when UUID is known."""
    if sys.platform != "win32" or not target_uuid:
        return None
    norm_target = target_uuid.strip().lower().removeprefix("gpu-").replace("-", "")
    if len(norm_target) != 32:
        return None
    try:
        nvcuda = ctypes.WinDLL("nvcuda.dll")
        cu_init = nvcuda.cuInit
        cu_init.argtypes = [ctypes.c_uint]
        cu_init.restype = ctypes.c_int
        if cu_init(0) != 0:
            return None

        cu_cnt = nvcuda.cuDeviceGetCount
        cu_cnt.argtypes = [ctypes.POINTER(ctypes.c_int)]
        cu_cnt.restype = ctypes.c_int
        count = ctypes.c_int(0)
        if cu_cnt(ctypes.byref(count)) != 0 or count.value <= 0:
            return None

        cu_get = nvcuda.cuDeviceGet
        cu_get.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        cu_get.restype = ctypes.c_int
        cu_uuid = nvcuda.cuDeviceGetUuid
        cu_uuid.argtypes = [ctypes.c_char_p, ctypes.c_int]
        cu_uuid.restype = ctypes.c_int
        cu_luid = nvcuda.cuDeviceGetLuid
        cu_luid.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_int]
        cu_luid.restype = ctypes.c_int

        for idx in range(count.value):
            dev = ctypes.c_int(0)
            if cu_get(ctypes.byref(dev), idx) != 0:
                continue
            uuid_buf = (ctypes.c_char * 16)()
            if cu_uuid(uuid_buf, dev) != 0:
                continue
            hex_uuid = bytes(uuid_buf).hex().lower()
            if hex_uuid == norm_target:
                luid_buf = (ctypes.c_char * 8)()
                node_mask = ctypes.c_uint32(0)
                if cu_luid(luid_buf, ctypes.byref(node_mask), dev) == 0:
                    raw = bytes(luid_buf)
                    low = int.from_bytes(raw[0:4], "little", signed=False)
                    high = int.from_bytes(raw[4:8], "little", signed=True)
                    return (low, high)
    except Exception:
        return None
    return None


class _D3dkmtLuid(ctypes.Structure):
    _fields_ = [
        ("low_part", ctypes.c_uint32),
        ("high_part", ctypes.c_int32),
    ]


class _D3dkmtAdapterInfo(ctypes.Structure):
    _fields_ = [
        ("h_adapter", ctypes.c_uint32),
        ("adapter_luid", _D3dkmtLuid),
        ("num_of_sources", ctypes.c_uint32),
        ("b_present_move_regions_preferred", ctypes.c_int32),
    ]


class _D3dkmtEnumAdapters2(ctypes.Structure):
    _fields_ = [
        ("num_adapters", ctypes.c_uint32),
        ("p_adapters", ctypes.POINTER(_D3dkmtAdapterInfo)),
    ]


class D3dkmtVramSampler:
    """Windows `gdi32.dll` `D3DKMTQueryStatistics` per-process dedicated VRAM sampler."""

    _PROCESS_QUERY_INFORMATION = 0x0400
    _STATUS_INVALID_PARAMETER = -1073741811  # 0xC000000D as i32

    def __init__(self, target_luid: tuple[int, int] | None = None) -> None:
        self.available = False
        self._ded_segments: list[tuple[int, int, int]] = []
        self._proc_handles: dict[int, int] = {}
        self._q_buf = (ctypes.c_uint64 * 512)()  # 4096 bytes, 8-byte aligned
        self._q_ptr = ctypes.cast(self._q_buf, ctypes.POINTER(ctypes.c_uint8))
        self._query_fn: Any = None
        self._open_proc: Any = None
        self._close_handle: Any = None

        if sys.platform != "win32" or ctypes.sizeof(ctypes.c_void_p) != 8:
            return

        try:
            sys32 = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
            gdi32 = ctypes.WinDLL(os.path.join(sys32, "gdi32.dll"))
            kernel32 = ctypes.WinDLL(os.path.join(sys32, "kernel32.dll"))

            enum_adapters2 = gdi32.D3DKMTEnumAdapters2
            enum_adapters2.argtypes = [ctypes.POINTER(_D3dkmtEnumAdapters2)]
            enum_adapters2.restype = ctypes.c_int32

            close_adapter = getattr(gdi32, "D3DKMTCloseAdapter", None)
            if close_adapter is not None:
                close_adapter.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
                close_adapter.restype = ctypes.c_int32

            query_stats = gdi32.D3DKMTQueryStatistics
            query_stats.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
            query_stats.restype = ctypes.c_int32

            open_proc = kernel32.OpenProcess
            open_proc.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
            open_proc.restype = ctypes.c_void_p

            close_handle = kernel32.CloseHandle
            close_handle.argtypes = [ctypes.c_void_p]
            close_handle.restype = ctypes.c_int

            enum_arg = _D3dkmtEnumAdapters2(0, None)
            if enum_adapters2(ctypes.byref(enum_arg)) != 0 or enum_arg.num_adapters == 0:
                return

            adapters = (_D3dkmtAdapterInfo * enum_arg.num_adapters)()
            enum_arg.p_adapters = adapters
            if enum_adapters2(ctypes.byref(enum_arg)) != 0:
                return

            raw_mv = memoryview(self._q_buf).cast("B")
            count = min(int(enum_arg.num_adapters), len(adapters))
            for i in range(count):
                info = adapters[i]
                luid_low = int(info.adapter_luid.low_part)
                luid_high = int(info.adapter_luid.high_part)
                if close_adapter is not None and info.h_adapter != 0:
                    h_adp = ctypes.c_uint32(info.h_adapter)
                    close_adapter(ctypes.byref(h_adp))
                if target_luid is not None and (luid_low, luid_high) != target_luid:
                    continue

                ctypes.memset(self._q_buf, 0, 4096)
                self._write_u32(raw_mv, 0, 0)  # Type = ADAPTER
                self._write_u32(raw_mv, 4, luid_low)
                self._write_i32(raw_mv, 8, luid_high)
                if query_stats(self._q_ptr) != 0:
                    continue

                nb_seg = self._read_u32(raw_mv, 24)
                for seg_id in range(nb_seg):
                    ctypes.memset(self._q_buf, 0, 4096)
                    self._write_u32(raw_mv, 0, 3)  # Type = SEGMENT
                    self._write_u32(raw_mv, 4, luid_low)
                    self._write_i32(raw_mv, 8, luid_high)
                    self._write_u32(raw_mv, 800, seg_id)
                    if query_stats(self._q_ptr) == 0:
                        commit_limit = self._read_u64(raw_mv, 24)
                        aperture = self._read_u32(raw_mv, 64)
                        seg_props = self._read_u64(raw_mv, 128)
                        if (
                            aperture == 0
                            and commit_limit > 0
                            and commit_limit != 0xFFFFFFFFFFFFFFFF
                            and (seg_props & 3) == 0
                        ):
                            self._ded_segments.append((luid_low, luid_high, seg_id))

            if self._ded_segments:
                self._query_fn = query_stats
                self._open_proc = open_proc
                self._close_handle = close_handle
                self.available = True
        except Exception:
            self.available = False

    @staticmethod
    def _write_u32(mv: memoryview, off: int, val: int) -> None:
        mv[off : off + 4] = int(val).to_bytes(4, "little", signed=False)

    @staticmethod
    def _write_i32(mv: memoryview, off: int, val: int) -> None:
        mv[off : off + 4] = int(val).to_bytes(4, "little", signed=True)

    @staticmethod
    def _write_u64(mv: memoryview, off: int, val: int) -> None:
        mv[off : off + 8] = int(val).to_bytes(8, "little", signed=False)

    @staticmethod
    def _read_u32(mv: memoryview, off: int) -> int:
        return int.from_bytes(mv[off : off + 4], "little", signed=False)

    @staticmethod
    def _read_u64(mv: memoryview, off: int) -> int:
        return int.from_bytes(mv[off : off + 8], "little", signed=False)

    def _get_handle(self, pid: int) -> int | None:
        h = self._proc_handles.get(pid)
        if h is not None:
            return h
        h_new = self._open_proc(self._PROCESS_QUERY_INFORMATION, 0, pid)
        if not h_new:
            return None
        self._proc_handles[pid] = int(h_new)
        return int(h_new)

    def sample_tree_mib(self, tree_pids: set[int]) -> float | None:
        if not self.available:
            return None

        # Prune handles for dead PIDs so handles do not leak across short spawns.
        dead = [pid for pid in self._proc_handles if pid not in tree_pids]
        for pid in dead:
            h_old = self._proc_handles.pop(pid)
            self._close_handle(ctypes.c_void_p(h_old))

        if not tree_pids:
            return None

        raw_mv = memoryview(self._q_buf).cast("B")
        total_bytes = 0
        any_ok = False

        for pid in tree_pids:
            h_proc = self._get_handle(pid)
            if not h_proc:
                continue
            for luid_low, luid_high, seg_id in self._ded_segments:
                ctypes.memset(self._q_buf, 0, 4096)
                self._write_u32(raw_mv, 0, 4)  # Type = PROCESS_SEGMENT
                self._write_u32(raw_mv, 4, luid_low)
                self._write_i32(raw_mv, 8, luid_high)
                self._write_u64(raw_mv, 16, h_proc)
                self._write_u32(raw_mv, 800, seg_id)
                st = self._query_fn(self._q_ptr)
                if st == 0:
                    any_ok = True
                    total_bytes += self._read_u64(raw_mv, 24)
        if not any_ok:
            return None
        return total_bytes / (1024.0 * 1024.0)

    def close(self) -> None:
        if self._close_handle is not None:
            for h_old in self._proc_handles.values():
                try:
                    self._close_handle(ctypes.c_void_p(h_old))
                except Exception:
                    pass
        self._proc_handles.clear()


# NVML GPU Telemetry (pynvml optional -> ctypes nvml -> nvidia-smi fallback)


class _NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_uint64),
        ("free", ctypes.c_uint64),
        ("used", ctypes.c_uint64),
    ]


class _NvmlUtilization(ctypes.Structure):
    _fields_ = [
        ("gpu", ctypes.c_uint32),
        ("memory", ctypes.c_uint32),
    ]


class _NvmlProcInfoV1(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint32),
        ("used_gpu_memory", ctypes.c_uint64),
    ]


class _NvmlProcInfoV2(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint32),
        ("used_gpu_memory", ctypes.c_uint64),
        ("gpu_instance_id", ctypes.c_uint32),
        ("compute_instance_id", ctypes.c_uint32),
    ]


class NvmlSampler:
    """Zero-dependency NVML sampler supporting `pynvml`, `ctypes` NVML, and `nvidia-smi` fallback."""

    _NVML_ERROR_INSUFFICIENT_SIZE = 7
    _NVML_CLOCK_SM = 1
    _NVML_TEMPERATURE_GPU = 0

    def __init__(self, gpu_uuid: str | None = None) -> None:
        self.available = False
        self._mode = "none"  # pynvml | ctypes | nvidia_smi | none
        self._gpu_uuid = gpu_uuid
        self._pynvml: Any = None
        self._handle: Any = None
        self._lib: Any = None
        self._fn_mem: Any = None
        self._fn_clk: Any = None
        self._fn_pwr: Any = None
        self._fn_temp: Any = None
        self._fn_util: Any = None
        self._fn_disp: Any = None
        self._fn_comp_v2: Any = None
        self._fn_comp_v3: Any = None
        self._fn_gfx_v2: Any = None
        self._fn_gfx_v3: Any = None

        if self._init_pynvml(gpu_uuid):
            self.available = True
            self._mode = "pynvml"
        elif self._init_ctypes(gpu_uuid):
            self.available = True
            self._mode = "ctypes"
        elif shutil.which("nvidia-smi") is not None:
            self.available = self._probe_nvidia_smi()
            if self.available:
                self._mode = "nvidia_smi"

    def _init_pynvml(self, gpu_uuid: str | None) -> bool:
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            if gpu_uuid:
                handle = pynvml.nvmlDeviceGetHandleByUUID(gpu_uuid)
            else:
                if pynvml.nvmlDeviceGetCount() <= 0:
                    return False
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self._pynvml = pynvml
            self._handle = handle
            return True
        except Exception:
            return False

    def _init_ctypes(self, gpu_uuid: str | None) -> bool:
        lib = None
        candidates: list[str] = []
        if sys.platform == "win32":
            sys32 = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
            candidates.extend([os.path.join(sys32, "nvml.dll"), "nvml.dll"])
        else:
            candidates.extend(["libnvidia-ml.so.1", "libnvidia-ml.so"])

        for cand in candidates:
            try:
                lib = ctypes.CDLL(cand)
                break
            except (OSError, ValueError):
                continue
        if lib is None:
            return False

        try:
            init_fn = getattr(lib, "nvmlInit_v2", None) or getattr(lib, "nvmlInit", None)
            if init_fn is None:
                return False
            init_fn.restype = ctypes.c_int
            if init_fn() != 0:
                return False

            handle = ctypes.c_void_p()
            if gpu_uuid:
                by_uuid = getattr(lib, "nvmlDeviceGetHandleByUUID", None)
                if by_uuid is not None:
                    by_uuid.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
                    by_uuid.restype = ctypes.c_int
                    if by_uuid(gpu_uuid.encode("utf-8"), ctypes.byref(handle)) != 0:
                        handle = ctypes.c_void_p()
            if not handle.value:
                cnt_fn = getattr(lib, "nvmlDeviceGetCount_v2", None)
                idx_fn = getattr(lib, "nvmlDeviceGetHandleByIndex_v2", None)
                if cnt_fn is None or idx_fn is None:
                    return False
                cnt_fn.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
                cnt_fn.restype = ctypes.c_int
                idx_fn.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
                idx_fn.restype = ctypes.c_int
                cnt = ctypes.c_uint32(0)
                if cnt_fn(ctypes.byref(cnt)) != 0 or cnt.value == 0:
                    return False
                if idx_fn(0, ctypes.byref(handle)) != 0 or not handle.value:
                    return False

            self._lib = lib
            self._handle = handle

            self._fn_mem = getattr(lib, "nvmlDeviceGetMemoryInfo", None)
            if self._fn_mem is not None:
                self._fn_mem.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlMemory)]
                self._fn_mem.restype = ctypes.c_int

            self._fn_clk = getattr(lib, "nvmlDeviceGetClockInfo", None)
            if self._fn_clk is not None:
                self._fn_clk.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
                self._fn_clk.restype = ctypes.c_int

            self._fn_pwr = getattr(lib, "nvmlDeviceGetPowerUsage", None)
            if self._fn_pwr is not None:
                self._fn_pwr.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
                self._fn_pwr.restype = ctypes.c_int

            self._fn_temp = getattr(lib, "nvmlDeviceGetTemperature", None)
            if self._fn_temp is not None:
                self._fn_temp.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
                self._fn_temp.restype = ctypes.c_int

            self._fn_util = getattr(lib, "nvmlDeviceGetUtilizationRates", None)
            if self._fn_util is not None:
                self._fn_util.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlUtilization)]
                self._fn_util.restype = ctypes.c_int

            self._fn_disp = getattr(lib, "nvmlDeviceGetDisplayActive", None)
            if self._fn_disp is not None:
                self._fn_disp.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
                self._fn_disp.restype = ctypes.c_int

            self._fn_comp_v3 = getattr(lib, "nvmlDeviceGetComputeRunningProcesses_v3", None)
            if self._fn_comp_v3 is not None:
                self._fn_comp_v3.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(_NvmlProcInfoV2),
                ]
                self._fn_comp_v3.restype = ctypes.c_int
            self._fn_comp_v2 = getattr(lib, "nvmlDeviceGetComputeRunningProcesses_v2", None)
            if self._fn_comp_v2 is not None:
                self._fn_comp_v2.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(_NvmlProcInfoV1),
                ]
                self._fn_comp_v2.restype = ctypes.c_int

            self._fn_gfx_v3 = getattr(lib, "nvmlDeviceGetGraphicsRunningProcesses_v3", None)
            if self._fn_gfx_v3 is not None:
                self._fn_gfx_v3.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(_NvmlProcInfoV2),
                ]
                self._fn_gfx_v3.restype = ctypes.c_int
            self._fn_gfx_v2 = getattr(lib, "nvmlDeviceGetGraphicsRunningProcesses_v2", None)
            if self._fn_gfx_v2 is not None:
                self._fn_gfx_v2.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(_NvmlProcInfoV1),
                ]
                self._fn_gfx_v2.restype = ctypes.c_int

            return True
        except Exception:
            return False

    def _smi_target_args(self) -> list[str]:
        if self._gpu_uuid:
            return ["-i", self._gpu_uuid]
        return ["-i", "0"]

    def _probe_nvidia_smi(self) -> bool:
        try:
            res = subprocess.run(
                ["nvidia-smi", *self._smi_target_args(), "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=3,
            )
            return res.returncode == 0 and bool(res.stdout.strip())
        except Exception:
            return False

    def read_display_attached(self) -> bool | None:
        if not self.available:
            return None
        if self._mode == "pynvml":
            try:
                return bool(self._pynvml.nvmlDeviceGetDisplayActive(self._handle))
            except Exception:
                return None
        if self._mode == "ctypes" and self._fn_disp is not None:
            val = ctypes.c_uint32(0)
            if self._fn_disp(self._handle, ctypes.byref(val)) == 0:
                return bool(val.value)
        if self._mode == "nvidia_smi":
            try:
                res = subprocess.run(
                    ["nvidia-smi", *self._smi_target_args(), "--query-gpu=display_active", "--format=csv,noheader"],
                    capture_output=True,
                    text=True,
                    timeout=2,
                )
                if res.returncode == 0:
                    return res.stdout.strip().lower() == "enabled"
            except Exception:
                return None
        return None

    def read_telemetry_tick(self) -> dict[str, Any]:
        """Read `(temp_c, power_w, gpu_util_pct, sm_clock_mhz, used_vram_mib)`."""
        out: dict[str, Any] = {
            "temp_c": None,
            "power_w": None,
            "gpu_util_pct": None,
            "sm_clock_mhz": None,
            "used_vram_mib": None,
        }
        if not self.available:
            return out

        if self._mode == "pynvml":
            p = self._pynvml
            h = self._handle
            try:
                out["temp_c"] = float(p.nvmlDeviceGetTemperature(h, self._NVML_TEMPERATURE_GPU))
            except Exception:
                pass
            try:
                out["power_w"] = float(p.nvmlDeviceGetPowerUsage(h)) / 1000.0
            except Exception:
                pass
            try:
                out["gpu_util_pct"] = float(p.nvmlDeviceGetUtilizationRates(h).gpu)
            except Exception:
                pass
            try:
                out["sm_clock_mhz"] = float(p.nvmlDeviceGetClockInfo(h, self._NVML_CLOCK_SM))
            except Exception:
                pass
            try:
                out["used_vram_mib"] = float(p.nvmlDeviceGetMemoryInfo(h).used) / (1024.0 * 1024.0)
            except Exception:
                pass
            return out

        if self._mode == "ctypes":
            h = self._handle
            if self._fn_temp is not None:
                v = ctypes.c_uint32(0)
                if self._fn_temp(h, self._NVML_TEMPERATURE_GPU, ctypes.byref(v)) == 0:
                    out["temp_c"] = float(v.value)
            if self._fn_pwr is not None:
                v = ctypes.c_uint32(0)
                if self._fn_pwr(h, ctypes.byref(v)) == 0:
                    out["power_w"] = float(v.value) / 1000.0
            if self._fn_util is not None:
                u = _NvmlUtilization()
                if self._fn_util(h, ctypes.byref(u)) == 0:
                    out["gpu_util_pct"] = float(u.gpu)
            if self._fn_clk is not None:
                v = ctypes.c_uint32(0)
                if self._fn_clk(h, self._NVML_CLOCK_SM, ctypes.byref(v)) == 0:
                    out["sm_clock_mhz"] = float(v.value)
            if self._fn_mem is not None:
                m = _NvmlMemory()
                if self._fn_mem(h, ctypes.byref(m)) == 0:
                    out["used_vram_mib"] = float(m.used) / (1024.0 * 1024.0)
            return out

        if self._mode == "nvidia_smi":
            try:
                res = subprocess.run(
                    [
                        "nvidia-smi",
                        *self._smi_target_args(),
                        "--query-gpu=temperature.gpu,power.draw,utilization.gpu,clocks.sm,memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=2,
                )
                if res.returncode == 0 and res.stdout.strip():
                    parts = [p.strip() for p in res.stdout.splitlines()[0].split(",")]
                    if len(parts) >= 5:
                        def _flt(s: str) -> float | None:
                            try:
                                return float(s)
                            except ValueError:
                                return None

                        out["temp_c"] = _flt(parts[0])
                        out["power_w"] = _flt(parts[1])
                        out["gpu_util_pct"] = _flt(parts[2])
                        out["sm_clock_mhz"] = _flt(parts[3])
                        out["used_vram_mib"] = _flt(parts[4])
            except Exception:
                pass
        return out

    def _query_ctypes_proc_list(
        self, fn_v3: Any, fn_v2: Any, seen_pids: set[int] | None = None
    ) -> dict[int, float]:
        out: dict[int, float] = {}
        fn = fn_v3 if fn_v3 is not None else fn_v2
        struct_cls = _NvmlProcInfoV2 if fn_v3 is not None else _NvmlProcInfoV1
        if fn is None:
            return out
        count = ctypes.c_uint32(0)
        rc = fn(self._handle, ctypes.byref(count), None)
        if rc == 0 or count.value == 0:
            return out
        if rc != self._NVML_ERROR_INSUFFICIENT_SIZE:
            return out
        cap = max(int(count.value) + 8, 16)
        buf = (struct_cls * cap)()
        c_arg = ctypes.c_uint32(cap)
        if fn(self._handle, ctypes.byref(c_arg), buf) != 0:
            return out
        n = min(int(c_arg.value), cap)
        for i in range(n):
            pid = int(buf[i].pid)
            if pid > 0 and seen_pids is not None:
                seen_pids.add(pid)
            mem_bytes = int(buf[i].used_gpu_memory)
            if pid > 0 and mem_bytes != 0xFFFFFFFFFFFFFFFF:
                mib = mem_bytes / (1024.0 * 1024.0)
                if pid not in out or mib > out[pid]:
                    out[pid] = mib
        return out

    def query_running_processes_and_pids(
        self, include_graphics: bool = True
    ) -> tuple[dict[int, float], set[int]]:
        """Return `({pid: used_vram_mib}, all_seen_pids)` for compute (and optionally graphics) processes."""
        merged: dict[int, float] = {}
        seen_pids: set[int] = set()
        if not self.available:
            return merged, seen_pids

        if self._mode == "pynvml":
            p = self._pynvml
            h = self._handle
            fn_names = ["nvmlDeviceGetComputeRunningProcesses"]
            if include_graphics:
                fn_names.append("nvmlDeviceGetGraphicsRunningProcesses")
            for fn_name in fn_names:
                fn = getattr(p, fn_name, None)
                if fn is None:
                    continue
                try:
                    for item in fn(h):
                        pid = int(item.pid)
                        if pid > 0:
                            seen_pids.add(pid)
                        raw = getattr(item, "usedGpuMemory", None)
                        if raw is not None and int(raw) != 0xFFFFFFFFFFFFFFFF:
                            mib = float(raw) / (1024.0 * 1024.0)
                            if pid not in merged or mib > merged[pid]:
                                merged[pid] = mib
                except Exception:
                    continue
            return merged, seen_pids

        if self._mode == "ctypes":
            lists = [self._query_ctypes_proc_list(self._fn_comp_v3, self._fn_comp_v2, seen_pids)]
            if include_graphics:
                lists.append(self._query_ctypes_proc_list(self._fn_gfx_v3, self._fn_gfx_v2, seen_pids))
            for d in lists:
                for pid, mib in d.items():
                    if pid not in merged or mib > merged[pid]:
                        merged[pid] = mib
            return merged, seen_pids

        if self._mode == "nvidia_smi":
            try:
                res = subprocess.run(
                    ["nvidia-smi", *self._smi_target_args(), "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                    capture_output=True,
                    text=True,
                    timeout=2,
                )
                if res.returncode == 0:
                    for ln in res.stdout.splitlines():
                        parts = [x.strip() for x in ln.split(",")]
                        if len(parts) == 2 and parts[0].isdigit():
                            pid = int(parts[0])
                            seen_pids.add(pid)
                            try:
                                mib = float(parts[1])
                                if pid not in merged or mib > merged[pid]:
                                    merged[pid] = mib
                            except ValueError:
                                continue
            except Exception:
                pass
        return merged, seen_pids

    def query_running_processes_mib(self, include_graphics: bool = True) -> dict[int, float]:
        """Return `{pid: used_vram_mib}` for compute (and optionally graphics) processes (`max` per PID)."""
        merged, _ = self.query_running_processes_and_pids(include_graphics=include_graphics)
        return merged


# Docker Engine HTTP API client (supports unix://, tcp://, http://)


class _UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, socket_path: str, timeout: float = 2.0) -> None:
        super().__init__("localhost", timeout=timeout)
        self._socket_path = socket_path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._socket_path)
        self.sock = sock


def _docker_inspect_container(cid: str, docker_host: str) -> dict[str, Any] | None:
    uri = docker_host.strip() or "/var/run/docker.sock"
    conn: http.client.HTTPConnection | None = None
    try:
        if uri.startswith("unix://"):
            sock_path = uri[len("unix://") :]
            if not hasattr(socket, "AF_UNIX"):
                return None
            conn = _UnixHTTPConnection(sock_path, timeout=2.0)
        elif uri.startswith("/"):
            if not hasattr(socket, "AF_UNIX"):
                return None
            conn = _UnixHTTPConnection(uri, timeout=2.0)
        elif uri.startswith(("tcp://", "http://")):
            parsed = urlparse(uri.replace("tcp://", "http://", 1))
            conn = http.client.HTTPConnection(parsed.hostname or "127.0.0.1", parsed.port or 2375, timeout=2.0)
        else:
            # Fallback to `docker inspect` CLI for non-HTTP transports (e.g. npipe:// on Windows)
            res = subprocess.run(
                ["docker", "inspect", "--format", "{{json .State}}", cid],
                capture_output=True,
                text=True,
                timeout=3,
            )
            if res.returncode == 0 and res.stdout.strip():
                return {"State": json.loads(res.stdout.strip())}
            return None

        conn.request("GET", f"/containers/{cid}/json")
        resp = conn.getresponse()
        body = resp.read()
        if resp.status != 200:
            return None
        return json.loads(body.decode("utf-8"))
    except Exception:
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


# Telemetry Monitor Core


def _compute_active_sm_clock(
    ticks: list[dict[str, Any]],
    *,
    display_attached: bool | None,
    idle_gpu_util_pct: float | None,
    idle_power_w: float | None,
) -> float | None:
    if not ticks:
        return None
    base_util = idle_gpu_util_pct if idle_gpu_util_pct is not None else 0.0
    util_thresh = max(5.0, base_util + 3.0) if display_attached else 0.0

    active: list[float] = []
    for t in ticks:
        clk = t.get("sm_clock_mhz")
        util = t.get("gpu_util_pct")
        pwr = t.get("power_w")
        if clk is None:
            continue
        util_active = util is not None and util > util_thresh
        pwr_active = pwr is not None and idle_power_w is not None and pwr > (idle_power_w + 15.0)
        if util_active or pwr_active:
            active.append(float(clk))

    if not active:
        active = [
            float(t["sm_clock_mhz"])
            for t in ticks
            if t.get("sm_clock_mhz") is not None and (t.get("gpu_util_pct") or 0.0) > 0.0
        ]
    if not active:
        return None

    # Ignore P8 idle 210 MHz drops when higher active clocks exist.
    non_p8 = [c for c in active if c > 300.0]
    chosen = non_p8 if non_p8 else active
    return float(statistics.median(chosen))


def _attribute_nvml_vram(
    *,
    nvml: Any,
    tree_pids: set[int],
    baseline_nvml_pids: set[int],
    baseline_used_vram_mib: float | None,
    used_now: float | None,
    is_vulkan: bool,
    docker_cid: str | None,
    target_seen_in_nvml: bool,
) -> tuple[float | None, str, bool]:
    """Attribute GPU VRAM without leaking pre-init host/desktop fluctuations."""
    procs_all, seen_all = nvml.query_running_processes_and_pids(include_graphics=True)
    matched = [procs_all[p] for p in tree_pids if p in procs_all]
    if any(p in seen_all for p in tree_pids):
        target_seen_in_nvml = True
    if matched:
        return sum(matched), "nvml_pid_tree", True

    procs_scope = (
        procs_all
        if is_vulkan
        else nvml.query_running_processes_mib(include_graphics=False)
    )
    new_other_pids = [
        p for p in procs_scope if p not in baseline_nvml_pids and p not in tree_pids
    ]
    if new_other_pids and docker_cid:
        return sum(procs_scope[p] for p in new_other_pids), "nvml_exclusive_gpu_delta", True
    if target_seen_in_nvml and not new_other_pids and used_now is not None and baseline_used_vram_mib is not None:
        return max(0.0, used_now - baseline_used_vram_mib), "nvml_exclusive_gpu_delta", True
    return None, "none", target_seen_in_nvml


def run_monitor(args: argparse.Namespace) -> int:
    interval_ns = max(1_000_000, int(round(args.interval_ms * 1_000_000)))
    default_docker_host = "npipe:////./pipe/docker_engine" if sys.platform == "win32" else "/var/run/docker.sock"
    docker_host = args.docker_host or os.environ.get("DOCKER_HOST", default_docker_host)

    no_gpu = bool(getattr(args, "no_gpu", False))
    nvml = None if no_gpu else NvmlSampler(gpu_uuid=args.gpu_device_uuid)
    target_luid = (
        None
        if (no_gpu or sys.platform != "win32")
        else _resolve_cuda_luid_from_uuid(args.gpu_device_uuid)
    )
    d3dkmt = (
        None
        if (no_gpu or sys.platform != "win32")
        else D3dkmtVramSampler(target_luid=target_luid)
    )

    try:
        nvml_avail = bool(nvml is not None and nvml.available)
        display_attached = nvml.read_display_attached() if nvml is not None and nvml_avail else None
        idle_tick = nvml.read_telemetry_tick() if nvml is not None and nvml_avail else {}
        idle_temp_c = idle_tick.get("temp_c")
        idle_power_w = idle_tick.get("power_w")
        idle_gpu_util_pct = idle_tick.get("gpu_util_pct")
        baseline_used_vram_mib = idle_tick.get("used_vram_mib")
        baseline_nvml_pids = (
            set(nvml.query_running_processes_mib(include_graphics=bool(args.is_vulkan)).keys())
            if nvml is not None and nvml_avail
            else set()
        )

        cmd_queue: queue.Queue[str | None] = queue.Queue()

        def _stdin_reader() -> None:
            try:
                while True:
                    line = sys.stdin.readline()
                    if line == "":
                        cmd_queue.put(None)
                        break
                    cmd_queue.put(line.strip())
            except Exception:
                cmd_queue.put(None)

        reader = threading.Thread(target=_stdin_reader, daemon=True)
        reader.start()

        print("MONITOR_READY", flush=True)

        root_pids: set[int] = set()
        window_start_ns: int | None = None
        window_end_ns: int | None = None
        t_container_pid_running_ns: int | None = None
        docker_attached = False
        target_seen_in_nvml = False

        cpu_stat_start = _read_linux_cpu_stat()
        cpu_stat_win_start: tuple[int, int] | None = None
        cpu_stat_win_end: tuple[int, int] | None = None

        start_temp_c: float | None = None
        end_temp_c: float | None = None

        ram_metric_used = "none"
        vram_attr_used = "none"
        peak_ram_mib: float | None = None
        window_peak_ram_mib: float | None = None
        peak_vram_mib: float | None = None
        window_peak_vram_mib: float | None = None

        samples: list[dict[str, Any]] = []
        gpu_window_ticks: list[dict[str, Any]] = []
        gpu_all_ticks: list[dict[str, Any]] = []

        stop_requested = False

        def _process_cmd(raw: str | None) -> None:
            nonlocal stop_requested, window_start_ns, window_end_ns
            nonlocal cpu_stat_win_start, cpu_stat_win_end, start_temp_c, end_temp_c
            if raw is None or raw.upper() == "STOP":
                stop_requested = True
                return
            if not raw:
                return
            if raw.startswith("ATTACH_PID "):
                tok = raw[len("ATTACH_PID ") :].strip()
                if tok.isdigit():
                    root_pids.add(int(tok))
            elif raw == "START_WINDOW":
                window_start_ns = time.perf_counter_ns()
                cpu_stat_win_start = _read_linux_cpu_stat()
                if nvml is not None and nvml_avail:
                    start_temp_c = nvml.read_telemetry_tick().get("temp_c")
            elif raw == "END_WINDOW":
                window_end_ns = time.perf_counter_ns()
                cpu_stat_win_end = _read_linux_cpu_stat()
                if nvml is not None and nvml_avail:
                    end_temp_c = nvml.read_telemetry_tick().get("temp_c")

        def _drain_pending_cmds() -> None:
            while not stop_requested:
                try:
                    cmd = cmd_queue.get_nowait()
                except queue.Empty:
                    break
                _process_cmd(cmd)

        def _take_sample() -> None:
            nonlocal docker_attached, t_container_pid_running_ns, target_seen_in_nvml
            nonlocal ram_metric_used, vram_attr_used
            nonlocal peak_ram_mib, window_peak_ram_mib, peak_vram_mib, window_peak_vram_mib

            now_ns = time.perf_counter_ns()

            if args.docker_cid and not docker_attached:
                info = _docker_inspect_container(args.docker_cid, docker_host)
                if info:
                    state = info.get("State") or {}
                    pid = int(state.get("Pid") or 0)
                    if state.get("Running") and pid > 0:
                        t_container_pid_running_ns = time.perf_counter_ns()
                        root_pids.add(pid)
                        docker_attached = True

            tree_pids = _collect_tree_pids(root_pids)
            ram_mib, ram_metric = _sample_host_ram_mib(tree_pids)
            if ram_metric != "none":
                ram_metric_used = ram_metric

            vram_mib: float | None = None
            vram_attr = "none"
            if d3dkmt is not None and d3dkmt.available and tree_pids:
                vram_mib = d3dkmt.sample_tree_mib(tree_pids)
                if vram_mib is not None:
                    vram_attr = "d3dkmt_dedicated"

            gpu_tick: dict[str, Any] = {}
            if nvml is not None and nvml_avail:
                gpu_tick = nvml.read_telemetry_tick()
                if vram_mib is None and tree_pids:
                    vram_mib, vram_attr, target_seen_in_nvml = _attribute_nvml_vram(
                        nvml=nvml,
                        tree_pids=tree_pids,
                        baseline_nvml_pids=baseline_nvml_pids,
                        baseline_used_vram_mib=baseline_used_vram_mib,
                        used_now=gpu_tick.get("used_vram_mib"),
                        is_vulkan=bool(args.is_vulkan),
                        docker_cid=args.docker_cid,
                        target_seen_in_nvml=target_seen_in_nvml,
                    )

            if vram_attr != "none":
                vram_attr_used = vram_attr

            in_window = window_start_ns is not None and (
                window_end_ns is None or now_ns <= window_end_ns
            )

            if ram_mib is not None:
                peak_ram_mib = ram_mib if peak_ram_mib is None else max(peak_ram_mib, ram_mib)
                if in_window:
                    window_peak_ram_mib = (
                        ram_mib if window_peak_ram_mib is None else max(window_peak_ram_mib, ram_mib)
                    )

            if vram_mib is not None:
                peak_vram_mib = vram_mib if peak_vram_mib is None else max(peak_vram_mib, vram_mib)
                if in_window:
                    window_peak_vram_mib = (
                        vram_mib if window_peak_vram_mib is None else max(window_peak_vram_mib, vram_mib)
                    )

            if gpu_tick:
                gpu_all_ticks.append(gpu_tick)
                if in_window:
                    gpu_window_ticks.append(gpu_tick)

            samples.append(
                {
                    "t_ns": now_ns,
                    "in_window": in_window,
                    "ram_mib": round(ram_mib, 3) if ram_mib is not None else None,
                    "vram_mib": round(vram_mib, 3) if vram_mib is not None else None,
                    "sm_clock_mhz": gpu_tick.get("sm_clock_mhz"),
                    "gpu_util_pct": gpu_tick.get("gpu_util_pct"),
                    "temp_c": gpu_tick.get("temp_c"),
                    "power_w": gpu_tick.get("power_w"),
                }
            )

        next_tick_ns = time.perf_counter_ns()
        while True:
            _drain_pending_cmds()
            if stop_requested:
                _take_sample()
                break

            _take_sample()

            next_tick_ns += interval_ns
            sleep_ns = next_tick_ns - time.perf_counter_ns()
            if sleep_ns <= 0:
                next_tick_ns = time.perf_counter_ns()
                continue

            try:
                cmd = cmd_queue.get(timeout=sleep_ns / 1_000_000_000.0)
            except queue.Empty:
                continue

            _process_cmd(cmd)
            _drain_pending_cmds()
            if stop_requested:
                _take_sample()
                break
            next_tick_ns = time.perf_counter_ns()
    finally:
        if d3dkmt is not None:
            d3dkmt.close()

    cpu_stat_end = _read_linux_cpu_stat()
    if cpu_stat_win_start is not None and cpu_stat_win_end is not None:
        steal_pct = _compute_steal_pct(cpu_stat_win_start, cpu_stat_win_end)
    else:
        steal_pct = _compute_steal_pct(cpu_stat_start, cpu_stat_end)

    chosen_gpu_ticks = gpu_window_ticks if gpu_window_ticks else gpu_all_ticks
    active_sm_clock_mhz = _compute_active_sm_clock(
        chosen_gpu_ticks,
        display_attached=display_attached,
        idle_gpu_util_pct=idle_gpu_util_pct,
        idle_power_w=idle_power_w,
    )
    if start_temp_c is None and chosen_gpu_ticks:
        start_temp_c = chosen_gpu_ticks[0].get("temp_c")
    if end_temp_c is None and chosen_gpu_ticks:
        end_temp_c = chosen_gpu_ticks[-1].get("temp_c")

    payload = {
        "schema_version": 1,
        "platform": sys.platform,
        "interval_ms": args.interval_ms,
        "is_vulkan": bool(args.is_vulkan),
        "sample_count": len(samples),
        "root_pids": sorted(root_pids),
        "t_container_pid_running_ns": t_container_pid_running_ns,
        "window_start_ns": window_start_ns,
        "window_end_ns": window_end_ns,
        "ram_metric": ram_metric_used,
        "peak_ram_mib": round(peak_ram_mib, 3) if peak_ram_mib is not None else None,
        "window_peak_ram_mib": (
            round(window_peak_ram_mib, 3)
            if window_peak_ram_mib is not None
            else (round(peak_ram_mib, 3) if peak_ram_mib is not None else None)
        ),
        "vram_attribution": vram_attr_used,
        "peak_vram_mib": round(peak_vram_mib, 3) if peak_vram_mib is not None else None,
        "window_peak_vram_mib": (
            round(window_peak_vram_mib, 3)
            if window_peak_vram_mib is not None
            else (round(peak_vram_mib, 3) if peak_vram_mib is not None else None)
        ),
        "display_attached": display_attached,
        "idle_temp_c": idle_temp_c,
        "idle_power_w": idle_power_w,
        "idle_gpu_util_pct": idle_gpu_util_pct,
        "start_temp_c": start_temp_c,
        "end_temp_c": end_temp_c,
        "active_sm_clock_mhz": round(active_sm_clock_mhz, 1) if active_sm_clock_mhz is not None else None,
        "steal_pct": round(steal_pct, 3) if steal_pct is not None else None,
        "samples": samples,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


def run_self_test() -> int:
    """Offline self-test verifying out-of-process 100 Hz monitoring, queue wakeup, STOP sample, --no-gpu, and guards."""
    from unittest import mock

    # Linux PSS/VmRSS consistency guard (never mix PSS and VmRSS in one sum)
    with mock.patch.object(sys, "platform", "linux"), mock.patch.object(
        os.path, "exists", return_value=True
    ):
        with mock.patch.object(
            sys.modules[__name__],
            "_read_linux_smaps_pss_mib",
            side_effect=lambda pid: (50.0, False) if pid == 1 else (None, False),
        ), mock.patch.object(
            sys.modules[__name__],
            "_read_linux_status_vmrss_mib",
            side_effect=lambda pid: (80.0, False) if pid == 1 else (40.0, False),
        ):
            ram_val, ram_lbl = _sample_host_ram_mib({1, 2})
            assert ram_lbl == "status_vmrss", f"Expected consistent status_vmrss fallback, got {ram_lbl}"
            assert ram_val == 120.0, f"Expected 80+40=120 (not mixed 50+40=90), got {ram_val}"

        with mock.patch.object(
            sys.modules[__name__],
            "_read_linux_smaps_pss_mib",
            side_effect=lambda pid: (50.0, False) if pid == 1 else (25.0, False),
        ):
            ram_val2, ram_lbl2 = _sample_host_ram_mib({1, 2})
            assert ram_lbl2 == "pss", ram_lbl2
            assert ram_val2 == 75.0, ram_val2

        # Zombie PIDs do not trigger cgroup fallback when live siblings have PSS
        with mock.patch.object(
            sys.modules[__name__],
            "_read_linux_smaps_pss_mib",
            side_effect=lambda pid: (50.0, False) if pid == 1 else (None, False),
        ), mock.patch.object(
            sys.modules[__name__],
            "_is_linux_pid_zombie",
            side_effect=lambda pid: pid == 2,
        ):
            ram_val3, ram_lbl3 = _sample_host_ram_mib({1, 2})
            assert ram_lbl3 == "pss", ram_lbl3
            assert ram_val3 == 50.0, ram_val3

        # Zombie-only tree returns (None, "none") instead of cgroup fallback
        with mock.patch.object(
            sys.modules[__name__],
            "_read_linux_smaps_pss_mib",
            return_value=(None, False),
        ), mock.patch.object(
            sys.modules[__name__],
            "_is_linux_pid_zombie",
            return_value=True,
        ):
            ram_val4, ram_lbl4 = _sample_host_ram_mib({2})
            assert ram_lbl4 == "none" and ram_val4 is None, (ram_val4, ram_lbl4)

    # D3DKMT returns None when all PIDs hit STATUS_INVALID_PARAMETER
    fake_d3d = D3dkmtVramSampler.__new__(D3dkmtVramSampler)
    fake_d3d.available = True
    fake_d3d._ded_segments = [(1, 0, 0)]
    fake_d3d._proc_handles = {101: 999}
    fake_d3d._q_buf = (ctypes.c_uint64 * 512)()
    fake_d3d._q_ptr = ctypes.cast(fake_d3d._q_buf, ctypes.POINTER(ctypes.c_uint8))
    fake_d3d._query_fn = lambda _ptr: D3dkmtVramSampler._STATUS_INVALID_PARAMETER
    fake_d3d._open_proc = lambda *_a: 999
    fake_d3d._close_handle = lambda *_a: 1
    assert fake_d3d.sample_tree_mib({101}) is None, "D3DKMT must return None when all PIDs return STATUS_INVALID_PARAMETER"

    # NVML pre-init delta attribution guard
    class _FakeNvml:
        def __init__(self, pids: set[int]) -> None:
            self.pids = pids

        def query_running_processes_and_pids(self, include_graphics: bool = True) -> tuple[dict[int, float], set[int]]:
            return {}, set(self.pids)

        def query_running_processes_mib(self, include_graphics: bool = True) -> dict[int, float]:
            return {}

    v0, a0, seen0 = _attribute_nvml_vram(
        nvml=_FakeNvml(set()),
        tree_pids={1234},
        baseline_nvml_pids=set(),
        baseline_used_vram_mib=500.0,
        used_now=580.0,
        is_vulkan=False,
        docker_cid=None,
        target_seen_in_nvml=False,
    )
    assert v0 is None and a0 == "none" and not seen0, f"Pre-init host VRAM delta leaked: {(v0, a0, seen0)}"

    v1, a1, seen1 = _attribute_nvml_vram(
        nvml=_FakeNvml({1234}),
        tree_pids={1234},
        baseline_nvml_pids=set(),
        baseline_used_vram_mib=500.0,
        used_now=700.0,
        is_vulkan=False,
        docker_cid=None,
        target_seen_in_nvml=False,
    )
    assert seen1 and a1 == "nvml_exclusive_gpu_delta" and v1 == 200.0, (v1, a1, seen1)

    # Immediate queue wakeup, final sample on STOP, and --no-gpu
    with tempfile.TemporaryDirectory(prefix="geru_telem_selftest_") as tmp:
        out_json = Path(tmp) / "telemetry.json"
        mon_cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--interval-ms",
            "10",
            "--no-gpu",
            "--out",
            str(out_json),
        ]
        mon_proc = subprocess.Popen(
            mon_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        child_proc: subprocess.Popen[Any] | None = None
        try:
            assert mon_proc.stdout is not None and mon_proc.stdin is not None
            ready_line = mon_proc.stdout.readline().strip()
            assert ready_line == "MONITOR_READY", f"Expected MONITOR_READY, got {ready_line!r}"

            child_proc = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    "import time; buf = bytearray(12 * 1024 * 1024); buf[0::4096] = b'x' * (len(buf)//4096); time.sleep(0.35)",
                ]
            )
            mon_proc.stdin.write(f"ATTACH_PID {child_proc.pid}\n")
            mon_proc.stdin.write("START_WINDOW\n")
            mon_proc.stdin.flush()

            rc_child = child_proc.wait(timeout=15)
            assert rc_child == 0, f"Child exited with {rc_child}"

            mon_proc.stdin.write("END_WINDOW\n")
            mon_proc.stdin.write("STOP\n")
            mon_proc.stdin.flush()
            mon_proc.stdin.close()

            rc_mon = mon_proc.wait(timeout=15)
            stderr_txt = mon_proc.stderr.read() if mon_proc.stderr else ""
            assert rc_mon == 0, f"Monitor exited {rc_mon}: {stderr_txt}"
            assert out_json.is_file(), "Monitor did not write --out JSON"

            data = json.loads(out_json.read_text(encoding="utf-8"))
            assert data["peak_ram_mib"] is not None and data["peak_ram_mib"] > 0.0, data
            assert data["window_peak_ram_mib"] is not None and data["window_peak_ram_mib"] > 0.0, data
            assert data["vram_attribution"] == "none", data["vram_attribution"]
            assert data["active_sm_clock_mhz"] is None, data["active_sm_clock_mhz"]
            assert len(data.get("samples") or []) > 0, "Expected non-empty samples"
            if sys.platform == "win32":
                assert data["ram_metric"] == "working_set", data["ram_metric"]
                assert data["steal_pct"] is None, data["steal_pct"]
            elif sys.platform.startswith("linux"):
                assert data["ram_metric"] in (
                    "pss",
                    "status_vmrss",
                    "cgroup_memstat_first_touch_caveat",
                ), data["ram_metric"]
                assert data["steal_pct"] is not None, data["steal_pct"]

        finally:
            if child_proc is not None and child_proc.poll() is None:
                child_proc.kill()
                child_proc.wait(timeout=5)
            if mon_proc.poll() is None:
                mon_proc.kill()
                mon_proc.wait(timeout=5)

        # Large interval (5000ms) wakes immediately on STOP and takes final sample
        out_stop = Path(tmp) / "telemetry_stop.json"
        stop_cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--interval-ms",
            "5000",
            "--no-gpu",
            "--out",
            str(out_stop),
        ]
        t_stop_s = time.perf_counter()
        p_stop = subprocess.Popen(
            stop_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        try:
            assert p_stop.stdout is not None and p_stop.stdin is not None
            assert p_stop.stdout.readline().strip() == "MONITOR_READY"
            p_stop.stdin.write(f"ATTACH_PID {os.getpid()}\n")
            p_stop.stdin.write("START_WINDOW\n")
            p_stop.stdin.flush()
            time.sleep(0.05)
            p_stop.stdin.write("STOP\n")
            p_stop.stdin.flush()
            p_stop.stdin.close()
            assert p_stop.wait(timeout=3) == 0
            elapsed_stop = time.perf_counter() - t_stop_s
            assert elapsed_stop < 2.0, f"STOP did not wake up immediately (took {elapsed_stop:.2f}s)"
            stop_data = json.loads(out_stop.read_text(encoding="utf-8"))
            assert stop_data["sample_count"] >= 2, f"Expected initial + final STOP sample, got {stop_data['sample_count']}"
        finally:
            if p_stop.poll() is None:
                p_stop.kill()
                p_stop.wait(timeout=5)

    print(
        f"[TELEMETRY-MONITOR SELF-TEST PASS] platform={data['platform']} "
        f"ram_metric={data['ram_metric']} peak_ram_mib={data['peak_ram_mib']:.2f} "
        f"samples={data['sample_count']} steal_pct={data['steal_pct']}",
        flush=True,
    )
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Out-of-process 100 Hz OS & GPU telemetry monitor.")
    parser.add_argument("--interval-ms", type=float, default=10.0, help="Polling interval in ms (default: 10).")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON file path.")
    parser.add_argument("--docker-cid", type=str, default=None, help="Optional Docker container ID/name.")
    parser.add_argument("--docker-host", type=str, default=None, help="Docker Engine URI (default: DOCKER_HOST or /var/run/docker.sock).")
    parser.add_argument("--gpu-device-uuid", type=str, default=None, help="Optional target GPU UUID (GPU-...).")
    parser.add_argument("--is-vulkan", action="store_true", help="Indicate Vulkan runtime mode.")
    parser.add_argument("--no-gpu", action="store_true", help="Skip NVML/D3DKMT GPU initialization and polling.")
    parser.add_argument("--self-test", action="store_true", help="Run offline self-test and exit 0.")
    args = parser.parse_args(argv)
    if not args.self_test and args.out is None:
        parser.error("--out is required unless --self-test is set")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()
    return run_monitor(args)


if __name__ == "__main__":
    raise SystemExit(main())
