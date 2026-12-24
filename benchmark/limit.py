"""Run one benchmark task per user in a checked Linux cgroup v2 scope."""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

GIB = 1 << 30


def available():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("Cannot check available memory")


def stalled(text):
    """Share of the last ten seconds in which some task waited for memory."""
    return float(text.split("avg10=")[1].split()[0])


def monitor(command):
    group = Path("/sys/fs/cgroup" + Path("/proc/self/cgroup").read_text().strip().split("::")[1])
    limits = {"memory.max": 6 * GIB, "memory.high": "max", "memory.swap.max": 0, "pids.max": 128}
    for metric, expected in limits.items():
        if (group / metric).read_text().strip() != str(expected):
            raise SystemExit(f"Could not enforce {metric}")
    quota, period = (group / "cpu.max").read_text().split()
    if quota == "max" or int(quota) > 2 * int(period):
        raise SystemExit("Missing CPU quota")
    cpus = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, cpus[:3:2] if len(cpus) > 2 else cpus)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.update(RAYON_NUM_THREADS="2", GOMAXPROCS="2")
    minimum = available()
    if minimum < 10 * GIB or shutil.disk_usage(".").free < 20 * GIB:
        raise SystemExit("Need at least 10 GiB available memory and 20 GiB free disk to start")
    os.nice(8)
    data = Path("data")
    data.mkdir(exist_ok=True)
    job = dict(start=time.time(), command=command, cpus=sorted(os.sched_getaffinity(0)), **limits)
    print(f"Verified 6 GiB limit, no swap, CPUs {job['cpus']}", flush=True)
    process = subprocess.Popen(command, start_new_session=True)
    try:
        while process.poll() is None:
            minimum = min(minimum, available())
            if minimum < 5 * GIB or shutil.disk_usage(".").free < 10 * GIB:
                raise SystemExit("Stopping to preserve workstation headroom")
            if stalled((group / "memory.pressure").read_text()) > 25:
                raise SystemExit("Stopping because the job is short of memory")
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                continue
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        job.update(elapsed=time.time() - job["start"], exit=process.returncode,
                   min_available=minimum, group_peak=int((group / "memory.peak").read_text()))
        with (data / "jobs.jsonl").open("a") as out:
            print(json.dumps(job), file=out)
    return process.returncode if process.returncode >= 0 else 128 - process.returncode


if __name__ == "__main__":
    if sys.argv[1] == "--monitor":
        sys.exit(monitor(sys.argv[2:]))
    script = Path(__file__).parent / sys.argv[1]
    # No soft limit: throttling without swap stalls the job, and systemd-oomd may then kill the whole terminal.
    # A fixed scope name prevents a second benchmark from starting during a run.
    os.execvp("systemd-run", [
        "systemd-run", "--user", "--scope", "--collect", "--quiet", "--unit=mimik-benchmark",
        "--expand-environment=no", "-p", "MemoryHigh=infinity", "-p", "MemoryMax=6G",
        "-p", "MemorySwapMax=0", "-p", "CPUQuota=200%", "-p", "TasksMax=128",
        sys.executable, __file__, "--monitor", sys.executable, str(script), *sys.argv[2:],
    ])
