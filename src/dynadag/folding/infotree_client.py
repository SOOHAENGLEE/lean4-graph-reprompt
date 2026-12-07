"""Single-worker persistent Lean v4.15.0 Mathlib InfoTree & verifier client.

Why a persistent worker process:
  Importing `Mathlib` from a cold `lean` invocation takes tens of seconds and
  allocates gigabytes of memory on every proof check. Keeping one long-lived
  `InfoTreeDAGWorker` subprocess alive allows the OS to keep shared `.olean`
  pages memory-mapped (`mmap`) across hundreds of sequential `extract_dag` and
  `verify` requests, reducing per-check latency to milliseconds while preventing
  WSL2/host OOM via explicit `VmRSS` / `RssAnon` watchdog recycles.
"""

from __future__ import annotations

import atexit
import json
import os
import select
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Optional


DEFAULT_WORKER_BIN = (
    Path(__file__).resolve().parents[3]
    / "lean_mathlib_env"
    / ".lake"
    / "build"
    / "bin"
    / "InfoTreeDAGWorker"
)


class PersistentLeanInfoTreeWorker:
    """Manages one persistent Lean v4.15.0 + Mathlib worker process with RSS guard."""

    def __init__(
        self,
        worker_bin: Optional[str | Path] = None,
        rss_limit_mb: float = 6500.0,
        startup_timeout_sec: float = 90.0,
        request_timeout_sec: float = 30.0,
        rss_anon_limit_mb: Optional[float] = 2500.0,
    ) -> None:
        self.worker_bin = Path(worker_bin) if worker_bin else DEFAULT_WORKER_BIN
        self.rss_limit_mb = float(rss_limit_mb)
        self.rss_anon_limit_mb = float(rss_anon_limit_mb) if rss_anon_limit_mb is not None else None
        self.startup_timeout_sec = float(startup_timeout_sec)
        self.request_timeout_sec = float(request_timeout_sec)
        self._proc: Optional[subprocess.Popen[str]] = None
        self.ready_info: Dict[str, Any] = {}
        self.restart_count: int = 0
        self._lean_path: Optional[str] = None
        atexit.register(self.close)

    def _resolve_lean_path(self, env: Dict[str, str]) -> str:
        # Why cache LEAN_PATH: `lake env printenv` invokes Lake startup checks on each
        # call; resolving it once per client avoids repeated ~1s spawn overhead on restarts.
        if self._lean_path is not None:
            return self._lean_path
        lake_dir = str(self.worker_bin.parents[3])
        out = subprocess.check_output(
            ["lake", "env", "printenv", "LEAN_PATH"],
            cwd=lake_dir,
            env=env,
            text=True,
            timeout=30.0,
        ).strip()
        self._lean_path = out
        return out

    def _spawn(self) -> None:
        """Start `InfoTreeDAGWorker` over line-buffered stdio pipes and await its ready banner."""
        if not self.worker_bin.exists():
            raise FileNotFoundError(f"InfoTreeDAGWorker binary not found: {self.worker_bin}")
        env = os.environ.copy()
        elan_bin = os.path.expanduser("~/.elan/bin")
        if elan_bin not in env.get("PATH", ""):
            env["PATH"] = f"{elan_bin}:{env.get('PATH', '')}"
        env["LEAN_PATH"] = self._resolve_lean_path(env)
        self._proc = subprocess.Popen(
            [str(self.worker_bin)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            cwd=str(self.worker_bin.parents[3]),
            env=env,
        )
        ready_line = self._readline_with_timeout(self.startup_timeout_sec)
        if not ready_line:
            stderr_txt = self._drain_stderr()
            self.close()
            raise RuntimeError(f"InfoTreeDAGWorker failed to send ready banner: {stderr_txt}")
        info = json.loads(ready_line)
        if info.get("status") != "ready":
            self.close()
            raise RuntimeError(f"Unexpected ready payload: {info}")
        self.ready_info = info

    def _drain_stderr(self) -> str:
        if not self._proc or not self._proc.stderr:
            return ""
        chunks = []
        while select.select([self._proc.stderr], [], [], 0.0)[0]:
            line = self._proc.stderr.readline()
            if not line:
                break
            chunks.append(line)
        return "".join(chunks[-20:])

    def _readline_with_timeout(self, timeout_sec: float) -> Optional[str]:
        """Read one non-empty JSON line with `select` timeout so hung tactics never deadlock."""
        if not self._proc or not self._proc.stdout:
            return None
        fd = self._proc.stdout.fileno()
        deadline = time.monotonic() + timeout_sec
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                return None
            rlist, _, _ = select.select([fd], [], [], rem)
            if not rlist:
                return None
            line = self._proc.stdout.readline()
            if not line:
                return None
            stripped = line.strip()
            if stripped:
                return stripped

    def ensure_started(self) -> None:
        if self._proc is None or self._proc.poll() is not None:
            self._spawn()

    def _read_proc_status_kb(self, field_prefix: str) -> float:
        if not self._proc or self._proc.poll() is not None:
            return 0.0
        status_path = f"/proc/{self._proc.pid}/status"
        try:
            with open(status_path, "r", encoding="utf-8") as f:
                for ln in f:
                    if ln.startswith(field_prefix):
                        parts = ln.split()
                        if len(parts) >= 2:
                            return float(parts[1]) / 1024.0
        except OSError:
            pass
        return 0.0

    def get_rss_mb(self) -> float:
        """Return total resident set size (`VmRSS`, including shared mmap'd `.olean` pages) in MiB."""
        return self._read_proc_status_kb("VmRSS:")

    def get_rss_anon_mb(self) -> float:
        """Return private anonymous heap RSS (`RssAnon`) in MiB to isolate actual Lean heap growth."""
        return self._read_proc_status_kb("RssAnon:")

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
        except Exception:
            pass
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except Exception:
                    pass

    def restart(self) -> None:
        self.close()
        self.restart_count += 1
        self._spawn()

    def request(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self.ensure_started()
        assert self._proc is not None and self._proc.stdin is not None
        norm_payload = dict(payload)
        if "code" in norm_payload and isinstance(norm_payload["code"], str):
            norm_payload["code"] = norm_payload["code"].replace("\r\n", "\n")
        line_in = json.dumps(norm_payload, ensure_ascii=False)
        try:
            self._proc.stdin.write(line_in + "\n")
            self._proc.stdin.flush()
            resp_line = self._readline_with_timeout(self.request_timeout_sec)
        except Exception as exc:
            self.restart()
            return {"id": payload.get("id", "req"), "ok": False, "error": f"worker_io_error:{exc}"}

        if resp_line is None:
            self.restart()
            return {"id": payload.get("id", "req"), "ok": False, "error": "worker_timeout_or_eof"}

        try:
            resp = json.loads(resp_line)
        except json.JSONDecodeError as exc:
            self.restart()
            return {"id": payload.get("id", "req"), "ok": False, "error": f"bad_json:{exc}"}

        # Why check both VmRSS and RssAnon after every request:
        # `.olean` file-backed mmap pages are shareable and mostly benign, whereas
        # `RssAnon` reflects accumulated Lean elaborator/environment heap state across
        # proofs. Recycling cleanly when either threshold is exceeded caps memory on
        # 500+ sequential kernel checks without corrupting the current response.
        rss_mb = self.get_rss_mb()
        rss_anon_mb = self.get_rss_anon_mb()
        resp["worker_rss_mb"] = round(rss_mb, 2)
        resp["worker_rss_anon_mb"] = round(rss_anon_mb, 2)
        if rss_mb > self.rss_limit_mb or (
            self.rss_anon_limit_mb is not None and rss_anon_mb > self.rss_anon_limit_mb
        ):
            self.restart()
        return resp

    def extract_dag(self, code: str, req_id: str = "extract") -> Dict[str, Any]:
        """Extract `InfoTree` tactical nodes, `Meta.isProp` flags, and MVar dependencies."""
        return self.request({"id": req_id, "mode": "extract_dag", "code": code})

    def verify(
        self, code: str, target_decl: str = "", req_id: str = "verify"
    ) -> Dict[str, Any]:
        """Elaborate `code` in Lean v4.15.0 + Mathlib and report kernel diagnostics/axioms."""
        return self.request(
            {"id": req_id, "mode": "verify", "code": code, "target_decl": target_decl}
        )

    def __enter__(self) -> "PersistentLeanInfoTreeWorker":
        self.ensure_started()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
