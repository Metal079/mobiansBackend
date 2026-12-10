"""Local ComfyUI health watchdog. Run on the GPU host, outside ComfyUI."""

import argparse
from collections import deque
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import subprocess
import time
from urllib.parse import urlparse

import psutil
import requests


logger = logging.getLogger("comfy.watchdog")


def same_path(first, second):
    return os.path.normcase(os.path.abspath(first)) == os.path.normcase(os.path.abspath(second))


def matches_process(info, config):
    args = info.get("cmdline") or []
    if len(args) < 2 or not same_path(args[0], config["command"][0]):
        return False
    script = args[2] if args[1] == "-u" and len(args) > 2 else args[1]
    if not os.path.isabs(script):
        if not info.get("cwd"):
            return False
        script = os.path.join(info["cwd"], script)
    if not same_path(script, config["command"][2]):
        return False
    port = "8188"
    for index, arg in enumerate(args):
        if arg == "--port" and index + 1 < len(args):
            port = args[index + 1]
        elif arg.startswith("--port="):
            port = arg.split("=", 1)[1]
    return str(port) == str(urlparse(config["url"]).port)


def find_processes(config):
    result = []
    for process in psutil.process_iter(["pid", "name"]):
        if "python" not in (process.info["name"] or "").lower():
            continue
        try:
            info = {"cmdline": process.cmdline(), "cwd": process.cwd()}
            if matches_process(info, config):
                result.append(process)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return result


def probe(session, url):
    healthy = False
    reason = ""
    try:
        response = session.get(url + "/system_stats", timeout=(3, 10))
        response.raise_for_status()
        healthy = bool(response.json().get("devices"))
        reason = "GPU health check passed" if healthy else "GPU health response has no devices"
    except (requests.RequestException, ValueError) as exc:
        reason = f"GPU health check failed: {type(exc).__name__}"
        if isinstance(exc, requests.HTTPError):
            reason += f" HTTP {exc.response.status_code}"
    busy = None
    try:
        response = session.get(url + "/queue", timeout=(3, 5))
        response.raise_for_status()
        queue = response.json()
        busy = bool(queue["queue_running"] or queue["queue_pending"])
    except (requests.RequestException, ValueError, KeyError, TypeError):
        pass
    return healthy, busy, reason


class RecoveryPolicy:
    def __init__(self, started_at):
        self.started_at = started_at
        self.failed_since = None
        self.busy_since = None
        self.last_restart = None
        self.restarts = deque()

    def decide(self, now, healthy, busy, process_exists, newest_process_started):
        while self.restarts and now - self.restarts[0] >= 3600:
            self.restarts.popleft()
        if healthy:
            self.failed_since = None
            self.busy_since = (self.busy_since if self.busy_since is not None else now) if busy else None
            return "healthy"
        if self.failed_since is None:
            self.failed_since = now
        if busy is True and self.busy_since is None:
            self.busy_since = now
        elif busy is False:
            self.busy_since = None
        if len(self.restarts) >= 3:
            return "restart_limit"
        if self.last_restart is not None and now - self.last_restart < 300:
            return "starting"
        if process_exists and now - newest_process_started < 300:
            return "starting"
        if not process_exists and busy is not True:
            return "restart"
        if now - self.failed_since < 120:
            return "waiting"
        # Give already queued/running generations the existing worker timeout.
        # Never cut off a healthy long-running generation just because it is slow.
        if self.busy_since is not None and now - self.busy_since < 7200:
            return "waiting_for_job"
        if busy is None and now - self.failed_since < 300:
            return "waiting_for_unresponsive_server"
        return "restart"

    def restarting(self, now):
        self.last_restart = now
        self.restarts.append(now)


def restart(config, processes, logs):
    # Only the configured Python/main.py/port combination can be terminated.
    for process in processes:
        try:
            if not matches_process({"cmdline": process.cmdline(), "cwd": process.cwd()}, config):
                continue
            descendants = process.children(recursive=True)
            logger.warning("Terminating unhealthy ComfyUI pid=%s", process.pid)
            for child in reversed(descendants):
                try:
                    child.terminate()
                except psutil.NoSuchProcess:
                    pass
            process.terminate()
            _, alive = psutil.wait_procs(descendants + [process], timeout=10)
            for child in alive:
                child.kill()
        except psutil.NoSuchProcess:
            pass
    # Desktop may have restarted its own backend while we waited.
    time.sleep(3)
    if find_processes(config):
        logger.info("Existing ComfyUI relaunch detected; adopting it")
        return
    for connection in psutil.net_connections(kind="tcp"):
        if connection.status == psutil.CONN_LISTEN and connection.laddr.port == urlparse(config["url"]).port:
            raise RuntimeError("Configured port belongs to another process; refusing duplicate launch")
    output = logs / "comfy-process.log"
    if output.exists() and output.stat().st_size > 20 * 1024 * 1024:
        output.replace(logs / "comfy-process.previous.log")
    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    with output.open("ab", buffering=0) as stream:
        child = subprocess.Popen(config["command"], cwd=config["working_directory"], env=environment,
                                 stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                 creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    logger.warning("ComfyUI started pid=%s", child.pid)
    return child


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--once", action="store_true", help="Check health without changing processes")
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    if urlparse(config["url"]).hostname not in {"127.0.0.1", "localhost"}:
        raise ValueError("The watchdog must monitor the local GPU host")
    command = config["command"]
    if len(command) < 3 or command[1] != "-u" or not all(Path(p).is_file() for p in (command[0], command[2])):
        raise ValueError("Configured interpreter or ComfyUI main.py is missing")
    logs = config_path.parent / "logs"
    logs.mkdir(exist_ok=True)
    handler = RotatingFileHandler(logs / "watchdog.log", maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    policy = RecoveryPolicy(time.time())
    state_path = logs / "state.json"
    if state_path.exists():
        previous = json.loads(state_path.read_text())
        policy.restarts.extend(previous.get("restarts", []))
        policy.last_restart = previous.get("last_restart")
    previous_action = None
    launched_child = None
    with requests.Session() as session:
        session.trust_env = False
        while True:
            now = time.time()
            if launched_child is not None:
                launched_child.poll()
            if (config_path.parent / "PAUSED").exists() and not args.once:
                action, reason = "paused", "PAUSED file exists"
            else:
                healthy, busy, reason = probe(session, config["url"])
                if args.once:
                    print(json.dumps({"healthy": healthy, "busy": busy, "reason": reason}))
                    return 0 if healthy else 1
                processes = find_processes(config)
                newest = max((p.create_time() for p in processes), default=0)
                action = policy.decide(now, healthy, busy, bool(processes), newest)
                if action == "restart":
                    policy.restarting(now)
                    logger.error("Recovering ComfyUI: %s", reason)
                    try:
                        launched_child = restart(config, processes, logs)
                    except (OSError, psutil.Error, RuntimeError) as exc:
                        logger.exception("Recovery failed: %s", type(exc).__name__)
            if action != previous_action:
                logger.warning("Watchdog status=%s: %s", action, reason)
                previous_action = action
            snapshot = {"checked_at": now, "status": action, "reason": reason,
                        "restarts": list(policy.restarts), "last_restart": policy.last_restart}
            temporary = state_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(snapshot, indent=2))
            temporary.replace(state_path)
            time.sleep(30)


if __name__ == "__main__":
    raise SystemExit(main())
