"""Start the API and the dashboard together. Ctrl+C stops both."""
import os
import socket
import subprocess
import sys
import time
import urllib.request

from feedback_analytics import config


def api_is_up() -> bool:
    try:
        with urllib.request.urlopen(f"{config.API_URL}/api/health", timeout=2) as response:
            return response.status == 200
    except OSError:
        return False


def port_in_use(port: int) -> bool:
    with socket.socket() as probe:
        probe.settimeout(1)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def main() -> int:
    for port, variable in ((config.API_PORT, "API_PORT"),
                           (config.DASHBOARD_PORT, "DASHBOARD_PORT")):
        if port_in_use(port):
            print(f"Port {port} is already in use. Stop that program (the app may already be "
                  f"running) or set {variable} to another port.")
            return 1
    processes = [subprocess.Popen([sys.executable, "run_api.py"], cwd=config.ROOT)]
    try:
        deadline = time.time() + 60
        while not api_is_up():
            if processes[0].poll() is not None or time.time() > deadline:
                print("The API did not start; see the messages above.")
                return 1
            time.sleep(0.5)
        processes.append(subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run", "dashboard/app.py",
             "--server.port", str(config.DASHBOARD_PORT), "--server.address", "127.0.0.1",
             "--server.headless", os.getenv("HEADLESS", "false")],
            cwd=config.ROOT))
        print(f"Dashboard: http://127.0.0.1:{config.DASHBOARD_PORT}", flush=True)
        while all(p.poll() is None for p in processes):
            time.sleep(1)
        print("One of the servers stopped; shutting down.")
        return 1
    except KeyboardInterrupt:
        return 0
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()


if __name__ == "__main__":
    sys.exit(main())
