"""Start all six MCP servers over streamable HTTP for local development (`ra-servers`)."""

from __future__ import annotations

import signal
import subprocess
import sys
import time

from research_assistant.config import MCP_SERVER_PORTS


def main() -> None:
    procs = []
    for name, port in MCP_SERVER_PORTS.items():
        cmd = [sys.executable, "-m", f"research_assistant.mcp_servers.{name}", "--transport", "http", "--port", str(port)]
        procs.append(subprocess.Popen(cmd))
        print(f"started {name:16s} http://127.0.0.1:{port}/mcp")

    def stop(*_):
        for p in procs:
            p.terminate()
        for p in procs:
            p.wait(timeout=10)
        sys.exit(0)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    while True:
        for p in procs:
            if p.poll() is not None:
                print(f"server exited with code {p.returncode}; stopping all", file=sys.stderr)
                stop()
        time.sleep(1)


if __name__ == "__main__":
    main()
