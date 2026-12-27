"""Uygulamayı Mac açılışında arka planda başlatır (launchd).

python -m backend.autostart install | uninstall
"""

from __future__ import annotations

import argparse
import os
import plistlib
import subprocess
import sys
from pathlib import Path

from backend.config import ROOT

LABEL = "com.spamcollector.api"
PLIST = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
LOG = Path.home() / "Library" / "Logs" / "spam-collector.log"
PORT = 8000


def build_plist() -> dict:
    command = [sys.executable, "-m", "uvicorn", "backend.main:app"]
    return {
        "Label": LABEL,
        "ProgramArguments": [*command, "--host", "127.0.0.1", "--port", str(PORT)],
        "WorkingDirectory": str(ROOT),
        "RunAtLoad": True,
        "KeepAlive": True,
        "ThrottleInterval": 30,
        "StandardOutPath": str(LOG),
        "StandardErrorPath": str(LOG),
    }


def permission_target() -> str:
    # python.org ve Homebrew kurulumları kendini Python.app olarak yeniden başlatır;
    # macOS izni ona sorar
    app = Path(sys.base_prefix) / "Resources" / "Python.app"
    return str(app) if app.exists() else os.path.realpath(sys.executable)


def _launchctl(*args: str) -> int:
    return subprocess.run(["launchctl", *args], capture_output=True, check=False).returncode


def install() -> None:
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    PLIST.write_bytes(plistlib.dumps(build_plist()))
    domain = f"gui/{os.getuid()}"
    _launchctl("bootout", f"{domain}/{LABEL}")
    if _launchctl("bootstrap", domain, str(PLIST)) != 0:
        sys.exit(f"launchd başlatamadı. Ayrıntı: {LOG}")
    print(f"Kuruldu: http://localhost:{PORT} (günlük: {LOG})")
    print("SMS okumak için Tam Disk Erişimi listesine şu programı ekleyin:")
    print(f"  {permission_target()}")


def uninstall() -> None:
    _launchctl("bootout", f"gui/{os.getuid()}/{LABEL}")
    PLIST.unlink(missing_ok=True)
    print("Kaldırıldı.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Açılışta otomatik başlatma")
    parser.add_argument("action", choices=["install", "uninstall"])
    action = parser.parse_args().action
    if sys.platform != "darwin":
        sys.exit("Bu komut yalnızca macOS'ta çalışır.")
    install() if action == "install" else uninstall()


if __name__ == "__main__":
    main()
