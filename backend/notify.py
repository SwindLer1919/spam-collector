from __future__ import annotations

import subprocess
import sys

# Metin betiğe eklenmez, argüman olarak verilir: mesajın içindeki AppleScript çalışamaz.
_SCRIPT = """on run argv
display notification (item 2 of argv) with title (item 1 of argv)
end run"""


def notify(title: str, body: str) -> None:
    if sys.platform != "darwin":
        return
    try:
        subprocess.run(
            ["osascript", "-", title, body],
            input=_SCRIPT.encode(),
            capture_output=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        pass
