"""Запуск сайта кнопкой Run в редакторе."""
import os
from pathlib import Path
import runpy
import subprocess
import sys
import webbrowser
from urllib.request import urlopen


def main():
    root = Path(__file__).resolve().parent
    os.chdir(root)
    url = "http://127.0.0.1:8521/"
    try:
        with urlopen(url + "_stcore/health", timeout=1) as response:
            if response.read(16).strip() == b"ok":
                print("Сайт уже запущен", url)
                webbrowser.open(url)
                return
    except OSError:
        pass

    python = root / ".venv_paddle" / "Scripts" / "python.exe"
    local = root / "python.local"
    if not python.is_file() and local.is_file():
        python = Path(local.read_text(encoding="utf-8").strip())
    if python.is_file() and not python.samefile(sys.executable):
        sys.exit(subprocess.call([str(python), str(root / "main.py")]))
    try:
        import streamlit
    except ImportError:
        sys.exit("Запустите START.bat для установки библиотек проекта.")
    sys.argv = ["streamlit", "run", "app.py", "--server.address=127.0.0.1",
                "--server.port=8521", "--browser.serverAddress=127.0.0.1",
                "--browser.gatherUsageStats=false"]
    runpy.run_module("streamlit", run_name="__main__")


if __name__ == "__main__":
    main()
