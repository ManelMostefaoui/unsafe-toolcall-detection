"""Serve the Streamlit app from a Kaggle notebook through an ngrok tunnel.

    python -m deploy.serve_kaggle                 # prints the public https URL, serves until the cell is stopped
    python -m deploy.serve_kaggle --domain my-name.ngrok-free.app   # fixed URL (ngrok static domain)

Needs a Kaggle secret NGROK_AUTHTOKEN (free account at ngrok.com -> "Your Authtoken").
The token is read from the secret and never printed.
"""
from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time

from common.config import REPO_ROOT

PORT = 8501


def _ngrok_token() -> str:
    if os.environ.get("NGROK_AUTHTOKEN"):
        return os.environ["NGROK_AUTHTOKEN"]
    try:
        from kaggle_secrets import UserSecretsClient

        return UserSecretsClient().get_secret("NGROK_AUTHTOKEN")
    except Exception as e:
        raise SystemExit("Add a Kaggle secret named NGROK_AUTHTOKEN (Add-ons -> Secrets).") from e


def _wait_for_port(port: int, timeout: float = 90) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(1)
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default=None, help="ngrok static domain, if your account has one")
    args = ap.parse_args()
    from pyngrok import ngrok

    ngrok.set_auth_token(_ngrok_token())
    log = open(REPO_ROOT / "streamlit.log", "w")
    app = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", str(REPO_ROOT / "deploy" / "app.py"),
         "--server.port", str(PORT), "--server.headless", "true", "--browser.gatherUsageStats", "false"],
        cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT)
    try:
        if not _wait_for_port(PORT):
            raise SystemExit(f"Streamlit did not start; see {REPO_ROOT / 'streamlit.log'}")
        opts = {"domain": args.domain} if args.domain else {}
        url = ngrok.connect(PORT, "http", **opts).public_url
        print(f"\n  App is live: {url}\n  (stop this cell to shut it down; log: streamlit.log)\n", flush=True)
        app.wait()
    except KeyboardInterrupt:
        pass
    finally:
        ngrok.kill()
        app.terminate()


if __name__ == "__main__":
    main()
