"""Configure the Kaggle Jupyter Server URL securely in the OS keyring."""

from __future__ import annotations

import getpass
import re
import shutil
import subprocess
import sys

import requests

KEYRING_SERVICE = "aegisvision"
KEYRING_ACCOUNT = "kaggle_jupyter_url"
ENV_VAR_NAME = "AEGIS_KAGGLE_JUPYTER_URL"


def _redact(text: str, secret: str) -> str:
    cleaned = text.replace(secret, "<REDACTED_URL>") if secret else text
    return re.sub(r"https?://[^\s'\"]+", "<REDACTED_URL>", cleaned)


def _validate_server(base_url: str) -> None:
    try:
        resp = requests.get(f"{base_url}/api/status", timeout=15)
        if resp.status_code != 200:
            raise RuntimeError(f"Jupyter API returned HTTP {resp.status_code}")
    except Exception as exc:
        raise RuntimeError(f"Failed to reach Kaggle Jupyter API: {_redact(str(exc), base_url)}") from None


def main() -> int:
    raw = getpass.getpass("Enter Kaggle VS Code Jupyter Server URL (hidden): ").strip().rstrip("/")
    if not raw:
        print("Aborted: empty URL.", file=sys.stderr)
        return 1
    if not raw.startswith("https://"):
        print("Error: URL must start with https://", file=sys.stderr)
        return 1

    try:
        _validate_server(raw)
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1

    print("Authenticated Jupyter API reachable (/api/status -> 200).")

    if shutil.which("secret-tool"):
        proc = subprocess.run(
            [
                "secret-tool",
                "store",
                "--label=AegisVision Kaggle Jupyter URL",
                "service",
                KEYRING_SERVICE,
                "account",
                KEYRING_ACCOUNT,
            ],
            input=raw,
            text=True,
            capture_output=True,
        )
        if proc.returncode == 0:
            print(
                f"Stored Kaggle Jupyter URL securely in OS keyring "
                f"(service={KEYRING_SERVICE}, account={KEYRING_ACCOUNT})."
            )
            return 0
        print("Warning: secret-tool store failed; falling back to session env instructions.", file=sys.stderr)
    else:
        print("Warning: secret-tool not found; OS keyring unavailable.", file=sys.stderr)

    print(
        "Set a session-only environment variable without echoing it:\n"
        f"  read -s {ENV_VAR_NAME} && export {ENV_VAR_NAME}"
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
