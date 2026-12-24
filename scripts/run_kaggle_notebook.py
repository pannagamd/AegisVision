"""Execute a local .ipynb notebook on the remote Kaggle Jupyter Server."""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

import nbformat
import requests
import websocket

KEYRING_SERVICE = "aegisvision"
KEYRING_ACCOUNT = "kaggle_jupyter_url"
ENV_VAR_NAME = "AEGIS_KAGGLE_JUPYTER_URL"


def _redact(text: str, secret: str = "") -> str:
    cleaned = text.replace(secret, "<REDACTED_URL>") if secret else text
    return re.sub(r"(https?|wss?)://[^\s'\"]+", "<REDACTED_URL>", cleaned)


def _get_server_url() -> str:
    env_url = os.environ.get(ENV_VAR_NAME, "").strip().rstrip("/")
    if env_url:
        return env_url
    if shutil.which("secret-tool"):
        proc = subprocess.run(
            ["secret-tool", "lookup", "service", KEYRING_SERVICE, "account", KEYRING_ACCOUNT],
            text=True,
            capture_output=True,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip().rstrip("/")
    raise RuntimeError(
        "Kaggle Jupyter URL not found in AEGIS_KAGGLE_JUPYTER_URL or OS keyring. "
        "Run: python3 scripts/setup_kaggle_connection.py"
    )


def _create_kernel(base_url: str, kernel_name: str) -> str:
    resp = requests.post(f"{base_url}/api/kernels", json={"name": kernel_name}, timeout=20)
    if resp.status_code not in (200, 201):
        raise RuntimeError(f"Failed to create remote kernel (HTTP {resp.status_code})")
    return str(resp.json()["id"])


def _delete_kernel(base_url: str, kernel_id: str) -> None:
    try:
        requests.delete(f"{base_url}/api/kernels/{kernel_id}", timeout=15)
    except Exception:
        pass


def _execute_cell(
    ws: websocket.WebSocket,
    code: str,
    cell_index: int,
    session_id: str,
    secret_url: str,
) -> tuple[int | None, list[nbformat.NotebookNode], bool]:
    msg_id = str(uuid.uuid4())
    req = {
        "header": {
            "msg_id": msg_id,
            "username": "aegisvision",
            "session": session_id,
            "msg_type": "execute_request",
            "version": "5.3",
        },
        "parent_header": {},
        "metadata": {},
        "content": {
            "code": code,
            "silent": False,
            "store_history": True,
            "user_expressions": {},
            "allow_stdin": False,
            "stop_on_error": True,
        },
        "channel": "shell",
    }
    ws.send(json.dumps(req))

    outputs: list[nbformat.NotebookNode] = []
    exec_count: int | None = None
    had_error = False
    reply_received = False
    idle_received = False

    while not (reply_received and idle_received):
        raw_msg = ws.recv()
        if not raw_msg:
            raise ConnectionError("WebSocket closed while waiting for cell output")
        msg = json.loads(raw_msg)
        if msg.get("parent_header", {}).get("msg_id") != msg_id:
            continue

        mtype = msg.get("msg_type")
        content = msg.get("content", {})

        if mtype == "stream":
            text = _redact(content.get("text", ""), secret_url)
            name = content.get("name", "stdout")
            sys.stdout.write(text)
            sys.stdout.flush()
            outputs.append(nbformat.v4.new_output("stream", name=name, text=text))
        elif mtype == "execute_result":
            exec_count = content.get("execution_count", exec_count)
            data = {
                k: _redact(v, secret_url) if isinstance(v, str) else v
                for k, v in content.get("data", {}).items()
            }
            if "text/plain" in data:
                print(data["text/plain"])
            outputs.append(
                nbformat.v4.new_output(
                    "execute_result",
                    execution_count=exec_count,
                    data=data,
                    metadata=content.get("metadata", {}),
                )
            )
        elif mtype == "display_data":
            data = {
                k: _redact(v, secret_url) if isinstance(v, str) else v
                for k, v in content.get("data", {}).items()
            }
            outputs.append(
                nbformat.v4.new_output(
                    "display_data",
                    data=data,
                    metadata=content.get("metadata", {}),
                )
            )
        elif mtype == "error":
            had_error = True
            ename = content.get("ename", "Error")
            evalue = _redact(content.get("evalue", ""), secret_url)
            tb = [_redact(line, secret_url) for line in content.get("traceback", [])]
            print(f"\n[Cell {cell_index} ERROR] {ename}: {evalue}", file=sys.stderr)
            for line in tb:
                print(line, file=sys.stderr)
            outputs.append(
                nbformat.v4.new_output("error", ename=ename, evalue=evalue, traceback=tb)
            )
        elif mtype == "execute_reply":
            reply_received = True
            exec_count = content.get("execution_count", exec_count)
            if content.get("status") == "error":
                had_error = True
        elif mtype == "status" and content.get("execution_state") == "idle":
            idle_received = True

    return exec_count, outputs, had_error


def run_notebook(
    notebook_path: Path,
    out_path: Path,
    kernel_name: str = "python3",
    timeout: int = 1800,
) -> int:
    if not notebook_path.is_file():
        print(f"Notebook not found: {notebook_path}", file=sys.stderr)
        return 1

    base_url = _get_server_url()
    nb = nbformat.read(notebook_path, as_version=4)
    out_nb = copy.deepcopy(nb)

    kernel_id: str | None = None
    ws: websocket.WebSocket | None = None
    session_id = str(uuid.uuid4())
    exit_code = 0

    try:
        kernel_id = _create_kernel(base_url, kernel_name)
        print(f"Created dedicated remote kernel: {kernel_id} ({kernel_name})")
        ws_url = base_url.replace("https://", "wss://", 1) + f"/api/kernels/{kernel_id}/channels"
        ws = websocket.create_connection(ws_url, timeout=timeout)

        for idx, cell in enumerate(out_nb.cells):
            if cell.cell_type != "code":
                continue
            code = "".join(cell.source)
            if not code.strip():
                cell.execution_count = None
                cell.outputs = []
                continue

            print(f"\n--- Running cell {idx} ---")
            exec_count, outputs, had_error = _execute_cell(
                ws=ws,
                code=code,
                cell_index=idx,
                session_id=session_id,
                secret_url=base_url,
            )
            cell.execution_count = exec_count
            cell.outputs = outputs
            if had_error:
                print(f"\nStopping on cell {idx} failure (no automatic retry).", file=sys.stderr)
                exit_code = 1
                break

    except Exception as exc:
        print(f"\nRemote execution aborted: {_redact(str(exc), base_url)}", file=sys.stderr)
        exit_code = 1
    finally:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(out_nb, out_path)
        print(f"\nSaved executed notebook to: {out_path}")
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass
        if kernel_id is not None:
            _delete_kernel(base_url, kernel_id)
            print(f"Shut down dedicated remote kernel: {kernel_id}")

    return exit_code


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a local notebook on the Kaggle Jupyter Server.")
    parser.add_argument("notebook", help="Path to source .ipynb notebook.")
    parser.add_argument("--out", default=None, help="Output path (default: <stem>.executed.ipynb).")
    parser.add_argument("--kernel-name", default="python3", help="Remote kernelspec name.")
    parser.add_argument("--timeout", type=int, default=1800, help="WebSocket recv timeout in seconds.")
    args = parser.parse_args()

    nb_path = Path(args.notebook)
    out_path = Path(args.out) if args.out else nb_path.with_name(f"{nb_path.stem}.executed.ipynb")
    return run_notebook(nb_path, out_path, kernel_name=args.kernel_name, timeout=args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
