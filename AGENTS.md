# AegisVision Workspace Agent Instructions

- **Remote Kaggle notebook execution:** By default, run every AegisVision `.ipynb` notebook on the connected Kaggle GPU server using:
  ```bash
  python3 scripts/run_kaggle_notebook.py <notebook.ipynb>
  ```
- **Connection & secrets:** Never store, print, or hardcode the Kaggle Jupyter Server URL or tokens inside repository files, notebook cells, logs, or responses. The connection is managed separately via `scripts/setup_kaggle_connection.py` (OS keyring or `AEGIS_KAGGLE_JUPYTER_URL`).
- **Safety:** Never fall back to local GPU/CPU model training, never automatically rerun an interrupted training cell, and never restart or shut down a shared kernel you did not create.
