"""Optional Google Drive checkpoint sync helper for Colab GPU runs.

Supports two authentication modes (neither requires hardcoding credentials):
  1. OAuth JSON file uploaded to ``/tmp/drive_creds.json`` (deleted from VM disk
     immediately after loading into memory) OR stored as a Colab Secret / env var.
  2. Standard Colab-mounted Google Drive folder at ``/content/drive/MyDrive``.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any


class DriveSync:
    """Uploads and downloads checkpoints/metrics to Google Drive via API or mounted path."""

    def __init__(
        self,
        remote_folder: str = "Sapera/checkpoints/v1",
        *,
        creds_path: str = "/tmp/drive_creds.json",
        secret_name: str = "SAPERA_GDRIVE_JSON",
        mounted_root: str = "/content/drive/MyDrive",
        delete_creds_file: bool = True,
    ) -> None:
        self.remote_folder = remote_folder.strip("/")
        self.mode: str = "none"
        self._service: Any = None
        self._folder_id: str | None = None
        self._mounted_dir: Path | None = None

        raw_json: str | None = None
        if os.path.exists(creds_path):
            raw_json = Path(creds_path).read_text(encoding="utf-8")
            if delete_creds_file:
                os.remove(creds_path)  # Remove credentials from VM disk immediately
        else:
            raw_json = os.environ.get(secret_name)
            if not raw_json:
                try:
                    from google.colab import userdata  # type: ignore[import-not-found]

                    raw_json = userdata.get(secret_name)
                except Exception:
                    raw_json = None

        if raw_json:
            self._init_api(raw_json)
        elif os.path.isdir(mounted_root):
            self._mounted_dir = Path(mounted_root) / self.remote_folder
            self._mounted_dir.mkdir(parents=True, exist_ok=True)
            self.mode = "mounted"
        else:
            raise RuntimeError(
                "Could not initialize DriveSync: no credentials found at "
                f"{creds_path!r}, no Colab secret/env {secret_name!r}, and "
                f"{mounted_root!r} is not mounted."
            )

    def _init_api(self, raw_json: str) -> None:
        from google.auth.transport.requests import Request  # type: ignore[import-not-found]
        from google.oauth2.credentials import Credentials  # type: ignore[import-not-found]
        from googleapiclient.discovery import build  # type: ignore[import-not-found]

        info = json.loads(raw_json)
        creds = Credentials(
            token=None,
            refresh_token=info["refresh_token"],
            token_uri=info.get("token_uri", "https://oauth2.googleapis.com/token"),
            client_id=info["client_id"],
            client_secret=info["client_secret"],
            scopes=["https://www.googleapis.com/auth/drive"],
        )
        creds.refresh(Request())
        self._service = build("drive", "v3", credentials=creds, cache_discovery=False)
        self._folder_id = self._get_or_create_folder(self.remote_folder)
        self.mode = "api"

    def _get_or_create_folder(self, path: str, *, create: bool = True) -> str:
        parent_id = "root"
        for part in [p for p in path.strip("/").split("/") if p]:
            q = (
                f"name = '{part}' and '{parent_id}' in parents "
                "and mimeType = 'application/vnd.google-apps.folder' and trashed = false"
            )
            files = (
                self._service.files()
                .list(q=q, fields="files(id)", pageSize=10)
                .execute()
                .get("files", [])
            )
            if files:
                parent_id = files[0]["id"]
            elif create:
                meta = {
                    "name": part,
                    "mimeType": "application/vnd.google-apps.folder",
                    "parents": [parent_id],
                }
                parent_id = (
                    self._service.files().create(body=meta, fields="id").execute()["id"]
                )
            else:
                raise FileNotFoundError(f"Drive folder not found: {path}")
        return parent_id

    def list_files(self) -> list[str]:
        """List filenames currently stored in ``remote_folder``."""
        if self.mode == "mounted":
            assert self._mounted_dir is not None
            return sorted(p.name for p in self._mounted_dir.iterdir() if p.is_file())

        q = f"'{self._folder_id}' in parents and trashed = false"
        files = (
            self._service.files()
            .list(q=q, fields="files(id, name)", pageSize=100)
            .execute()
            .get("files", [])
        )
        return sorted(str(f["name"]) for f in files)

    def upload(self, local_path: str | Path, remote_name: str | None = None) -> str:
        """Upload (create or overwrite) a single file into ``remote_folder``."""
        src = Path(local_path)
        name = remote_name or src.name

        if self.mode == "mounted":
            assert self._mounted_dir is not None
            dst = self._mounted_dir / name
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            shutil.copy2(src, tmp)
            tmp.replace(dst)
            return str(dst)

        from googleapiclient.http import MediaFileUpload  # type: ignore[import-not-found]

        media = MediaFileUpload(str(src), resumable=True, chunksize=50 * 1024 * 1024)
        q = f"name = '{name}' and '{self._folder_id}' in parents and trashed = false"
        existing = (
            self._service.files()
            .list(q=q, fields="files(id)", pageSize=1)
            .execute()
            .get("files", [])
        )
        if existing:
            req = self._service.files().update(fileId=existing[0]["id"], media_body=media)
        else:
            req = self._service.files().create(
                body={"name": name, "parents": [self._folder_id]},
                media_body=media,
                fields="id",
            )
        resp = None
        while resp is None:
            _, resp = req.next_chunk(num_retries=5)
        return str(resp["id"])

    def download_if_exists(
        self,
        remote_name: str,
        local_path: str | Path,
    ) -> Path | None:
        """Download ``remote_name`` from ``remote_folder`` if present; else return ``None``."""
        dst = Path(local_path)
        dst.parent.mkdir(parents=True, exist_ok=True)

        if self.mode == "mounted":
            assert self._mounted_dir is not None
            src = self._mounted_dir / remote_name
            if not src.exists():
                return None
            shutil.copy2(src, dst)
            return dst

        from googleapiclient.http import MediaIoBaseDownload  # type: ignore[import-not-found]

        q = f"name = '{remote_name}' and '{self._folder_id}' in parents and trashed = false"
        existing = (
            self._service.files()
            .list(q=q, fields="files(id)", pageSize=1)
            .execute()
            .get("files", [])
        )
        if not existing:
            return None

        tmp = dst.with_suffix(dst.suffix + ".tmp")
        req = self._service.files().get_media(fileId=existing[0]["id"])
        with open(tmp, "wb") as fh:
            dl = MediaIoBaseDownload(fh, req, chunksize=50 * 1024 * 1024)
            done = False
            while not done:
                _, done = dl.next_chunk(num_retries=5)
        tmp.replace(dst)
        return dst
