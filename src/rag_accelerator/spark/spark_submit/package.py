# © Copyright IBM Corporation 2026.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import zipfile
from pathlib import Path
from typing import Any

import rag_accelerator

from .payload import app_prefix
from .settings import ClusterSettings

PACKAGE_ZIP_NAME = "rag_accelerator_spark.zip"
ENTRYPOINTS = ("ingestion_pipeline_app.py", "taxonomy_pipeline_app.py")
FIXED_TIME = (1980, 1, 1, 0, 0, 0)


def package_files(root: Path) -> list[Path]:
    return sorted(
        p
        for p in root.rglob("*.py")
        if "__pycache__" not in p.parts and p.name not in ENTRYPOINTS
    )


def build_package(out_dir: Path, root: Path | None = None) -> Path:
    """Zip of the rag_accelerator package (including rag_accelerator.spark) for addPyFile.

    The zip is deterministic (sorted entries, fixed timestamps), holds entries under "<root.name>/" and is always
    named PACKAGE_ZIP_NAME, so each upload overwrites the previous object under the apps prefix.
    """
    root = root or Path(rag_accelerator.__file__).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / PACKAGE_ZIP_NAME
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in package_files(root):
            arcname = f"{root.name}/{path.relative_to(root).as_posix()}"
            info = zipfile.ZipInfo(arcname, FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, path.read_bytes())
    return target


def upload_app(
    s3: Any,
    settings: ClusterSettings,
    package: Path,
    entrypoint: str = "ingestion_pipeline_app.py",
) -> None:
    """Upload the package zip and the entrypoint to s3://<app bucket>/<app prefix>apps/."""
    prefix = app_prefix(settings)
    bucket = settings.app_s3.bucket
    s3.upload_file(str(package), bucket, f"{prefix}{package.name}")
    s3.upload_file(
        str(Path(__file__).with_name(entrypoint)),
        bucket,
        f"{prefix}{entrypoint}",
    )
