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

from dataclasses import dataclass, field
from urllib.parse import urlsplit


@dataclass
class S3Settings:
    """One S3 location (endpoint, bucket and key prefix) with the credentials that access it.

    The job uses one per role: input (source corpus), output (reports, logs, markdown) and app (application
    bundles and models). The prefix is prepended to every key of the role and always ends with "/" when set.
    """

    bucket: str
    endpoint: str
    access_key: str = field(repr=False)
    secret_key: str = field(repr=False)
    prefix: str = ""

    def __post_init__(self) -> None:
        if not self.bucket:
            raise ValueError("bucket cannot be empty")
        if not self.endpoint:
            raise ValueError("endpoint cannot be empty")
        if not self.endpoint.startswith("http"):
            self.endpoint = f"https://{self.endpoint}"
        self.prefix = self.prefix.strip("/")
        if self.prefix:
            self.prefix += "/"

    @classmethod
    def from_url(cls, url: str, access_key: str, secret_key: str) -> "S3Settings":
        """Settings from https://<endpoint>/<bucket>/<key prefix>, for example
        https://s3.us-east-1.amazonaws.com/my-bucket/corpus/."""
        parts = urlsplit(url.strip())
        bucket, _, prefix = parts.path.lstrip("/").partition("/")
        if parts.scheme not in ("http", "https") or not parts.netloc or not bucket:
            raise ValueError(
                f"invalid S3 URL '{url}': expected https://<endpoint>/<bucket>/<key prefix>"
            )
        return cls(
            bucket=bucket,
            endpoint=f"{parts.scheme}://{parts.netloc}",
            access_key=access_key,
            secret_key=secret_key,
            prefix=prefix,
        )

    def key(self, name: str) -> str:
        """The object key of name under this location's prefix."""
        return f"{self.prefix}{name}"

    def object_url(self, key: str) -> str:
        """Full URL https://<endpoint>/<bucket>/<key> of an object key of this bucket (the key is used as given)."""
        return f"{self.endpoint.rstrip('/')}/{self.bucket}/{key}"

    @property
    def is_ibm_cos(self) -> bool:
        """True for an IBM Cloud Object Storage endpoint (public, private or direct)."""
        host = urlsplit(self.endpoint).hostname or ""
        return host.endswith(".cloud-object-storage.appdomain.cloud")

    @property
    def region(self) -> str:
        if "amazonaws.com" in self.endpoint:
            return "us-east-1"
        if self.is_ibm_cos:
            # s3.<location>.cloud-object-storage..., s3.private.<location>... or s3.direct.<location>...
            labels = (urlsplit(self.endpoint).hostname or "").split(".")
            return labels[labels.index("cloud-object-storage") - 1]
        return "us-south"


def model_slug(model_name: str) -> str:
    return model_name.strip().replace("/", "--")


@dataclass
class BundleSettings:
    """Keys of the vendored artifacts, relative to the key prefix of the app S3 location."""

    app_prefix: str = "apps/"
    vendor_key: str = "bundles/docling-vendor.tgz"
    libs_cpu_key: str = "bundles/libs-cpu.tgz"
    libs_gpu_key: str = "bundles/libs-gpu.tgz"
    torch_gpu_key: str = "bundles/torch-gpu.tgz"
    docling_models_prefix: str = "models/docling/"
    embedding_models_prefix: str = "models/fastembed/"

    def embedding_model_prefix(self, model_name: str) -> str:
        return f"{self.embedding_models_prefix}{model_slug(model_name)}/"
