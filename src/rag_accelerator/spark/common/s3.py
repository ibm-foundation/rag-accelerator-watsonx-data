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

from typing import Any

from .access import S3Settings


def make_s3_client(settings: S3Settings, pool_size: int = 10) -> Any:
    """boto3 S3 client for the configured endpoint, with retries and a connection pool of pool_size.

    IBM COS uses path-style addressing, so bucket names that contain dots keep working over TLS.
    """
    import boto3
    from botocore.config import Config

    kwargs: dict[str, Any] = {}
    if settings.is_ibm_cos:
        kwargs["s3"] = {"addressing_style": "path"}
    return boto3.client(
        "s3",
        endpoint_url=settings.endpoint,
        aws_access_key_id=settings.access_key,
        aws_secret_access_key=settings.secret_key,
        region_name=settings.region,
        config=Config(
            retries={"max_attempts": 5}, max_pool_connections=pool_size, **kwargs
        ),
    )
