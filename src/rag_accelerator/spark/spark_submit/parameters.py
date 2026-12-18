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

import json
from collections.abc import Mapping, Sequence

from .package import PACKAGE_ZIP_NAME
from .payload import (
    RunOptions,
    TaxonomyOptions,
    application_uri,
    build_payload,
    build_taxonomy_payload,
    job_arguments,
    package_uri,
    redact,
    taxonomy_arguments,
)
from .settings import ClusterSettings


def format_conf_txt(conf: Mapping[str, str]) -> str:
    """Format Spark configuration as key=value lines, skipping empty values."""
    return "\n".join(f"{k}={v}" for k, v in conf.items() if v != "")


def format_arguments_txt(arguments: Sequence[str]) -> str:
    """Format driver arguments as key: value text lines."""
    lines: list[str] = []
    i = 0
    total = len(arguments)
    while i < total:
        arg = arguments[i]
        if arg.startswith("--"):
            if i + 1 < total and not arguments[i + 1].startswith("--"):
                lines.append(f"{arg}: {arguments[i + 1]}")
                i += 2
            else:
                lines.append(f"{arg}: true")
                i += 1
        else:
            lines.append(arg)
            i += 1
    return "\n".join(lines)


def format_parameters(
    settings: ClusterSettings,
    options: RunOptions | TaxonomyOptions,
    show_secrets: bool = False,
) -> str:
    """Format application URIs, arguments in TXT, Spark configuration in TXT, and the Spark payload in JSON for manual submission."""
    pkg_uri = package_uri(settings, PACKAGE_ZIP_NAME)
    if isinstance(options, TaxonomyOptions):
        app_uri = application_uri(settings, "taxonomy_pipeline_app.py")
        args_list = taxonomy_arguments(settings, options)
        payload = build_taxonomy_payload(settings, options, pkg_uri)
    else:
        app_uri = application_uri(settings, "ingestion_pipeline_app.py")
        args_list = job_arguments(settings, options)
        payload = build_payload(settings, options, pkg_uri)

    display_payload = payload if show_secrets else redact(payload)
    args_txt = format_arguments_txt(args_list)
    conf_txt = format_conf_txt(display_payload["application_details"]["conf"])
    payload_json = json.dumps(display_payload, indent=2)

    sections = [
        "================================================================================",
        "Application Entrypoint",
        "================================================================================",
        app_uri,
        "",
        "================================================================================",
        "Application Package URI",
        "================================================================================",
        pkg_uri,
        "",
        "================================================================================",
        "Application Arguments (TXT key: value)",
        "================================================================================",
        args_txt,
        "",
        "================================================================================",
        "Spark Configuration (TXT key=value)",
        "================================================================================",
        conf_txt,
        "",
        "================================================================================",
        "Spark Payload (JSON)",
        "================================================================================",
        payload_json,
    ]
    return "\n".join(sections)
