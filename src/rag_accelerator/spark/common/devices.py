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

"""Device flags of an ingestion run: one resolver for the submit command and the driver."""

from typing import Literal

Device = Literal["cpu", "cuda"]


def resolve_devices(
    device: Device | None,
    convert_device: Device | None,
    embedding_device: Device | None,
    stage: str = "all",
) -> tuple[Device, Device, list[str]]:
    """(convert device, embedding device, warnings) from the three optional flags.

    device sets both steps and wins over the specific flags, which then only produce a warning. Without device,
    each step uses its own flag and a missing flag means cpu. A specific flag equal to device still warns.
    """
    warnings = []
    if device is not None:
        ignored = [
            flag
            for flag, value in (
                ("--convert-device", convert_device),
                ("--embedding-device", embedding_device),
            )
            if value is not None
        ]
        if ignored:
            verb = "are" if len(ignored) > 1 else "is"
            warnings.append(
                f"warning: --device {device} sets both steps, so {' and '.join(ignored)} "
                f"{verb} ignored. To put the steps on different devices, omit --device and pass both "
                "--convert-device and --embedding-device"
            )
        convert, embedding = device, device
    else:
        convert, embedding = convert_device or "cpu", embedding_device or "cpu"
        if stage == "convert" and embedding == "cuda":
            warnings.append(
                "warning: --embedding-device cuda is ignored with --stage convert, which has no embedding"
            )
    return convert, embedding, warnings


def needs_cuda(
    stage: str, from_markdown: bool, convert_device: Device, embedding_device: Device
) -> bool:
    """True when a step that runs in this run uses cuda: embedding runs in stage all, conversion unless from_markdown."""
    embeds = stage == "all" and embedding_device == "cuda"
    converts = not from_markdown and convert_device == "cuda"
    return embeds or converts
