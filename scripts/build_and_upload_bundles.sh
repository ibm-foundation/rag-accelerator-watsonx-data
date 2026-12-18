#!/usr/bin/env bash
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

set -euo pipefail

# Determine repository root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

ENV_FILE="${1:-.env}"
EMBEDDING_MODEL="${2:-intfloat/multilingual-e5-large}"

if [ -f "${ENV_FILE}" ]; then
    ENV_OPT="--env-file ${ENV_FILE}"
    echo "Using environment file: ${ENV_FILE}"
else
    ENV_OPT=""
    echo "No env file found at '${ENV_FILE}', using current shell environment."
fi

echo "=== 1. Building and uploading CPU dependencies & tiktoken cache ==="
uv run ${ENV_OPT} python scripts/bundles.py libs --device cpu --upload

echo "=== 2. Building and uploading GPU dependencies ==="
uv run ${ENV_OPT} python scripts/bundles.py libs --device gpu --upload

echo "=== 3. Building and uploading Docling vendor package ==="
uv run ${ENV_OPT} python scripts/bundles.py docling-vendor --upload

echo "=== 4. Building and uploading CUDA torch ==="
uv run ${ENV_OPT} python scripts/bundles.py torch-gpu --upload

echo "=== 5. Downloading and uploading Docling layout, tableformer, and OCR models ==="
uv run ${ENV_OPT} python scripts/bundles.py docling-models --upload

echo "=== 6. Downloading and uploading FastEmbed model cache (${EMBEDDING_MODEL}) ==="
uv run ${ENV_OPT} python scripts/bundles.py embedding-model --model "${EMBEDDING_MODEL}" --upload

echo "=== All bundles successfully built and uploaded! ==="
