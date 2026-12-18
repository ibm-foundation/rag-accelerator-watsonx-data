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

import re
from collections import Counter

NAME_TOKEN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9.]*[A-Za-z0-9])?")

_FILE_SUFFIXES: frozenset[str] = frozenset(
    {
        "html",
        "htm",
        "json",
        "yaml",
        "yml",
        "xml",
        "csv",
        "tsv",
        "txt",
        "md",
        "py",
        "js",
        "ts",
        "java",
        "sh",
        "sql",
        "cfg",
        "conf",
        "ini",
        "properties",
        "jar",
        "zip",
        "gz",
        "tar",
        "pdf",
        "png",
        "jpg",
        "jpeg",
        "gif",
        "svg",
        "log",
        "ipynb",
        "whl",
        "exe",
        "bin",
        "pem",
        "crt",
        "cer",
        "key",
        "jks",
        "com",
        "org",
        "net",
        "io",
        "edu",
        "gov",
        "co",
        "uk",
        "de",
        "cloud",
        "ai",
        "dev",
        "app",
    }
)


def canonical_key(token: str) -> str:
    """Normalise a token for case- and dot-insensitive comparison."""
    return token.lower().replace(".", "")


def looks_like_product_name(token: str) -> bool:
    """True for tokens with an inner dot, an inner capital, or letters mixed with digits."""
    if len(token) < 3:
        return False
    has_inner_dot = "." in token
    has_digit_mix = any(c.isdigit() for c in token) and any(c.isalpha() for c in token)
    if token.isupper() and not has_digit_mix:
        return False
    has_inner_capital = any(c.isupper() for c in token[1:])
    return has_inner_dot or has_inner_capital or has_digit_mix


def _is_noise(token: str) -> bool:
    parts = token.split(".")
    if len(parts) > 2 or any(len(part) < 2 for part in parts):
        return True
    if len(parts) == 2 and parts[1].lower() in _FILE_SUFFIXES and parts[0].islower():
        return True
    if len(parts) == 2 and (parts[0].isdigit() or parts[1].isdigit()):
        return True
    return False


def infer_canonical_names(
    texts: list[str],
    min_occurrences: int = 5,
    min_documents: int = 3,
    max_names: int = 100,
) -> dict[str, str]:
    """Infer exact spellings of product and technology names from corpus text.

    Candidate tokens (inner dot, inner capital, or letters mixed with digits) are
    grouped by their case- and dot-insensitive key. A key is kept when it appears
    often enough in enough distinct texts, and maps to its most frequent surface
    form, preferring mixed-case spellings over all-lowercase on ties. File names,
    host names and attribute chains are ignored.

    Returns:
        Mapping of normalised key to canonical spelling, at most max_names entries
        ordered by frequency.
    """
    forms: dict[str, Counter[str]] = {}
    documents: dict[str, int] = {}
    for text in texts:
        seen_keys: set[str] = set()
        for token in NAME_TOKEN.findall(text):
            if not looks_like_product_name(token) or _is_noise(token):
                continue
            key = canonical_key(token)
            forms.setdefault(key, Counter())[token] += 1
            seen_keys.add(key)
        for key in seen_keys:
            documents[key] = documents.get(key, 0) + 1

    ranked = sorted(
        (
            (sum(counter.values()), key)
            for key, counter in forms.items()
            if sum(counter.values()) >= min_occurrences
            and documents.get(key, 0) >= min_documents
        ),
        reverse=True,
    )[:max_names]

    result: dict[str, str] = {}
    for _, key in ranked:
        counter = forms[key]
        best = max(
            counter.items(),
            key=lambda item: (item[1], item[0] != item[0].lower(), item[0]),
        )[0]
        result[key] = best
    return result
