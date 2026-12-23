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

import logging
import re
from typing import Any, cast

from rag_accelerator.spark.common.llm.models import LLMOutput, LLMProtocol
from rag_accelerator.spark.common.llm.prompts import load_template
from rag_accelerator.spark.taxonomy_pipeline.config import (
    DEFAULT_DOMAIN_DESCRIPTION,
    TaxonomyConfig,
)
from rag_accelerator.spark.taxonomy_pipeline.models import TaxonomyNode
from rag_accelerator.spark.taxonomy_pipeline.naming import (
    NAME_TOKEN,
    canonical_key,
    looks_like_product_name,
)

logger = logging.getLogger(__name__)


_LABEL_STOPWORDS: frozenset[str] = frozenset(
    {"and", "the", "of", "for", "to", "in", "with"}
)
_SIBLING_SIMILARITY_THRESHOLD = 0.75
_SIBLING_OVERLAP_THRESHOLD = 0.8
_KNOWN_NAME_RATIO_FACTOR = 0.4
_CODE_TOKEN_MIN_LENGTH = 5
_LEADING_TOKEN = re.compile(r"^[^\s&/\-]+[\s&/\-]*")


class TaxonomyLabeler:
    """Generates LLM-based theme labels for a TaxonomyNode tree bottom-up.

    Leaf nodes are labeled from document excerpts; parent nodes from child labels,
    sizes, keywords and excerpts. Sibling labels are passed along to avoid duplicates.
    Post-processing then repairs exact duplicates, refines each top-level branch with
    hierarchy context (casing, abbreviations, near-duplicate siblings, vague parents)
    and strips prefixes children repeat from their parent.
    """

    def __init__(
        self,
        llm: LLMProtocol,
        domain_description: str | None = None,
    ) -> None:
        self._llm = llm
        self._leaf_system_template = load_template("taxonomy_leaf_label")
        self._parent_system_template = load_template("taxonomy_parent_label")
        self._domain_description = domain_description or DEFAULT_DOMAIN_DESCRIPTION
        self._corpus_names: dict[str, str] = {}
        defaults = TaxonomyConfig()
        self._max_label_words = defaults.max_label_words
        self._generic_words = {w.lower() for w in defaults.generic_label_words}
        self._ubiquitous_prefix_ratio = defaults.ubiquitous_prefix_ratio
        self._max_code_tokens = defaults.max_label_code_tokens

    @staticmethod
    def _is_code_token(word: str) -> bool:
        letters = word.replace(".", "")
        return (
            len(letters) >= _CODE_TOKEN_MIN_LENGTH
            and letters.isalpha()
            and letters.isupper()
        )

    def _label_problems(self, label: str) -> list[str]:
        """Return human-readable reasons why a label violates the labeling rules."""
        problems: list[str] = []
        word_count = len(label.split())
        if word_count > self._max_label_words:
            problems.append(
                f"it has {word_count} words (maximum {self._max_label_words})"
            )
        if word_count < 2:
            problems.append("it is a single word (use 2 or more words)")
        if "_" in label:
            problems.append("it contains a code identifier instead of a topic name")
        tokens = self._title_tokens(label)
        known = set(self._canonical_map())
        specific = {t for t in tokens if t not in known}
        if tokens and all(t in self._generic_words for t in specific):
            problems.append("it only uses generic words and names no specific topic")
        code_tokens = [
            w for w in re.split(r"[\s\-/&]+", label) if self._is_code_token(w)
        ]
        if len(code_tokens) > self._max_code_tokens:
            problems.append(
                "it lists data types or parameter names "
                f"({', '.join(code_tokens)}) instead of naming the topic"
            )
        return problems

    @staticmethod
    def _clean_label(raw: str) -> str:
        label = LLMOutput.from_raw(raw).answer.strip().replace('"', "").rstrip(".")
        return re.sub(r"<\|[\s\S]*?\|>", "", label).strip(" \t-•*:")

    @staticmethod
    def _is_placeholder(label: str) -> bool:
        return (
            not label
            or len(label) <= 2
            or "Unknown" in label
            or "Layer" in label
            or "Cluster" in label
            or "unlabelled" in label.lower()
        )

    @staticmethod
    def _keyword_title(keywords: list[str], count: int = 3) -> str:
        return " ".join(k.title() for k in keywords[:count])

    async def _request_label(self, messages: list[dict[str, str]]) -> str:
        response = await self._llm.chat(messages=messages)
        if "choices" in response and len(response["choices"]) > 0:
            return self._clean_label(response["choices"][0]["message"]["content"])
        return ""

    def _canonical_map(self) -> dict[str, str]:
        """Map normalised token -> exact spelling.

        Sources: names inferred from the corpus text (preferred) and tokens in the
        domain description that look like product names (inner dot, inner capital
        or letters mixed with digits).
        """
        mapping: dict[str, str] = {}
        for token in NAME_TOKEN.findall(self._domain_description):
            if looks_like_product_name(token):
                mapping[canonical_key(token)] = token
        mapping.update(self._corpus_names)
        return mapping

    def _apply_canonical_terms(self, root: TaxonomyNode) -> None:
        """Rewrite whole-token matches of known names to their canonical spelling."""
        mapping = self._canonical_map()
        if not mapping:
            return

        def replace(match: re.Match[str]) -> str:
            return mapping.get(canonical_key(match.group(0)), match.group(0))

        for node in self._collect_nodes(root):
            fixed = NAME_TOKEN.sub(replace, node.theme_title)
            if fixed != node.theme_title:
                logger.debug("Canonical: '%s' -> '%s'", node.theme_title, fixed)
                node.theme_title = fixed

    @property
    def domain_description(self) -> str:
        return self._domain_description

    async def infer_domain_description(
        self,
        root: TaxonomyNode,
        canonical_names: dict[str, str] | None = None,
        excerpt_chars: int = 200,
    ) -> str:
        """Infer a one-sentence corpus description from the unlabeled top-level nodes.

        Makes one LLM call (plus one retry on an invalid answer), stores the result
        as the description used in all later prompts and returns it. On failure the
        current description is kept and returned.
        """
        blocks = []
        for node in sorted(root.children, key=lambda n: n.size, reverse=True)[:8]:
            excerpts = " | ".join(
                t.strip()[:excerpt_chars] for t in node.sample_texts[:2] if t.strip()
            )
            blocks.append(
                f"- {node.size} chunks | keywords: {self._keywords_str(node)}"
                f" | excerpts: {excerpts or '—'}"
            )
        names = ", ".join(list((canonical_names or {}).values())[:15]) or "none"
        messages = [
            {
                "role": "system",
                "content": load_template("taxonomy_domain_description"),
            },
            {
                "role": "user",
                "content": (
                    "--- MAIN TOPIC CLUSTERS ---\n"
                    + "\n".join(blocks)
                    + f"\n\n--- NAMES FOUND IN THE TEXT ---\n{names}\n\n"
                    "--- INSTRUCTION ---\nWrite the one-sentence corpus description. "
                    "Return ONLY the sentence."
                ),
            },
        ]
        try:
            text = await self._request_label(messages)
            if not self._valid_description(text):
                retry = messages + [
                    {"role": "assistant", "content": text},
                    {
                        "role": "user",
                        "content": (
                            "That was rejected. Reply with ONLY one sentence of 8 to "
                            "40 words describing what the corpus covers."
                        ),
                    },
                ]
                text = await self._request_label(retry)
            if self._valid_description(text):
                self._domain_description = text
                logger.info("Inferred domain description: %s", text)
            else:
                logger.warning("Could not infer a valid domain description")
        except Exception as exc:
            logger.warning("Domain description inference failed: %s", exc)
        return self._domain_description

    @staticmethod
    def _valid_description(text: str) -> bool:
        return bool(text) and "\n" not in text and 8 <= len(text.split()) <= 40

    def _leaf_system(self) -> str:
        return self._leaf_system_template.replace(
            "{domain_description}", self._domain_description
        )

    def _parent_system(self) -> str:
        return self._parent_system_template.replace(
            "{domain_description}", self._domain_description
        )

    async def label(
        self,
        root: TaxonomyNode,
        config: TaxonomyConfig,
        canonical_names: dict[str, str] | None = None,
    ) -> TaxonomyNode:
        """Label every node of the tree in place.

        Args:
            root: Unlabeled taxonomy tree.
            config: Taxonomy configuration.
            canonical_names: Optional map of normalised key to exact spelling of
                product names inferred from the corpus.
        """
        if not config.use_genai_labels:
            self._apply_numeric_labels(root)
            return root

        if config.domain_description:
            self._domain_description = config.domain_description
        self._corpus_names = dict(canonical_names or {})
        self._max_label_words = config.max_label_words
        self._generic_words = {w.lower() for w in config.generic_label_words}
        self._max_code_tokens = config.max_label_code_tokens
        self._ubiquitous_prefix_ratio = config.ubiquitous_prefix_ratio
        await self._label_node(root, config)
        await self._postprocess(root)
        return root

    @staticmethod
    def _collect_nodes(root: TaxonomyNode) -> list[TaxonomyNode]:
        """Return root and every descendant in depth-first pre-order."""
        result: list[TaxonomyNode] = []
        stack = [root]
        while stack:
            node = stack.pop()
            result.append(node)
            stack.extend(reversed(node.children))
        return result

    @staticmethod
    def _gather_sample_texts(root: TaxonomyNode, max_texts: int = 60) -> list[str]:
        """Collect up to max_texts sample texts from across the tree."""
        texts: list[str] = []
        stack = [root]
        while stack and len(texts) < max_texts:
            node = stack.pop()
            for t in (node.sample_texts or [])[:3]:
                if t and t.strip():
                    texts.append(t.strip())
                    if len(texts) >= max_texts:
                        break
            stack.extend(node.children)
        return texts

    @staticmethod
    def _keywords_str(node: TaxonomyNode, limit: int = 5) -> str:
        """Keywords with the share of the node's documents containing them, if known."""
        if not node.keywords:
            return "—"
        coverage = node.keyword_coverage
        return ", ".join(
            f"{k} ({coverage[k]:.0%})" if k in coverage else k
            for k in node.keywords[:limit]
        )

    @staticmethod
    def _excerpts_str(node: TaxonomyNode, max_chars: int = 300) -> str:
        texts = node.sample_texts or []
        combined = " | ".join(t.strip() for t in texts[:3] if t.strip())
        return combined[:max_chars] if combined else "—"

    @classmethod
    def _children_detail(
        cls, children: list[TaxonomyNode], excerpt_chars: int = 120
    ) -> str:
        """One line per usable child: label, size, keywords and a short excerpt."""
        lines: list[str] = []
        for child in sorted(children, key=lambda c: c.size, reverse=True):
            title = child.theme_title
            if not title or "Unknown" in title or "unlabelled" in title.lower():
                continue
            excerpt = cls._excerpts_str(child, max_chars=excerpt_chars)
            lines.append(
                f"- {title} ({child.size} chunks) | keywords: "
                f"{cls._keywords_str(child)} | excerpt: {excerpt}"
            )
        return "\n".join(lines)

    @classmethod
    def _descendant_leaves_detail(cls, node: TaxonomyNode, limit: int = 8) -> str:
        """Largest labeled leaves below the node's direct children, one per line.

        Gives a parent the concrete topics beneath its children so its heading stays
        grounded. Returns an empty string when all children are leaves.
        """
        leaves: list[TaxonomyNode] = []
        stack = [c for child in node.children for c in child.children]
        while stack:
            current = stack.pop()
            if current.children:
                stack.extend(current.children)
            elif current.theme_title and "Unknown" not in current.theme_title:
                leaves.append(current)
        leaves.sort(key=lambda n: n.size, reverse=True)
        return "\n".join(f"- {n.theme_title} ({n.size} chunks)" for n in leaves[:limit])

    def _repair_system(self) -> str:
        return (
            f"You are a precise taxonomy label editor working on: {self._domain_description}. "
            "Return ONLY the requested label string(s). No explanations, no markdown, no quotes."
        )

    async def _llm_unique_labels(
        self, shared_title: str, nodes: list[TaxonomyNode]
    ) -> list[str]:
        """Return a distinct label for each node in a duplicate or near-duplicate group.

        Falls back to each node's current label on parse failure or LLM error.
        """
        lines = "\n".join(
            f"{i + 1}. keywords: [{self._keywords_str(n)}]  excerpts: {self._excerpts_str(n)}"
            for i, n in enumerate(nodes)
        )
        messages = [
            {"role": "system", "content": self._repair_system()},
            {
                "role": "user",
                "content": (
                    f"The following {len(nodes)} taxonomy nodes have the same or near-identical "
                    f'labels (e.g. "{shared_title}"), but they cover different content.\n\n'
                    f"{lines}\n\n"
                    f"Write a unique, specific label (2-6 words) for each node that "
                    f"distinguishes it from the others. Ground each label in the node's "
                    f"keywords and excerpts. Return exactly {len(nodes)} labels, one per "
                    f"line, numbered 1. 2. 3. etc."
                ),
            },
        ]
        try:
            response = await self._llm.chat(messages=messages)
            raw = response["choices"][0]["message"]["content"]
            raw = LLMOutput.from_raw(raw).answer
            parsed: list[str] = []
            for line in raw.strip().splitlines():
                line = re.sub(r"^\d+\.\s*", "", line).strip().strip('"').strip(".")
                if line:
                    parsed.append(line)
            if len(parsed) == len(nodes):
                return [
                    label if not self._label_problems(label) else node.theme_title
                    for label, node in zip(parsed, nodes)
                ]
        except Exception as exc:
            logger.warning("LLM dedup call failed for '%s': %s", shared_title, exc)
        return [n.theme_title for n in nodes]

    @staticmethod
    def _title_tokens(title: str) -> frozenset[str]:
        """Lowercase alphanumeric tokens of a label, without generic stopwords."""
        tokens = re.findall(r"[a-z0-9]+", title.lower().replace(".", ""))
        return frozenset(t for t in tokens if t not in _LABEL_STOPWORDS)

    @classmethod
    def _normalize_key(cls, title: str) -> str:
        """Compact comparison key: ignores case, spacing, punctuation and word order."""
        return "".join(sorted(cls._title_tokens(title)))

    @classmethod
    def _similar(cls, a: str, b: str) -> bool:
        """True when two labels share nearly the same token set.

        Uses Jaccard similarity, plus an overlap coefficient for labels of at least
        three tokens so one that is nearly a subset of the other still matches.
        """
        ta, tb = cls._title_tokens(a), cls._title_tokens(b)
        if not ta or not tb:
            return False
        common = len(ta & tb)
        if common / len(ta | tb) >= _SIBLING_SIMILARITY_THRESHOLD:
            return True
        smaller = min(len(ta), len(tb))
        return smaller >= 3 and common / smaller >= _SIBLING_OVERLAP_THRESHOLD

    @classmethod
    def _group_duplicates(cls, root: TaxonomyNode) -> list[list[TaxonomyNode]]:
        """Group nodes with equivalent labels anywhere in the tree, or near-identical
        labels among siblings. Returns only groups with at least two nodes."""
        nodes = cls._collect_nodes(root)
        index = {id(n): i for i, n in enumerate(nodes)}
        parent = list(range(len(nodes)))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(i: int, j: int) -> None:
            parent[find(i)] = find(j)

        first_by_key: dict[str, int] = {}
        for i, node in enumerate(nodes):
            key = cls._normalize_key(node.theme_title)
            if not key:
                continue
            if key in first_by_key:
                union(i, first_by_key[key])
            else:
                first_by_key[key] = i

        for node in nodes:
            siblings = node.children
            for a in range(len(siblings)):
                for b in range(a + 1, len(siblings)):
                    if cls._similar(siblings[a].theme_title, siblings[b].theme_title):
                        union(index[id(siblings[a])], index[id(siblings[b])])

        groups: dict[int, list[TaxonomyNode]] = {}
        for i, node in enumerate(nodes):
            groups.setdefault(find(i), []).append(node)
        return [g for g in groups.values() if len(g) > 1]

    _OUTLINE_LINE = re.compile(r"^\s*\[([^\]]+)\]\s*(.+?)\s*$")

    @staticmethod
    def _preorder_with_depth(
        node: TaxonomyNode, depth: int = 0
    ) -> list[tuple[TaxonomyNode, int]]:
        entries = [(node, depth)]
        for child in node.children:
            entries.extend(TaxonomyLabeler._preorder_with_depth(child, depth + 1))
        return entries

    async def _llm_refine_outline(
        self,
        entries: list[tuple[TaxonomyNode, int]],
        editable_ids: set[str],
        context_titles: list[str] | None = None,
    ) -> None:
        """Refine labels of the editable nodes in an indented outline with one LLM call.

        The model sees the hierarchy (labels, sizes, keywords) so it can fix casing,
        expand abbreviations, drop prefixes repeated from ancestors, separate
        near-duplicate siblings and rename vague parents. Falls back to the original
        labels if the response ids do not match exactly or the call fails.
        """
        expected = [n.node_id for n, _ in entries if n.node_id in editable_ids]
        if not expected:
            return
        outline = "\n".join(
            f"{'  ' * depth}[{n.node_id}] {n.theme_title} | {n.size} chunks"
            f" | keywords: {self._keywords_str(n)}"
            for n, depth in entries
        )
        other = ", ".join(context_titles) if context_titles else "none"
        messages = [
            {
                "role": "system",
                "content": (
                    f"You are a taxonomy label editor working on: {self._domain_description}. "
                    "Return ONLY the corrected label lines. No explanations, no markdown."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Below is part of a taxonomy tree. Indentation shows hierarchy.\n\n"
                    f"{outline}\n\n"
                    f"Other top-level branches (context only): {other}\n\n"
                    f"Improve the labels of these node ids only: {', '.join(expected)}.\n"
                    "1. Fix capitalisation of technical terms and product names to their "
                    "canonical form (e.g. 'api' -> 'API'). Expand abbreviations only when "
                    "they can be resolved confidently from other labels, keywords or the "
                    "domain description.\n"
                    "2. Remove words that a child label merely repeats from its parent "
                    "label, as long as the remainder is still a clear 2-6 word label.\n"
                    "3. If sibling labels are near-duplicates, rewrite them so each one "
                    "names what is distinct about it, using its keywords.\n"
                    "4. If a parent label is vague (generic words such as Management, "
                    "Services, Operations, Documentation), rename it to a heading that "
                    "names what its children share.\n"
                    "5. Otherwise keep the label unchanged. Never add, remove or reorder nodes.\n\n"
                    "Return exactly one line per node id, in the form: [id] label"
                ),
            },
        ]
        try:
            response = await self._llm.chat(messages=messages)
            raw = LLMOutput.from_raw(
                response["choices"][0]["message"]["content"]
            ).answer
        except Exception as exc:
            logger.warning("LLM refinement pass failed: %s", exc)
            return

        parsed: dict[str, str] = {}
        for line in raw.strip().splitlines():
            match = self._OUTLINE_LINE.match(line)
            if match:
                parsed[match.group(1).strip()] = (
                    match.group(2).strip().strip('"').rstrip(".")
                )

        if set(parsed) != set(expected):
            logger.warning(
                "Refinement returned ids %s, expected %s — skipping",
                sorted(parsed),
                sorted(expected),
            )
            return
        by_id = {n.node_id: n for n, _ in entries}
        for node_id in expected:
            new_label = parsed[node_id]
            if len(new_label) > 2 and new_label != by_id[node_id].theme_title:
                problems = self._label_problems(new_label)
                if problems:
                    logger.debug(
                        "Refine: %s keeps '%s'; rejected '%s' (%s)",
                        node_id,
                        by_id[node_id].theme_title,
                        new_label,
                        "; ".join(problems),
                    )
                    continue
                logger.debug(
                    "Refine: %s '%s' -> '%s'",
                    node_id,
                    by_id[node_id].theme_title,
                    new_label,
                )
                by_id[node_id].theme_title = new_label

    async def _refine_labels(self, root: TaxonomyNode) -> None:
        """Refine each top-level branch with hierarchy context, then the root label."""
        branch_titles = [c.theme_title for c in root.children]
        for branch in root.children:
            entries = self._preorder_with_depth(branch)
            ids = {n.node_id for n, _ in entries}
            others = [t for t in branch_titles if t != branch.theme_title]
            await self._llm_refine_outline(entries, ids, others)

        root_entries = [(root, 0)] + [(c, 1) for c in root.children]
        await self._llm_refine_outline(root_entries, {root.node_id})

    @staticmethod
    def _label_tokens(title: str) -> list[str]:
        return [w.lower() for w in re.split(r"[\s&/\-]+", title) if w.strip()]

    @classmethod
    def _is_dangling(cls, title: str) -> bool:
        """True when a label starts or ends with a connector word (e.g. 'with X Y')."""
        tokens = cls._label_tokens(title)
        return bool(tokens) and (
            tokens[0] in _LABEL_STOPWORDS or tokens[-1] in _LABEL_STOPWORDS
        )

    @classmethod
    def _strip_parent_prefix(cls, parent_title: str, child_title: str) -> str:
        """Remove the leading tokens a child shares with its parent label.

        Only strips when at least two tokens remain and the remainder does not start
        or end with a connector word. Returns the child unchanged otherwise.
        """
        parent_tokens = cls._label_tokens(parent_title)
        child_tokens = cls._label_tokens(child_title)
        shared = 0
        for pt, ct in zip(parent_tokens, child_tokens):
            if pt != ct:
                break
            shared += 1
        if shared == 0 or len(child_tokens) - shared < 2:
            return child_title
        stripped = child_title
        for _ in range(shared):
            stripped = _LEADING_TOKEN.sub("", stripped, count=1)
        stripped = stripped.strip(" &/-")
        if not stripped or cls._is_dangling(stripped):
            return child_title
        return stripped

    @classmethod
    def _strip_ubiquitous_prefix(
        cls,
        root: TaxonomyNode,
        ratio: float,
        known_names: frozenset[str] = frozenset(),
    ) -> None:
        """Strip a leading word that starts at least `ratio` of all non-root labels.

        Typically a product name repeated on many nodes. Words in known_names
        (normalised canonical product names) need only a fraction of that ratio.
        A label keeps its word when fewer than two words would remain or the
        remainder would start or end with a connector. The root label is never changed.
        """
        if ratio >= 1.0:
            return
        nodes = [n for n in cls._collect_nodes(root) if n is not root and n.theme_title]
        if len(nodes) < 4:
            return
        counts: dict[str, int] = {}
        for node in nodes:
            first = cls._label_tokens(node.theme_title)[:1]
            if first:
                key = first[0].replace(".", "")
                counts[key] = counts.get(key, 0) + 1
        common = {
            k
            for k, c in counts.items()
            if c >= 2
            and c / len(nodes)
            >= (ratio * _KNOWN_NAME_RATIO_FACTOR if k in known_names else ratio)
        }
        if not common:
            return
        for node in nodes:
            tokens = cls._label_tokens(node.theme_title)
            if tokens and tokens[0].replace(".", "") in common and len(tokens) >= 3:
                stripped = _LEADING_TOKEN.sub("", node.theme_title, count=1).strip(
                    " &/-"
                )
                if stripped and not cls._is_dangling(stripped):
                    logger.debug(
                        "Ubiquitous prefix: '%s' -> '%s'", node.theme_title, stripped
                    )
                    node.theme_title = stripped

    @classmethod
    def _strip_shared_prefixes(cls, root: TaxonomyNode) -> None:
        """Strip parent-repeated prefixes top-down, comparing to the parent's original label."""
        originals = {n.node_id: n.theme_title for n in cls._collect_nodes(root)}
        stack = [root]
        while stack:
            parent = stack.pop()
            for child in parent.children:
                child.theme_title = cls._strip_parent_prefix(
                    originals[parent.node_id], child.theme_title
                )
                stack.append(child)

    async def _postprocess(self, root: TaxonomyNode) -> None:
        """Repair duplicate / near-duplicate labels, then refine and strip prefixes."""
        for dupes in self._group_duplicates(root):
            shared_title = dupes[0].theme_title
            logger.debug("Deduplicating %d nodes near '%s'", len(dupes), shared_title)
            new_labels = await self._llm_unique_labels(shared_title, dupes)
            for node, new_label in zip(dupes, new_labels):
                if new_label.strip() and new_label != node.theme_title:
                    node.theme_title = new_label
                    logger.debug(
                        "Deduplicated %s → '%s'", node.node_id, node.theme_title
                    )

        await self._refine_labels(root)
        self._strip_ubiquitous_prefix(
            root, self._ubiquitous_prefix_ratio, frozenset(self._canonical_map())
        )
        self._strip_shared_prefixes(root)
        self._apply_canonical_terms(root)

    @staticmethod
    def _apply_numeric_labels(
        node: TaxonomyNode, _counter: list[int] | None = None
    ) -> None:
        if _counter is None:
            _counter = [0]
        if node.level > 0:
            node.theme_title = f"Topic #{_counter[0]}"
            _counter[0] += 1
        for child in node.children:
            TaxonomyLabeler._apply_numeric_labels(child, _counter)

    async def _label_node(
        self,
        node: TaxonomyNode,
        config: TaxonomyConfig,
        sibling_titles: list[str] | None = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        if sibling_titles is None:
            sibling_titles = []

        child_titles: list[str] = []
        child_keywords_pool: list[dict[str, Any]] = []

        if node.children:
            active_child_titles: list[str] = []
            for child in sorted(node.children, key=lambda x: x.size, reverse=True):
                title, child_kws = await self._label_node(
                    child, config, active_child_titles
                )
                if (
                    title
                    and "Unknown" not in title
                    and "Layer" not in title
                    and "Cluster" not in title
                    and "unlabelled" not in title.lower()
                ):
                    child_titles.append(title)
                    active_child_titles.append(title)
                child_keywords_pool.extend(child_kws)

        local_keywords: list[str] = node.keywords or []
        local_kws_structured: list[dict[str, str | float]] = [
            {"word": word, "score": float(len(local_keywords) - idx)}
            for idx, word in enumerate(local_keywords)
        ]

        text_source = node.sample_texts if node.sample_texts else node.sample_doc_ids
        document_payload = "\n\n".join(
            f"• {excerpt[: config.label_excerpt_chars]}"
            for excerpt in text_source[: config.label_sample_size]
        )

        clean_siblings = [s for s in sibling_titles if s and "Unknown" not in s]

        node.theme_title = (
            local_keywords[0].title() if local_keywords else f"Node {node.node_id}"
        )
        fallback_keywords: list[str] = local_keywords

        if not child_titles:
            messages = [
                {"role": "system", "content": self._leaf_system()},
                {
                    "role": "user",
                    "content": (
                        f"Domain: {self._domain_description}\n\n"
                        f"--- SIBLING LABELS (already assigned to other clusters at this level) ---\n"
                        f"{', '.join(clean_siblings) if clean_siblings else 'none'}\n\n"
                        f"--- CLUSTER KEYWORDS ---\n"
                        f"{self._keywords_str(node, limit=len(local_keywords))} "
                        "(percent = share of this cluster's documents containing the term)\n\n"
                        f"--- REPRESENTATIVE CLUSTER EXCERPTS ---\n"
                        f"{document_payload}\n\n"
                        f"--- INSTRUCTION ---\n"
                        "Generate a short, specific title (2-6 words) for this document cluster. "
                        "The title must describe what the majority of the excerpts are about; "
                        "ignore keywords with low percentages and details found in only a few excerpts.\n"
                        "Return ONLY the title string. No quotes, no markdown, no explanations."
                    ),
                },
            ]
        else:
            keyword_scores: dict[str, float] = {}
            for kw in local_kws_structured:
                word = cast(str, kw["word"])
                keyword_scores[word] = keyword_scores.get(word, 0.0) + cast(
                    float, kw["score"]
                )
            for kw in child_keywords_pool:
                word = cast(str, kw["word"])
                keyword_scores[word] = keyword_scores.get(word, 0.0) + cast(
                    float, kw["score"]
                )

            top_keywords = [
                w for w, _ in sorted(keyword_scores.items(), key=lambda x: -x[1])[:10]
            ]
            fallback_keywords = top_keywords
            children_detail = self._children_detail(node.children) or ", ".join(
                k.title() for k in top_keywords[:3]
            )
            leaves_detail = self._descendant_leaves_detail(node)
            leaves_section = (
                f"--- LARGEST SUBTOPICS BENEATH THE CHILDREN ---\n{leaves_detail}\n\n"
                if leaves_detail
                else ""
            )

            messages = [
                {"role": "system", "content": self._parent_system()},
                {
                    "role": "user",
                    "content": (
                        f"Domain: {self._domain_description}\n\n"
                        f"--- CHILD TOPICS TO GROUP (label, size, keywords, excerpt) ---\n"
                        f"{children_detail}\n\n"
                        f"{leaves_section}"
                        f"--- AGGREGATED KEYWORDS ---\n"
                        f"{', '.join(top_keywords)}\n\n"
                        f"--- SIBLING LABELS (already assigned at this level) ---\n"
                        f"{', '.join(clean_siblings) if clean_siblings else 'none'}\n\n"
                        f"--- INSTRUCTION ---\n"
                        "Generate a short parent category heading (2-6 words) that covers ALL child topics.\n"
                        "Your label must NOT be a subset of any single child label.\n"
                        "Return ONLY the heading string. No quotes, no markdown, no explanations."
                    ),
                },
            ]

        try:
            label = await self._request_label(messages)
            problems = (
                [] if self._is_placeholder(label) else self._label_problems(label)
            )
            if problems:
                logger.debug(
                    "Label '%s' for %s rejected: %s",
                    label,
                    node.node_id,
                    "; ".join(problems),
                )
                retry_messages = messages + [
                    {"role": "assistant", "content": label},
                    {
                        "role": "user",
                        "content": (
                            f"Your answer '{label}' was rejected because "
                            f"{'; '.join(problems)}. Reply again with ONLY a corrected "
                            "label of 2-6 words that names the specific topic."
                        ),
                    },
                ]
                retry = await self._request_label(retry_messages)
                if (
                    retry
                    and not self._is_placeholder(retry)
                    and not self._label_problems(retry)
                ):
                    label = retry
                else:
                    label = self._keyword_title(fallback_keywords) or label

            if not self._is_placeholder(label):
                node.theme_title = label

        except Exception as exc:
            logger.warning("Label generation failed for node %s: %s", node.node_id, exc)

        combined_kws_out = local_kws_structured + child_keywords_pool
        return node.theme_title, combined_kws_out
