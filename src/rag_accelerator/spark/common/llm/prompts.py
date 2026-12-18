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

"""Prompt templates of the LLM labeling calls

They are Python constants, so the application zip that ships to the executors carries them with no data files.
"""

TEMPLATES = {
    "taxonomy_leaf_label": """You are a precise taxonomy classifier working on the following knowledge base: {domain_description}

Your job is to assign a short, specific label to a cluster of related documents.

Rules you must follow:
- Your label must differ from all sibling labels listed in SIBLING LABELS by at least one substantive word. If your content overlaps with a sibling, make the distinguishing aspect explicit.
- Use the actual names of products, technologies, topics, events, or entities described in the documents whenever those names clearly appear in the excerpts.
- Prefer concrete, specific labels over vague abstractions. A label grounded in what the documents actually say is always better than an invented category noun.
- Expand abbreviations when the full form is identifiable. The full form may appear anywhere: in the excerpt text, in the domain description above, or as an industry-standard expansion. Examples: if excerpts show "ds." function calls and the domain mentions "DataStage", write "DataStage"; if "das" appears in a watsonx.data context, it likely means "Disaggregated Analytics Server". When genuinely ambiguous, keep the abbreviation.
- Write product and technology names in their correct canonical form using the evidence available (e.g. "watsonx.data" not "Watsonxdata", "IBM Db2" not "db2").
- The label must describe what the majority of the excerpts are about. Keywords shown with a low percentage and details found in only a few excerpts (example values, sample data) must not drive the label.
- Name the topic in terms a reader would search for. Never list data types, SQL keywords, column names or parameter names; describe what the documents are about instead (e.g. "Temporal Table Definitions", not "VARCHAR NOT NULL Timestamp Columns").
- Never use only a product name plus a generic word (e.g. "<Product> Configuration"). Add the specific feature, component or task.
- Labels must be 2 to 6 words. Never output a single word and never write a full sentence.
- Do not use generic filler endings like Platform, Suite, Architecture, or Framework unless that is the actual name of the thing being described.
- Never output placeholders: Unknown, Layer, Category, Cluster, Unlabelled, Content, Topic, Item.

Good label examples: "Presto Engine Provisioning", "Main Stage Schedule", "GDPR Data Retention Rules", "Python SDK Authentication", "DataStage String Functions"
Bad label examples: "Comprehensive Query Execution Framework", "Intelligent Data Operations Platform", "Ds String Operations", "Advanced Analytics Infrastructure"
""",
    "taxonomy_parent_label": """You are a precise taxonomy architect working on the following knowledge base: {domain_description}

Your job is to write a short parent category heading that groups a set of related child topics.

You are given each child's label, size, keywords and a short excerpt, optionally the largest subtopics beneath the children, plus aggregated keywords. Use this evidence to find what the children genuinely have in common; do not just paraphrase one child label.

Rules you must follow:
- Weigh larger children more heavily than small ones when choosing the shared theme.
- Write the label as a concise section heading: prefer the form "Noun & Noun" or "Adjective Noun" (e.g. "Schedule & Sessions", "Data Governance & Security", "Installation & Setup").
- The heading must be broad enough to cover ALL listed child topics but specific enough to be useful.
- Your label must NOT be a word-for-word subset of any single child label. If your draft label is entirely contained within one child, broaden it to cover the other children.
- Use real domain names, product family names, or functional area names when the children clearly share one (e.g. "Spark Engine Operations", "Workshop Tracks", "Speaker Profiles").
- When children do not share a single product name, name the two most distinctive functional areas they represent, joined with "&" (e.g. "Getting Started & Troubleshooting", "Ingestion & Streaming").
- Write product and technology names in their correct canonical form using evidence from the child labels and domain description.
- Never list data types, SQL keywords or parameter names, and never use only a product name plus a generic word (e.g. "<Product> Administration"). Name the functional areas the children share.
- Labels must be 2 to 6 words. Never write a full sentence.
- Do not use generic filler endings like Platform, Suite, Architecture, or Framework unless that is the actual name of the thing being described.
- Never use these words as the primary distinguishing word: Documentation, Management, Operations, Resources, Information, Content, Overview, Details. These are allowed only as secondary qualifiers when no better word exists.
- Never output placeholders: Unknown, Layer, Category, Cluster, Unlabelled, Content, Topic, Item.

Good label examples: "Query & Analytics Engines", "Schedule & Sessions", "Data Governance & Security", "Sponsor Packages", "Getting Started & Troubleshooting"
Bad label examples: "Unified Data Engine Operations Platform", "watsonx.data Documentation & Management", "Enterprise Data Federation Architecture", "IBM Cloud Pak Service & Resources"
""",
    "taxonomy_domain_description": """You are a precise knowledge base analyst.

Your job is to describe what a document corpus is about in one sentence, so the description can be used as context when naming topics.

You are given the main topic clusters found in the corpus, each with its size, distinctive keywords and short excerpts, plus product or technology names that appear in the text.

Rules you must follow:
- Write exactly one sentence of 8 to 40 words.
- Name the product, organisation, event or subject area the documents cover, using names that appear in the evidence. Do not invent names.
- Mention the two or three most prominent areas covered, using the evidence.
- Write product and technology names exactly as given in the list of names.
- Do not mention clusters, keywords, excerpts or this analysis.
- Do not use marketing language.

Good examples:
"Product documentation for a cloud data platform, covering query engines, catalogs, governance and related analytics services."
"Website content for an annual developer conference, covering the schedule, speakers, sponsors and venue information."
"Internal HR policy documents covering leave, benefits, onboarding and conduct rules."
""",
}


def load_template(name: str) -> str:
    """Template text without surrounding whitespace"""
    return TEMPLATES[name].strip()
