# Guide: Using a Knowledge Base in watsonx Orchestrate to configure agent behavior

A hands-on walkthrough for connecting a Knowledge Base built by the RAG Accelerator Spark pipelines to a watsonx Orchestrate agent, and for configuring when and how the agent uses it.

The worked example is the `wx_docs_agent` agent. It answers watsonx.data documentation questions from the Milvus collection `wx_docs_cpu`. Replace the example values with your own.

You can do the configuration in two ways. Both give the same agent:

- [Part A: the UI route](#part-a-the-ui-route) in Agent Builder.
- [Part B: the ADK route](#part-b-the-adk-route) with the `orchestrate` CLI and YAML files, which is repeatable and can be kept in git.

## How the pieces fit together

| Piece | What it does | Where it comes from |
| --- | --- | --- |
| Knowledge source | Lets the agent run semantic search on the Knowledge Base Chunks Collection | Ingestion pipeline (Milvus collection) |
| Guideline | Tells the agent **when** to use the knowledge: the condition lists topics and keywords | Taxonomy pipeline (`latest_taxonomy.txt`) |
| Instructions | Tell the agent **how** to answer: search first, cite sources, never answer from memory | Written by you |

## Prerequisites

- An ingestion run finished and the Knowledge Base Chunks Collection exists in watsonx.data Milvus. See [`operator-guide.md`](operator-guide.md).
- A taxonomy run finished for the same index. See [`taxonomy.md`](taxonomy.md).
- The Milvus host, port, user, password and database (the `MILVUS_*` values of the ingestion job) are reachable from watsonx Orchestrate. A TLS CA certificate is needed when Milvus uses a private CA.
- Access to Agent Builder in watsonx Orchestrate. For Part B, the Orchestrate ADK (`orchestrate` command) installed and an active environment.

## Prepare the values and content (both routes)

### Collect the values

| Value | Where to find it | `wx_docs_agent` example |
| --- | --- | --- |
| Chunks collection | `--index` of the ingestion run, hyphens replaced by underscores | `wx_docs_cpu` |
| Milvus connection details | `MILVUS_HOST`, `MILVUS_PORT`, `MILVUS_USER`, `MILVUS_PASSWORD`, `MILVUS_DATABASE` | database `default` |
| Embedding model | the FastEmbed model of the ingestion run | `intfloat/multilingual-e5-large` |
| Taxonomy description | `latest_taxonomy.txt` in the output location, see below | |

Search only the Chunks Collection. The Documents Collection (`<index>_doc`) holds one metadata record per document and no useful vectors for search.

The Chunks Collection has the top-level fields `title` and `document_url` next to `text`. Map them directly to the knowledge source title and URL: the agent then gets the page title and link with every result and can cite them, with no extra tools.

### Knowledge name and description

The agent reads the description to decide whether the knowledge fits a task, so write it for the model:

- Name: a short identifier without spaces, for example `wx_data_docs`.
- Description: one or two sentences. Say what the content is, which collection it comes from, and end with an explicit use rule. Example: `watsonx.data documentation chunks (known issues, limitations, how-tos) stored in the Milvus collection wx_docs_cpu. Use it for any question about watsonx.data.`

### Get the taxonomy

The taxonomy job writes a ready-to-use description next to the report. It is the topic tree of the Knowledge Base followed by one `Keywords:` line.

```
s3://<output bucket>/<key prefix of S3_OUTPUT_URL>reports/<index>/taxonomy/latest_taxonomy.txt
```

Download it with any S3 client, for example:

```bash
aws s3 cp --endpoint-url https://<s3 endpoint> \
  s3://<output bucket>/<key prefix>reports/<index>/taxonomy/latest_taxonomy.txt -
```

The content looks like this (shortened):

```
The knowledge base covers the following topics:
- Model & Data Workflows
  - watsonx.ai Studio notebook management
  - Apache Arrow Flight service
- Engine Management & Connectivity
  - Spark engine health and metrics
  - Presto engine setup and connectivity
- Catalog & Governance
  - governance policies and masking

Keywords: model, code, text, notebook, python, spark, engine, watsonx, presto, storage
```

Each timestamped `taxonomy_description_<report_version>.txt` is promoted to `latest_taxonomy.txt` after every successful run, so always read the `latest` file. See [`taxonomy.md`](taxonomy.md), "Reading the report".

### Guideline: condition and action

A guideline has a `display_name`, a `condition` and an `action`. The agent evaluates the condition against the user's question. When it matches, the agent follows the action.

**Condition format.** Build the condition from the taxonomy text, not from memory, so that the topics that organize the content are the same topics that route questions. Plain text, in this order:

1. One sentence on the scope: `The question is about watsonx.data or watsonx.ai documentation.`
2. The matching rule: `It falls into one of these topics, or contains one of the keywords below.`
3. `Topics:` followed by one bullet per top-level taxonomy topic. Put the second-level topics of each after a colon, separated by semicolons.
4. `Keywords:` followed by the taxonomy `Keywords:` line.

Example:

```
The question is about watsonx.data or watsonx.ai documentation. It falls into one of these topics, or contains one of the keywords below.
Topics:
- Model & Data Workflows: watsonx.ai Studio notebook management; OpenRAG document ingestion; Apache Arrow Flight service; orchestration pipelines.
- Engine Management & Connectivity: Spark engine health and metrics; data source configuration and connectivity; Presto engine setup and connectivity.
- Catalog & Governance: governance policies and masking; project management; metadata tables.
Keywords: model, code, text, notebook, python, spark, engine, watsonx, presto, storage, asset, assets, governance
```

Tips:

- Do not invent topics. If a topic is missing, fix the corpus or rerun the taxonomy and regenerate the condition.
- Several Knowledge Bases need one guideline each. Make the scope sentences distinct and remove generic keywords (such as `text` or `model`) that appear in more than one condition, otherwise guidelines compete.
- Use plain text, without Markdown headings.

**Action format.** Write the action as an instruction to the agent. Name the knowledge base to search first and what to do with the result:

```
Search the wx_data_docs knowledge base first and answer from the retrieved content. Cite the title and URL of each result in the Sources list.
```

### Agent instructions

Guidelines decide **when** to use the knowledge. The instructions decide **how** the agent answers:

```
You answer questions about watsonx.data documentation.
1. Search the knowledge base for relevant text before every answer.
2. Answer only from the retrieved results. Put the documented setup or procedure first. Present known issues and workarounds separately and label them as workarounds.
3. Results can be short snippets, link lists or headings. If they do not answer the question, search again with other key words from the question.
Never write inline citation markers. End the answer with a "Sources" list in plain text, with the title and URL of each result you used.
If nothing relevant is found, say so.
```

Rules worth keeping in any knowledge agent:

- The first action is always a knowledge base search. Never answer from memory.
- Answer only from retrieved content and say so when nothing is found.
- Define the citation format, so answers always end with sources.
- Tell the agent what to do when results are short snippets (search again with other key words).

### Optional: reading a whole document

Results are chunks. If your content needs the full page to answer (for example long procedures split across many chunks), you can add a custom tool that reads all chunks of a document from the Chunks Collection by `document_url` (or `document_id`), ordered by `metadata.chunk_seq`. Start without it: with `title` and `document_url` mapped, the agent already gets the title and link of every result.

---

## Part A: the UI route

### A1. Create the Milvus connection

1. Open the agent, go to the **Knowledge** tab and choose **Add Source**, then **New knowledge** and, under **External data sources**, **Milvus**.
2. Choose **Add knowledge connection** and enter the Milvus host, port, user, password and database. Add the CA certificate if Milvus uses a private CA.

> **Screenshot placeholder:** `docs/images/wxo-1-add-knowledge-connection.png` (the Add knowledge connection dialog with host, port and credentials filled in, password masked)

If a connection to this Milvus already exists, select it instead.

### A2. Add the Knowledge Base to the agent

1. Continue in the same dialog: select the connection from A1.
2. In **Select index**, point the knowledge source to the Knowledge Base Chunks Collection:

   | Field | Value |
   | --- | --- |
   | Database | the database of the collection, usually `default` |
   | Use Collection or Alias | `Collection` |
   | Collection | the Chunks Collection, for example `wx_docs_cpu`. Do not use `<index>_doc` |
   | Index | `dense`, for semantic search on the chunks |
   | Embedding model | the model used for ingestion (default `multilingual-e5-large`). Query and chunk vectors must come from the same model |
   | Title | `title`, the document title |
   | Body | `text`, the chunk |
   | URL | `document_url`, the full S3 URL of the source document |

   > **Screenshot placeholder:** `docs/images/wxo-2-select-index.png` (the Select index step with collection, `dense` index, embedding model and field mapping filled in)

3. In **Knowledge details**, enter the name and description from [Knowledge name and description](#knowledge-name-and-description) and save.

   > **Screenshot placeholder:** `docs/images/wxo-3-knowledge-details.png` (the Knowledge details step with name and description)

> **Embedding model prefix.** E5 models expect a `query: ` prefix on search text. See [Important Note for Asymmetric Embedding Models](../README.md#important-note-for-asymmetric-embedding-models). Test with a few known questions (A5). If relevant chunks are missing from the results, check the embedding model and prefix first.

### A3. Add the guideline

1. Go to the **Behavior** tab and scroll to **Guidelines**.
2. Add a guideline named `use_wx_docs_knowledge`. Paste the condition and the action built in [Guideline: condition and action](#guideline-condition-and-action).

> **Screenshot placeholder:** `docs/images/wxo-4-guideline.png` (the Behavior tab with the Guidelines section and the `use_wx_docs_knowledge` guideline open, showing condition and action)

### A4. Add the instructions

In the **Behavior** tab, paste the text from [Agent instructions](#agent-instructions).

> **Screenshot placeholder:** `docs/images/wxo-5-agent-instructions.png` (the Behavior tab with the instructions entered)

### A5. Test the agent

See [Test the agent](#test-the-agent).

> **Screenshot placeholder:** `docs/images/wxo-6-agent-chat-reasoning.png` (the chat with an answer and the expanded reasoning showing the knowledge search)

---

## Part B: the ADK route

All files below are plain text and can be kept in git. Credentials are not stored in the files: pass them from your environment.

### B1. Create the connection

```bash
orchestrate connections add -a milvus-kb --component knowledge --category milvus
orchestrate connections configure -a milvus-kb --env draft --type team --kind basic \
  --url "https://$MILVUS_HOST:$MILVUS_PORT"
orchestrate connections set-credentials -a milvus-kb --env draft \
  -u "$MILVUS_USER" -p "$MILVUS_PASSWORD" --server-cert "$(cat "$MILVUS_CA_FILE")"
```

### B2. Import the Knowledge Base

Save as `wx_data_docs.yaml`:

```yaml
spec_version: v1
kind: knowledge_base
name: wx_data_docs
description: watsonx.data documentation chunks (known issues, limitations, how-tos) stored in the Milvus collection wx_docs_cpu. Use it for any question about watsonx.data.
vector_index:
  embeddings_model_name: ibm/slate-125m-english-rtrvr-v2
  chunk_size: 400
  chunk_overlap: 50
  extraction_strategy: standard
conversational_search_tool:
  language: en
  index_config:
  - app_id: milvus-kb
    milvus:
      grpc_host: https://<milvus host>
      grpc_port: '443'
      database: default
      collection: wx_docs_cpu
      index: dense
      embedding_model_id: watsonx/intfloat/multilingual-e5-large
      limit: 10
      field_mapping:
        title: title
        body: text
        url: document_url
  query_source: Agent
  agent_query_description: The query to search for in the knowledge base
prioritize_built_in_index: false
representation: tool
documents: []
```

```bash
orchestrate knowledge-bases import -f wx_data_docs.yaml -a milvus-kb
```

`vector_index` only applies to documents uploaded into Orchestrate's built-in index. For an external Milvus collection the chunks and vectors already exist, so the embedding model that counts is `embedding_model_id` in `index_config`. See the [embedding model prefix](#a2-add-the-knowledge-base-to-the-agent) note.

### B3. Define the agent

Save as `wx_docs_agent.yaml`. The `condition`, `action` and `instructions` are the text built in [Prepare the values and content](#prepare-the-values-and-content-both-routes):

```yaml
spec_version: v1
kind: native
name: wx_docs_agent
display_name: wx_docs_agent
description: Answers watsonx.data and watsonx.ai documentation questions using the Milvus text chunks in wx_docs_cpu.
llm: <a model available in your environment>
style: react_core
instructions: |-
  You answer questions about watsonx.data documentation.
  1. Search the knowledge base for relevant text before every answer.
  ...
guidelines:
- display_name: use_wx_docs_knowledge
  condition: |-
    The question is about watsonx.data or watsonx.ai documentation. It falls into one of these topics, or contains one of the keywords below.
    Topics:
    - Model & Data Workflows: ...
    - Engine Management & Connectivity: ...
    - Catalog & Governance: ...
    Keywords: model, code, text, notebook, python, spark, engine, watsonx, presto, storage
  action: Search the wx_data_docs knowledge base first and answer from the retrieved content. Cite the title and URL of each result in the Sources list.
knowledge_base:
- wx_data_docs
```

### B4. Import the agent

Import in this order: connection (B1), knowledge base (B2), agent:

```bash
orchestrate agents import -f wx_docs_agent.yaml
```

Test as described in [Test the agent](#test-the-agent). After UI edits, export the live agent and review the difference with `git diff` before committing:

```bash
orchestrate agents export -n wx_docs_agent -k native -o wx_docs_agent.zip
```

---

## Test the agent

1. Open the agent chat and ask a question the Knowledge Base covers, for example `How can I use watsonx.data Spark to process data into iceberg tables and query using watsonx.data Presto?`
2. Expand the reasoning. Confirm that:
   - the guideline matched,
   - the first call is the knowledge base search,
   - the answer ends with a Sources list with titles and URLs from the results.
3. Ask a question outside the topics. The agent should not use the knowledge, or should say that nothing relevant was found.

## Keep the agent in sync with the Knowledge Base

After a significant re-ingestion:

1. Rerun the taxonomy job for the index.
2. Read the new `latest_taxonomy.txt`.
3. Update the guideline condition and the knowledge description if the topics changed (A3 in the UI, `wx_docs_agent.yaml` with the ADK, then import again).

## Troubleshooting

| Symptom | Likely cause and fix |
| --- | --- |
| Connection test fails | Wrong host or port, or the private CA certificate is missing. The host must be reachable from Orchestrate |
| Collection or index not found | Milvus names use underscores, not hyphens. Check the database and that the index is `dense` |
| Search returns irrelevant or no chunks | Embedding model differs from the one used at ingestion, or the E5 `query: ` prefix is missing |
| Results are only the `<index>_doc` records | The knowledge source points to the Documents Collection. Use the Chunks Collection |
| The agent does not use the knowledge | The knowledge description is vague or the guideline condition does not match the question. Compare the question to the taxonomy topics and keywords |
| The agent answers from memory | Add the instruction "The first action is always a knowledge base search. Never answer from memory." |
| Two knowledge bases compete | Make the guideline scope sentences distinct and remove shared generic keywords |
| Sources show IDs instead of titles | Map Title to `title` and URL to `document_url`, and add the citation rule to the instructions |

## Related

- [`README.md`](../README.md), "Using Knowledge Bases from Agents"
- [`taxonomy.md`](taxonomy.md)
- [`operator-guide.md`](operator-guide.md)
