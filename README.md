# Knowledge Bases for Agents: RAG Accelerator for watsonx.data

This repo provides **Spark pipeline examples** that can run on **watsonx.data Spark** to build and update knowledge bases in **watsonx.data Milvus**. The pipelines scale with linear speedup when increasing the number of watsonx.data Spark workers used. 

If using **GPU acceleration**, for example with Spark workers on inexpensive L4 GPU instances on AWS we see **5x speedup for document processing** and **30x speedup for embedding generation** relative to CPU instances.

The resulting **Knowledge Base Collections** and **Taxonomies** are designed for retrieval augmented generation by agents or AI applications, such as watsonx Orchestrate or other consumers. Agents can use the knowledge base taxonomy to reason when to search for information in the respective knowledge base.

The pipelines are designed to run as Spark Jobs on the watsonx.data Spark engine:

- **Ingestion Spark Pipeline**: Processes and ingests documents from S3 through **IBM Docling** conversion and chunking, generates vector embeddings using **FastEmbed**, and writes text chunks + vectors + metadata to collections in **watsonx.data Milvus** (or optionally to Elasticsearch). This pipeline can be configured to **optionally leverage GPU acceleration for Docling and/or FastEmbed**.
- **Taxonomy Spark Pipeline**: Reads the knowledge base from the vector store, builds a labelled topic tree and saves the report. See [`docs/taxonomy.md`](docs/taxonomy.md).

---

## Top-level architecture

![Top-level architecture: input documents (PDF, Word, HTML, Markdown, Text) enter the Document Processing Spark pipeline on watsonx.data, which writes knowledge bases to Milvus; the Taxonomy Generation Spark pipeline reads the knowledge base vectors and writes knowledge base taxonomies to S3; agents such as watsonx Orchestrate and customer apps use the knowledge bases through the watsonx.data Milvus API](docs/diagrams/top-level-architecture.png)

## Spark Pipelines

The Document Processing Spark pipeline can be deployed on watsonx.data Spark to run as a job on demand or be scheduled to run regularly.

It reads input documents from a source folder in S3, processes the documents using the IBM Docling open source library and models and chunks the resulting markdown, which optionally can also be persisted as .md files to a result folder on S3.

The pipeline then from the markdown chunks generates vectors using an embedding model (by default E5 large multi-lingual or other may be configured) and ingests the text chunks + vectors + metadata into a collection with hybrid vector + text index in watsonx.data Milvus. Running on watsonx.data SW Spark, the pipeline stages can be configured to run on CPU worker nodes or accelerated on GPU worker nodes to drastically speed up embedding model inference.

The Taxonomy Spark pipeline can be deployed on watsonx.data Spark to run as a job on demand or be scheduled to run regularly, usually after initial creation or significant updates of a knowledge base collection in watsonx.data Milvus. It generates a taxonomy based on clusters or vectors in the collection with LLM generated topic names.

For complete operational details, configuration options, tuning, and troubleshooting for both Spark pipelines, see the [`docs/operator-guide.md`](docs/operator-guide.md). For dedicated taxonomy algorithm and prompt details, see [`docs/taxonomy.md`](docs/taxonomy.md).

## The Knowledge Base Chunks and Documents Collections

As a result of running the Document Processing Spark pipeline, a Knowledge Base Chunks Collection with hybrid vector + text index and a Knowledge Base Documents Collection with Document metadata are created in watsonx.data Milvus and can be accessed via the watsonx.data Milvus API.

### Knowledge Base Chunks Collection

The layout is the same in both stores, except that only Milvus has a `sparse` field:

| Field | Milvus | Elasticsearch |
| --- | --- | --- |
| `id` | VARCHAR primary key | `_id` |
| `document_id` | VARCHAR | keyword |
| `title` | VARCHAR, copy of `metadata.title` | text (with a `keyword` subfield) |
| `document_url` | VARCHAR, copy of `metadata.document_url` | keyword |
| `dense` | FLOAT_VECTOR of the embedding dimension | none |
| `content_vector` | none | `dense_vector`, cosine |
| `text` | VARCHAR, cut to 65535 characters | text |
| `sparse` | SPARSE_FLOAT_VECTOR, filled by a BM25 function over `text`; hybrid layout only | none |
| `metadata` | JSON | object with the same keys |

`metadata` holds `title`, `document_url`, `page_number` and `chunk_seq` (the position of the chunk in its document, starting at 1). `document_url` is the full S3 URL of the source object (the `filepath` of its document record), `https://<endpoint>/<bucket>/<key>`; `title` and `document_url` are also stored as top-level fields. `page_number` (an integer) is null for now. The `id` of a chunk is a UUID5 of the `document_id` and a hash of the chunk text, title, document URL and page number, so a retried write of the same chunk overwrites it and does not duplicate it.

### Knowledge Base Documents Collection

One record per source document, written next to the chunks collection.

| | Milvus | Elasticsearch |
| --- | --- | --- |
| Name | `<index>-doc` with hyphens replaced by underscores, for example `idx_dep_kb_1234_doc` | `<index>-doc` |
| Key | `document_id`, the primary key (delete by `document_id`, then insert) | `_id` is the `document_id` (the record is replaced) |
| Extra | `dummy_vector` (FLOAT_VECTOR of 2 dimensions, a collection needs a vector field) | none |

Fields of a record:

| Field | Value |
| --- | --- |
| `document_id` | random UUID4, shared by the record and all chunks of the document |
| `chunk_count` | number of chunks written to the chunk index. 0 for a failed document |
| `created_at` | UTC time of the first write of the record, ISO 8601 with microseconds and `+00:00`. Kept when the document is ingested again |
| `modified_at` | UTC time of the latest write, same format |
| `status` | `completed` or `failed` |
| `metadata` | the keys below. JSON in Milvus, an object in Elasticsearch |

Keys of `metadata`:

| Key | Value |
| --- | --- |
| `source_id` | the `document_id` as 32 hexadecimal characters, without hyphens |
| `source_system` | where the original data comes from, for example SharePoint or GDrive. Empty for now; S3 is only the intermediate storage and is not a value for it |
| `doc_version` | the S3 etag of the source object |
| `filepath` | full S3 URL of the source object, `https://<endpoint>/<bucket>/<key>`, including the file name. Also the `metadata.document_url` of its chunks |
| `title` | the Docling title, or the file name without extension |
| `markdownfilepath` | full S3 URL of the Docling markdown in the markdown cache, `https://<endpoint>/<output bucket>/<key>` (the key includes the key prefix of `S3_OUTPUT_URL`). Empty for a document that failed before the markdown was written or read |

More detail: "Chunk index" and "Document index" in [`docs/operator-guide.md`](docs/operator-guide.md).

## Taxonomy for Agent Reasoning on when to use a Knowledge Base

The taxonomy that is generated by the Taxonomy Spark Pipeline can be used as a description that summarizes the information in the Knowledge Base Chunk Collection.

It can be used for example to copy and paste it into guidelines for an agent or into MCP Server descriptions of MCP Servers fronting Milvus to provide a concise knowledge base summary for agent reasoning about when to use this knowledge base vs other knowledge base or tools.

## Using Knowledge Bases from Agents

Agents are a primary consumer of information from knowledge bases. This can be achieved by agents running on platforms with built-in platform level Milvus integration such as watsonx Orchestrate, by fronting Milvus APIs with an MCP Server between the agents and Milvus, or by defining agent skills to access the knowledge via Milvus APIs.

### Accessing Knowledge Bases from Agents on watsonx Orchestrate

watsonx Orchestrate allows to create connections to watsonx.data Milvus Collections such as Knowledge Base collections, which can be used by an agent informed by guidelines which can include a copy and pasted Taxonomy for the Knowledge Base.

In short:

1. Create a Milvus connection with the same host, port, user, password and database that the ingestion job uses (`MILVUS_*`).
2. Add the Knowledge Base Chunks Collection (`<index>`, not `<index>_doc`) to the agent as a Milvus knowledge source: index `dense`, the embedding model used for ingestion, and title, body and URL mapped to `title`, `text` and `document_url`.
3. Build a guideline for the agent from the latest taxonomy (`latest_taxonomy.txt`): topics and keywords as the condition, which knowledge base to search as the action.
4. Add instructions that tell the agent to search first, cite sources and answer only from retrieved content, then test it.

For the complete step-by-step guide, including the field values, the format of knowledge descriptions, guideline conditions and actions, a UI route and an ADK (CLI and YAML) route, a worked example (`wx_docs_agent`) and troubleshooting, see [`docs/wxo-knowledge-guide.md`](docs/wxo-knowledge-guide.md).

Alternatively, you can create an MCP Server with a searchKnowledgeBase tool call that queries the Knowledge Base Chunk Collection in Milvus and using the most recent Knowledge Base Taxonomy file from S3 as the description of the MCP Server when requested.

This is the most elegant integration and also works with any other agent platform or AI IDE such as Adobe CX Co-Worker agent platform, IBM Bob, Claude, etc



---

## Architecture and Pipeline

The ingestion pipeline processes documents in distributed Spark partitions:

1. **Document Loading**: Reads input files (PDF, Word, HTML, Markdown, Text) and supported document objects directly from S3.
2. **Document Conversion**: Converts documents to structured markdown using Docling (or reads cached markdown). The markdown and a meta file are stored on S3 under `--markdown-prefix` (default: `markdown/` under the key prefix of `S3_OUTPUT_URL`); `--no-upload-markdown` turns this off for stage `all`.
3. **Chunking**: Splits markdown into overlapping semantic chunks using tiktoken token-aware splitting.
4. **Embedding Generation**: Generates dense vector embeddings locally on executors using FastEmbed (CPU or GPU via CUDA). The Docling conversion can also run on the GPU (`--convert-device cuda`). With `--store elasticsearch` and `--es-model-id`, the executors skip FastEmbed and send only the text: an Elasticsearch ingest pipeline embeds each chunk with a model deployed on the cluster (see [Embedding Models & Retrieval Guidelines](#embedding-models--retrieval-guidelines)).
5. **Vector Store Ingestion**: Inserts the chunks with their vectors into the chunk index and one record per document into the document index (`<index>-doc`) of Milvus or Elasticsearch. Both are keyed by a `document_id` (UUID4) that stays the same when a file is ingested again.
6. **Progress & Reporting**: Writes per-document progress records and run summary reports to S3.

The job is a one-time ingestion: each run ingests the listed documents completely into an index. Incremental update (detecting changed, added or deleted documents between runs) and scheduled syncs are not supported. See "Supported mode and scope" in [`docs/operator-guide.md`](docs/operator-guide.md).

For step-by-step technical details on each ingestion stage, S3 partition sizing, Markdown caching, vector and document store indexing, and report reading across both pipelines, refer to [`docs/operator-guide.md`](docs/operator-guide.md).

The taxonomy job runs after ingestion: executors scan the corpus in parallel slices, and the driver builds the topic tree, labels it with an LLM and saves the report to S3 and, optionally, to an analytics collection or index.

### Ingestion pipeline flow

![Ingestion pipeline data flow: the driver lists S3 and partitions files; each executor partition prefetches, converts with Docling, chunks, embeds, writes to the vector store and records progress](docs/diagrams/ingestion-dataflow.png)

### Taxonomy pipeline flow

![Taxonomy pipeline data flow: executors scan corpus slices and read the vectors stored by ingestion, the driver builds and labels the topic tree, then accounts for every entry and saves the report](docs/diagrams/taxonomy-dataflow.png)

---

## Repository Layout

```
src/rag_accelerator/spark/
  common/       S3 client, bundle settings, cluster config, retry utilities, executor bootstrap, LLM clients and prompts
  ingestion_pipeline/  Driver and executor logic for distributed ingestion and conversion
  taxonomy_pipeline/   Topic tree builder, labeler, corpus loader, report and driver of the taxonomy job
  spark_submit/        CLI and REST client for submitting and managing watsonx.data Spark applications
  utils/        Vendored core logic: ID generators, token counter, markdown splitter, vector stores and readers, embedding; analytics/ holds what analytics jobs share
scripts/        bundles.py (bundle builder/uploader), verify_pipeline.py, build_and_upload_bundles.sh
docs/           Operator guide (configuration, tuning) and taxonomy guide
```

---

## Prerequisites

- **Target Environment**: watsonx.data on-premise (Cloud Pak for Data 5.x / Software Hub).
- **Python**: 3.11 or 3.12 with [`uv`](https://docs.astral.sh/uv/) installed locally for building bundles and running CLI submissions.
- **watsonx.data Spark Engine**: Provisioned Native Spark engine accessible through Cloud Pak for Data with an API key or password.
- **S3 / Object Storage**: S3-compatible storage (AWS S3, IBM Cloud Object Storage) holding source documents, application bundles, reports, and cached markdown. Supports single-bucket (with folder prefixes) or multi-bucket configurations.
- **Vector Store (Milvus or Elasticsearch)**: Reachable Milvus 2.4+ or Elasticsearch 8.19+ instance (required for stage `all`).
- **Cluster Hardware (Optional)**: GPU worker nodes with NVIDIA drivers for accelerated embedding and Docling conversion (`--device cuda`, `--embedding-device cuda`, `--convert-device cuda`).

### Cluster & Service Sizing Guidelines

#### watsonx.data Spark Engine Sizing

| Pipeline Stage | Component | Default / Minimum Allocation | Notes |
| --- | --- | --- | --- |
| **Ingestion (CPU)** | **Driver** | 2 vCPUs, 8 GB RAM (`--driver-cores 2 --driver-memory 8g`) | Coordinates S3 file partitioning, progress tracking, and final indexing metrics. |
| | **Executors** | 10 vCPUs, 20 GB RAM per executor (`--executor-cores 10 --executor-memory 20g`) | With default `--threads 5`, each executor runs 2 concurrent Docling conversion tasks (`10 // 5 = 2`). Scale out with `--executors N`. |
| **Ingestion (GPU)** | **Executors** | 5 vCPUs, 20 GB RAM, 1 NVIDIA GPU (`--executor-cores 5 --threads 5`) | 1 GPU per executor task slot. Docling OCR/layout and FastEmbed share the GPU. |
| **Taxonomy** | **Driver** | 4 vCPUs, 16 GB RAM (`--driver-cores 4 --driver-memory 16g`) | Holds document embedding vectors for hierarchical clustering and LLM topic labeling (`spark.driver.maxResultSize=4g`). |
| | **Executors** | 2 executors, 2 vCPUs, 8 GB RAM (`--executor-cores 2 --executor-memory 8g`) | Executors perform lightweight sliced vector scans of the Milvus collection (`--slices 8`). |

#### Milvus Service Requirements

- **Supported Version**: watsonx.data Milvus 2.4.x or 2.5.x.
- **Hybrid Search & BM25**: The default pipeline creates a hybrid collection schema utilizing Milvus `BM25Function` over the `text` field and generates a `SPARSE_FLOAT_VECTOR` index alongside the `dense` (1024-dim `FLOAT_VECTOR`) index.
- **Connectivity**: gRPC host and port (default: `19530`) must be network-accessible from Spark worker pods.

---

## Environment Configuration

Cluster access, S3 storage, and vector store credentials are configured via environment variables. Copy [`.env.example`](.env.example) to `.env` in the repository root and fill in the values:

```bash
cp .env.example .env
```

Lines starting with `#` are optional: remove the `#` of the ones you need, for example the Elasticsearch or LLM variables. The main variables are:

```ini
# Cloud Pak for Data (CPD) & watsonx.data Spark Engine
CPD_URL=https://cpd-cpd.apps.mycluster.example.com
# Create or use an existing CPD user (local or enterprise LDAP/SAML/W3 IdP) granted minimum required privileges
# (e.g. Developer or User role on the Spark engine instance) to submit and monitor Spark jobs.
CPD_USER=cpd-spark-submit-user
CPD_API_KEY=your-cpd-api-key-for-cpd-user
# CPD_PASSWORD=your-cpd-password
WXD_INSTANCE_ID=1234567890
SPARK_APP_ENDPOINT=https://cpd-cpd.apps.mycluster.example.com/v4/analytics_engines/1234567890/spark_applications

# S3 Configuration: one location per role, each a full URL https://<endpoint>/<bucket>/<key prefix>/
# IBM Cloud Object Storage is supported: use https://s3.<location>.cloud-object-storage.appdomain.cloud/<bucket>/<key prefix>/
# (s3.private.<location>... from inside IBM Cloud) and the HMAC keys of a service credential
# (access_key_id / secret_access_key); path-style access is enabled automatically for these endpoints.
# Bucket names must not contain dots (use my-bucket-3-0, not my-bucket-3.0): Spark cannot read s3a://<bucket> then.
# for spark input data corpus 
S3_INPUT_URL=https://s3.<region>.amazonaws.com/<bucketname>/<corpus_folder_path>/ 
# for spark output reports, logs, markdown
S3_OUTPUT_URL=https://s3.<region>.amazonaws.com/<bucketname>/<output_folder_path>/ 
# spark application bundles, models
S3_APP_URL=https://s3.<region>.amazonaws.com/<bucketname>/<apps_folder_path>/

S3_INPUT_ACCESS_KEY_ID=your-s3-input-access-key-id
S3_INPUT_ACCESS_KEY_SECRET=your-s3-input-access-key-secret

S3_OUTPUT_ACCESS_KEY_ID=your-s3-output-access-key-id
S3_OUTPUT_ACCESS_KEY_SECRET=your-s3-output-access-key-secret

S3_APP_ACCESS_KEY_ID=your-s3-app-access-key-id
S3_APP_ACCESS_KEY_SECRET=your-s3-app-secret-key-secret

# Each *_PREFIX is a full URL; the input (corpus), output (reports, logs, markdown) and app (bundles, models)
# locations may use different buckets and credentials. Locations that share a bucket must use the same
# endpoint and credentials. `--prefix` of a run is relative to S3_INPUT_URL.

# Vector Store (milvus | elasticsearch)
STORE=milvus

# Milvus Configuration (when STORE=milvus)
MILVUS_HOST=milvus.example.com
MILVUS_PORT=19530
MILVUS_USER=root
MILVUS_PASSWORD=your-milvus-password
MILVUS_DATABASE=default

# Elasticsearch Configuration (when STORE=elasticsearch)
# ES_URL=https://elasticsearch.example.com:9200
# ES_API_KEY=your-es-api-key
# ES_USER=elastic
# ES_PASSWORD=your-es-password
# ES_MODEL_ID=es-deployed-embedding-model   # optional: Elasticsearch generates the embeddings (see --es-model-id)
```

LLM configuration for the taxonomy job. Amazon Bedrock and IBM watsonx.ai are supported. See [`docs/taxonomy.md`](docs/taxonomy.md) for all variables:

```ini
# Amazon Bedrock (default). Without keys the default AWS credential chain is used.
# LLM_PROVIDER=bedrock
# LLM_MODEL_ID=openai.gpt-oss-120b-1:0
# LLM_REGION=us-east-1
# LLM_AWS_ACCESS_KEY_ID=your-aws-access-key-id
# LLM_AWS_SECRET_ACCESS_KEY=your-aws-secret-access-key

# IBM watsonx.ai instead of Bedrock. Required: the provider, a watsonx.ai model id, the endpoint, the API key
# and ONE of project id or space id (set only the one you use).
# LLM_PROVIDER=watsonx_ai
# LLM_MODEL_ID=openai/gpt-oss-120b
# LLM_WATSONX_URL=https://us-south.ml.cloud.ibm.com
# LLM_WATSONX_API_KEY=your-ibm-cloud-api-key
# LLM_WATSONX_PROJECT_ID=your-watsonx-project-id
# LLM_WATSONX_SPACE_ID=your-watsonx-space-id
```

With `LLM_PROVIDER=watsonx_ai`, `LLM_WATSONX_PROJECT_ID` and `LLM_WATSONX_SPACE_ID` are alternatives: you need one of them, not both. If both are set, the project is used. If neither is set, the run fails at start, before the corpus is read. `LLM_MODEL_ID` is also required there, because the Bedrock default id does not work on watsonx.ai.

> **Note**: Do not commit the `.env` file to source control. Commands in this repository can read `.env` automatically via `uv run --env-file .env ...`.

### Obtaining Cloud Pak for Data & watsonx.data Credentials

For detailed official guidance on locating and generating cluster and vector store credentials, refer to the IBM documentation:

* **CPD URL (`CPD_URL`)**:
  The base URL of your Cloud Pak for Data cluster web client (e.g. `https://cpd-cpd.apps.mycluster.example.com`).
  * [IBM Documentation: Generating an authorization token for the admin user (describes the web client route, `https://cpd-<namespace>.apps.<OCP-default-domain>`)](https://www.ibm.com/docs/en/software-hub/5.4.x?topic=keys-generating-authorization-token-admin-user)
* **User & API Key (`CPD_USER`, `CPD_API_KEY`)**:
  For security best practices, create or use an existing Cloud Pak for Data user granted minimum required privileges rather than the platform admin:
  1. **User Account**: Use a dedicated service account or an existing platform user (either a local account or an enterprise LDAP / Active Directory / SAML / W3 IdP user who has signed in at least once).
  2. **Instance Access Control**: In **Services > Instances** (or watsonx.data **Infrastructure manager > Native Spark Engine**), open your Spark instance, navigate to the **Access control** tab, and assign the user the **Developer** (or **User**) role. This grants the minimum permissions needed to submit and monitor Spark applications without cluster administrative rights.
  3. **API Key Generation**: Log in as that user, click your user avatar in the top right toolbar &gt; **Profile and settings** &gt; **API key** &gt; **Generate new key**.
  * [IBM Documentation: Managing users in Cloud Pak for Data / Software Hub](https://www.ibm.com/docs/en/software-hub/5.4.x?topic=administering-managing-users)
  * [IBM Documentation: Managing user access to an Analytics Engine instance](https://www.ibm.com/docs/en/software-hub/5.4.x?topic=administering-managing-instances#spark-managing-instances__access-instance)
  * [IBM Documentation: Generating API keys for authentication](https://www.ibm.com/docs/en/software-hub/5.4.x?topic=started-generating-api-keys)
* **Instance ID (`WXD_INSTANCE_ID`)**:
  In watsonx.data, navigate to **Infrastructure manager**, select your active Spark engine, and copy the **Engine ID** / **Instance ID** from the **Details** tab.
  * [IBM Documentation: Viewing and editing Native Spark engine details](https://www.ibm.com/docs/en/watsonxdata/premium/2.4.x?topic=details-view-edit-native-spark-engine)
  * [IBM Documentation: Managing Analytics Engine powered by Apache Spark instances](https://www.ibm.com/docs/en/software-hub/5.4.x?topic=administering-managing-instances)
* **Spark Applications Endpoint (`SPARK_APP_ENDPOINT`)**:
  Constructed as `https://<CPD_URL>/v4/analytics_engines/<WXD_INSTANCE_ID>/spark_applications` or retrieved from the Spark engine details page under **watsonx.data application endpoint**.
  * [IBM Documentation: Submitting Spark jobs via API (Analytics Engine V4 REST API)](https://www.ibm.com/docs/en/cloud-paks/cp-data/5.4.x?topic=applications-submitting-spark-jobs)
* **watsonx.data Milvus Service (`MILVUS_HOST`, `MILVUS_PORT`, `MILVUS_USER`, `MILVUS_PASSWORD`)**:
  In watsonx.data, navigate to **Infrastructure manager**, click on your **Milvus** service component to view its **Details** page, and copy the gRPC **Host** and **Port** (e.g., `19530`). Connect using your username (or `ibmlhapikey_<username>`) and password / API key.
  * [IBM Documentation: Adding a Milvus service in watsonx.data](https://www.ibm.com/docs/en/watsonxdata/premium/2.4.x?topic=milvus-adding-service)
  * [IBM Documentation: Connecting to Milvus service in watsonx.data](https://www.ibm.com/docs/en/watsonxdata/premium/2.4.x?topic=milvus-connecting-service)

---

## Setup: S3 Bundle Preparation

### Why Bundles are Required

The watsonx.data Spark executors run in isolated container environments **without public internet access** and lack ML dependencies. Every dependency, model weight, and cache required by the driver and executors must be pre-packaged and loaded directly from S3 at runtime:

- **Python Dependencies (`libs`)**: Packages like `boto3`, `fastembed`, `pymilvus`, `elasticsearch`, `tiktoken`, etc.
- **Docling Engine (`docling-vendor`)**: Docling and its deep learning document conversion dependencies.
- **CUDA Torch (`torch-gpu`)**: CUDA builds of `torch` and `torchvision`, needed only when Docling converts on the GPU.
- **Docling Models (`docling-models`)**: Layout, TableFormer, and RapidOCR model weights.
- **Embedding Model (`embedding-model`)**: FastEmbed model weights and tokenizers.
- **Token Cache**: Pre-cached `tiktoken` encoding files (cl100k_base).

### Build and Upload Bundles

> **Build Machine Requirements:**
> - Python 3.11 or 3.12 with [`uv`](https://docs.astral.sh/uv/) installed.
> - Outbound internet access to download wheels from PyPI/PyTorch and model weights from Hugging Face / Docling.
> - Bundles are cross-compiled automatically for the Spark executor environment (`x86_64-manylinux_2_28`) so you can run the build script from macOS, Linux, or Windows.

#### Option A: Quick Setup for CPU-Only Clusters (Recommended Default)

If your Spark cluster runs on CPU worker nodes, you can skip the large GPU libraries (~5 GB) and only build the required CPU bundles:

```bash
# 1. Build and upload CPU dependencies & tiktoken cache
uv run --env-file .env python scripts/bundles.py libs --device cpu --upload

# 2. Build and upload Docling vendor package
uv run --env-file .env python scripts/bundles.py docling-vendor --upload

# 3. Download and upload Docling layout, TableFormer, and OCR models
uv run --env-file .env python scripts/bundles.py docling-models --upload

# 4. Download and upload FastEmbed model cache (default: intfloat/multilingual-e5-large)
uv run --env-file .env python scripts/bundles.py embedding-model --upload
```

#### Option B: Full Setup for GPU-Accelerated Clusters

If you plan to use GPU acceleration (`--device cuda`, `--convert-device cuda`, or `--embedding-device cuda`), run the automated build script to build and upload all CPU and GPU bundles:

```bash
chmod +x scripts/build_and_upload_bundles.sh
./scripts/build_and_upload_bundles.sh
```

Or build the GPU-specific packages individually:

```bash
# GPU dependencies (includes ONNX Runtime GPU and CUDA wheels ~1.9 GB)
uv run --env-file .env python scripts/bundles.py libs --device gpu --upload

# CUDA PyTorch & Torchvision (only needed for --convert-device cuda ~3.1 GB)
uv run --env-file .env python scripts/bundles.py torch-gpu --upload
```

#### Custom Embedding Models

To upload a non-default FastEmbed model alongside the default E5 model:

```bash
uv run --env-file .env python scripts/bundles.py embedding-model --model BAAI/bge-small-en-v1.5 --upload
```

### Bundle Overview

| Bundle | Default S3 Key / Prefix | Description | Used By |
| --- | --- | --- | --- |
| **Libs (CPU)** | `bundles/libs-cpu.tgz` | Pinned `pyproject.toml` dependencies and tiktoken cache | Driver (always) and CPU executors |
| **Libs (GPU)** | `bundles/libs-gpu.tgz` | CPU libs plus `onnxruntime-gpu` and the `nvidia-*` CUDA wheels (cuBLAS, cuDNN, ...), about 1.9 GB | Executors where a running step uses `cuda` |
| **Docling Vendor** | `bundles/docling-vendor.tgz` | Docling and its dependencies | Conversion executors |
| **Torch (GPU)** | `bundles/torch-gpu.tgz` | CUDA `torch` and `torchvision` plus only the `nvidia-*` and `triton` wheels the GPU libs do not ship, about 3.1 GB. Loaded ahead of the image's torch. CPU torch comes from the executor image | Executors with `--convert-device cuda` |
| **Docling Models** | `models/docling/` | Pre-downloaded layout, TableFormer, and RapidOCR models | Conversion executors |
| **Embedding Model** | `models/fastembed/<org>--<name>/` | FastEmbed model cache directory, one prefix per model (1024-dim default) | Embedding executors |

All bundle keys sit under the key prefix of `S3_APP_URL` (e.g. `rag-spark-app/`). Ensure the same `S3_APP_URL` is used for bundle uploads and job submissions.

Bundle keys carry no version. A host that already extracted a bundle keeps it until its `/tmp` is cleared, and an upload overwrites the object in place. To publish a changed bundle, upload the set under a new `S3_APP_URL` key prefix.

A host that converts on the GPU downloads about 5 GB of bundles (GPU libs and `torch-gpu`). A host that only embeds on the GPU downloads about 1.9 GB.

### Air-Gapped and Disconnected Environments

In enterprise on-premise deployments, the watsonx.data Spark cluster and worker pods typically operate in strictly air-gapped / disconnected networks with **no outbound internet access**.

The S3 bundle architecture is specifically designed for this air-gapped workflow:

1. **Build Bundles on a Connected Bastion / Jump Host**:
   On a machine with internet access, run the bundle build commands without the `--upload` flag to generate all standalone `.tgz` archives and model directories into `build/bundles/`:
   ```bash
   uv run python scripts/bundles.py libs --device cpu --out build/bundles
   uv run python scripts/bundles.py docling-vendor --out build/bundles
   uv run python scripts/bundles.py docling-models --out build/bundles
   uv run python scripts/bundles.py embedding-model --out build/bundles
   ```
2. **Transfer Bundles Across the Air Gap**:
   Copy the `build/bundles/` directory into your air-gapped network (via secure transfer, internal artifact repository, or internal object storage sync).
3. **Upload to Internal S3 Storage (`S3_APP_URL`)**:
   Upload the bundles and model folders to your internal S3/COS bucket under the configured `S3_APP_URL` prefix (e.g. `s3://internal-bucket/rag-spark-app/`).
4. **Internal CA Certificates**:
   If internal S3, Milvus, or Cloud Pak for Data use private/self-signed enterprise CAs, supply the certificates in `.env` using:
   - `CPD_CA_BUNDLE=/path/to/internal-ca.pem`
   - `MILVUS_CA_FILE=/path/to/milvus-ca.pem` (or `MILVUS_CA_CERTIFICATE`)
   - `ES_CA_CERTIFICATE=/path/to/es-ca.pem`
   The CLI automatically reads and base64-encodes certificate contents into the Spark job configuration so that executors trust internal endpoints without modifying cluster base images.
5. **Taxonomy LLM in Private Networks**:
   To generate high-quality topic labels in private/air-gapped networks, point the taxonomy pipeline to an internal on-premise watsonx.ai instance or private enterprise LLM endpoint (`LLM_PROVIDER=watsonx_ai`, `LLM_WATSONX_URL`, `LLM_WATSONX_API_KEY`, and `LLM_WATSONX_PROJECT_ID` or `LLM_WATSONX_SPACE_ID`).

For details on bundle verification, dependency resolution, platform constraints, and troubleshooting bundle errors, see "Bundles" in [`docs/operator-guide.md`](docs/operator-guide.md).

---

## Embedding Models & Retrieval Guidelines

The accelerator supports local embedding generation via **FastEmbed** (default: `intfloat/multilingual-e5-large`, 1024 dimensions).

### Using another model (for example BGE)

Any model in FastEmbed's supported list can be used. Upload its bundle, then name it at submit time; the vector dimension is read from FastEmbed. Set `--passage-prefix` for the model too (BGE v1.5 needs none, so pass an empty prefix):

```bash
uv run --env-file .env python scripts/bundles.py embedding-model --model BAAI/bge-small-en-v1.5 --upload
uv run --env-file .env python -m rag_accelerator.spark.spark_submit ingestion_pipeline \
  --index my-bge-index --embedding-model BAAI/bge-small-en-v1.5 \
  --app-args --passage-prefix "" --wait
```

Use a new index, because the dimension changes (384 for `bge-small-en-v1.5`), and embed queries with the same model. Full steps are in "Use another embedding model" in [`docs/operator-guide.md`](docs/operator-guide.md).

### Passage prefix for your embedding model

Some models, such as the default E5 embedding model, need a short text in front of every chunk. Set it with `--passage-prefix`:

- The default is `"passage: "`, which is right for the default E5 model.
- **If you use another embedding model, set `--passage-prefix` to that model's document prefix**, or to `""` if it needs none (`--app-args --passage-prefix ""`). Check the model card, for example `"search_document: "` for nomic.
- Search queries must use the matching query prefix (`"query: "` for E5). A wrong or missing prefix gives no error but lowers retrieval quality.

See "Passage prefix" in [`docs/operator-guide.md`](docs/operator-guide.md) for details.

> ⚠️ **Warning:** The prefix used at ingestion (`--passage-prefix`) and the prefix used when querying must belong to the same embedding model. If downstream agents embed raw user queries without the matching query prefix (e.g. `"query: "` for E5) against an index ingested with `--passage-prefix "passage: "`, or if `--passage-prefix` is left at the E5 default while ingesting with another model, the vectors will map into different geometric subspaces, resulting in **significant degradation of retrieval accuracy and recall**. For symmetric models (e.g., `BAAI/bge-m3` or `all-MiniLM-L6-v2`), pass `--passage-prefix ""` and add no prefix when querying.

### Elasticsearch Server-Side Embeddings

With `--store elasticsearch`, Elasticsearch can generate the embeddings instead of FastEmbed: pass the ID of a model deployed on the cluster with `--es-model-id` (or `ES_MODEL_ID`). Queries must then use the same model, and an index must not mix both embedding paths. Details, the index layout and troubleshooting are in [`docs/operator-guide.md`](docs/operator-guide.md) ("Elasticsearch server-side embeddings") and [`docs/RAG_index_layout.md`](docs/RAG_index_layout.md).

---

## Running Jobs

> 💡 **Development vs. Production Usage:**
> - **CLI Submission (`spark_submit`)**: Intended for **development, testing, and rapid prototyping** (e.g. testing chunking options, dry-running configurations, or verifying embeddings).
> - **watsonx.data UI Submission (Console / Projects)**: Recommended for **production deployments, scheduled jobs, and governed execution** inside watsonx.data. Use the `generate_parameters` command to generate the production-ready configuration and payload for the UI.

For comprehensive instructions on pipeline arguments, cluster resource sizing (`--executors`, `--executor-cores`, `--executor-memory`), performance tuning, and troubleshooting for both the Ingestion and Taxonomy pipelines, see [`docs/operator-guide.md`](docs/operator-guide.md).

### 1. Generate Parameters for Manual Job Submission

Format and print application URIs, arguments (TXT `key: value` format), Spark configuration (TXT `key=value` format), and the full Spark payload (JSON) for manual job entry:

```bash
uv run --env-file .env python -m rag_accelerator.spark.spark_submit generate_parameters ingestion_pipeline \
  --index my-index \
  --prefix docs/
```

For the taxonomy job, pass `taxonomy_pipeline` instead:

```bash
uv run --env-file .env python -m rag_accelerator.spark.spark_submit generate_parameters taxonomy_pipeline \
  --index my-index
```

Pipeline options go after the pipeline name. Add `--show-secrets` to print unredacted credentials for direct copy-pasting into the UI.

### 2. Submit Spark Jobs Interactively

Instead of submitting through the CLI, you can submit jobs interactively from the watsonx.data UI using the output of [step 1](#1-generate-parameters-for-manual-job-submission).

> **Prerequisite:** Run a job through the CLI at least once (a [dry run](#3-dry-run) is not enough) so that the required Python files and modules are uploaded to S3.

#### Option 1: watsonx.data console

Follow [Submitting a Spark application from the console](https://www.ibm.com/docs/en/watsonxdata/standard/2.3.x?topic=engine-submitting-spark-application-from-console):

1. Copy the complete payload from the **Spark Payload (JSON)** section of the step 1 output.
2. In the **Submit Spark application** view, select the **Payload** tab and paste the payload.
3. Switch to the **Inputs** tab and click **Import from payload +** in the upper right corner. This populates all parameters.
4. Click **Submit application** in the lower left corner.

#### Option 2: Analyze and process data with Spark in a watsonx.data project

Follow [Analyzing and processing data with Spark](https://www.ibm.com/docs/en/watsonxdata/premium/2.4.x?topic=data-analyzing-processing-spark):

1. Add an **Amazon S3** connection asset that points to your rag-accelerator bucket or folder.
2. Create an **Analyze and process data** asset and configure it as follows:
   - **Application executable**: Select the Python application in the `apps` folder of the rag-accelerator bucket or folder.
   - **Arguments**: Add the arguments from the step 1 output. Add each option and its value as separate arguments.
   - **Configuration properties**: Paste the contents of the **Spark Configuration (TXT key=value)** section of the step 1 output.
   - **Dependencies**: Select the rag-accelerator zip archive in the `apps` folder of the rag-accelerator bucket or folder.


### 3. End-to-End Ingestion (CPU)

Submit a job that converts documents, chunks text, generates embeddings, and writes to the vector store:

```bash
uv run --env-file .env python -m rag_accelerator.spark.spark_submit ingestion_pipeline \
  --index my-index \
  --prefix docs/ \
  --executors 2 \
  --executor-cores 10 \
  --threads 5 \
  --wait
```

Example for the `wx-docs` index on CPU:

```bash
uv run --env-file .env python -m rag_accelerator.spark.spark_submit ingestion_pipeline \
  --index wx-docs \
  --device cpu \
  --executors 2 \
  --executor-cores 10 \
  --threads 5 \
  --wait
```

Example with Elasticsearch generating the embeddings (`STORE=elasticsearch`):

```bash
uv run --env-file .env python -m rag_accelerator.spark.spark_submit ingestion_pipeline \
  --index wx-docs-es \
  --es-model-id .multilingual-e5-small \
  --executors 1 \
  --executor-cores 4 \
  --threads 4 \
  --wait
```

### 4. GPU-Accelerated Ingestion (CUDA)

Run the Docling conversion and the embedding on GPU nodes:

```bash
uv run --env-file .env python -m rag_accelerator.spark.spark_submit ingestion_pipeline \
  --index my-index \
  --prefix docs/ \
  --device cuda \
  --executors 5 \
  --executor-cores 5 \
  --threads 5 \
  --wait
```

Device flags:

- `--device cpu|cuda` sets the device of both steps and wins over the specific flags.
- `--convert-device cpu|cuda` and `--embedding-device cpu|cuda` set one step each. Without `--device`, a missing specific flag means `cpu`.
- `--device` together with a specific flag prints a warning and the specific flag is ignored. To put the steps on different devices, omit `--device` and pass both specific flags.
- The three flags are rejected in `--app-args`. With `--stage convert`, `--embedding-device cuda` is ignored with a warning.
- `--convert-gpu-batch` (default 64) sets the Docling layout and OCR batch size on the GPU path. The table batch stays at Docling's default.

**Behaviour change:** `--device cuda` used to put only the embedding on the GPU. It now also moves Docling to the GPU. To keep the old behaviour, pass `--embedding-device cuda`.

On the GPU, `--convert-device cuda` runs layout (ONNX Runtime CUDA provider), RapidOCR (ONNX Runtime on CUDA) and TableFormer (torch). TableFormer does not batch on the GPU. It needs the `torch-gpu` bundle: without it a cuda convert fails at start with `init_failed`. The speed gain is not measured yet. With a GPU conf each executor runs one converter, so stage convert on the GPU is not necessarily faster than on the CPU. Measure it on your documents.

### 5. Two-Step Workflow: Convert Once, Ingest from Markdown

For large document collections, decouple expensive Docling PDF conversion from downstream chunking and embedding:

```bash
# Step 1: Convert PDFs to S3 Markdown cache
uv run --env-file .env python -m rag_accelerator.spark.spark_submit ingestion_pipeline \
  --stage convert \
  --prefix docs/ \
  --suffix .pdf \
  --wait

# Step 2: Ingest from cached Markdown directly (fast re-chunking/embedding)
uv run --env-file .env python -m rag_accelerator.spark.spark_submit ingestion_pipeline \
  --index my-index \
  --prefix docs/ \
  --suffix .pdf \
  --from-markdown \
  --wait
```

### 6. Taxonomy Run

Build an LLM-labeled topic tree of an ingested corpus:

```bash
uv run --env-file .env python -m rag_accelerator.spark.spark_submit taxonomy_pipeline \
  --index my-index \
  --analytics-index my_analytics \
  --wait \
  --app-args --level document --max-levels 3
```

Example for the `wx-docs-schema-updated` index:

```bash
uv run --env-file .env python -m rag_accelerator.spark.spark_submit taxonomy_pipeline \
  --index wx-docs-schema-updated \
  --wait
```

Options, tuning and the report are described in [`docs/taxonomy.md`](docs/taxonomy.md).

### 7. Managing Applications

```bash
# Check application status
uv run --env-file .env python -m rag_accelerator.spark.spark_submit status <application_id>

# Follow a running application
uv run --env-file .env python -m rag_accelerator.spark.spark_submit wait <application_id>

# Cancel a running application
uv run --env-file .env python -m rag_accelerator.spark.spark_submit cancel <application_id>

# Inspect host conversion concurrency and metrics after a run
uv run --env-file .env python scripts/concurrency.py <run_id>
```

### 8. Verifying Pipeline Runs

Run the verification script `scripts/verify_pipeline.py` to validate vector store collections, document indexes, S3 artifacts, and analytics reports:

```bash
# Verify ingestion results (Milvus collection schema, chunk row counts, document index, sample data, and S3 report)
uv run --env-file .env python scripts/verify_pipeline.py ingestion --index my-index --run-id <run_id>

# Verify taxonomy results (S3 taxonomy report, summary text files, and analytics collection)
uv run --env-file .env python scripts/verify_pipeline.py taxonomy --index my-index --analytics-index my_analytics

# Verify both ingestion and taxonomy in a single report
uv run --env-file .env python scripts/verify_pipeline.py all --index my-index --analytics-index my_analytics --run-id <run_id>
```

For detailed guidance on monitoring application logs, interpreting driver reports, and debugging failed runs for both Spark pipelines, see "Reading the report" and "Troubleshooting" in [`docs/operator-guide.md`](docs/operator-guide.md).