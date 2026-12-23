# Taxonomy guide

How to run the taxonomy job on the watsonx.data Spark engine, configure it, tune it and read its report. Everything here comes from the code in `src/rag_accelerator/spark/`.

## Overview

The taxonomy job reads an ingested corpus back from the vector store, builds a labelled topic tree and saves the report the Portal reads.

| Step | Where |
| --- | --- |
| Count the corpus | driver |
| Scan the corpus in slices and fold chunks into one partial per document | executors |
| Collapse duplicates, sample, pool the vectors | driver |
| Build the tree (UMAP, k-means or HDBSCAN, keywords) | driver |
| Label the tree with the LLM and repair the labels | driver |
| Count every entry (accounting) and save the report | driver |

The `spark_submit` CLI zips the `rag_accelerator` package as `rag_accelerator_spark.zip`, uploads it with `taxonomy_pipeline_app.py` to `apps/` under the key prefix of `S3_APP_URL`, submits the application and optionally follows the run, the same way as for an ingestion run. Each executor reads one slice of the corpus (Milvus by primary-key range, Elasticsearch with a sliced scroll). `--slices` sets how many.

## Prerequisites

- Everything in the operator guide's prerequisites for the cluster, the S3 locations and the store.
- A corpus written by the ingestion job, in the same layout. The job computes no embeddings, so every chunk needs the vector the ingestion job stored.
- The CPU libs bundle in S3. The driver extracts it before it reads the store.
- A route from the driver to the LLM service (Amazon Bedrock, or IBM watsonx.ai and `https://iam.cloud.ibm.com` for its token). Only the driver calls the LLM, unless you pass `--no-llm`.

## Configuration

Cluster, S3 and store variables are the same as for ingestion (see the operator guide, "Configuration"). The LLM variables are read by `ClusterSettings.from_env` (`spark_submit/settings.py`). An empty value counts as unset.

| Variable | Required | Default | Meaning |
| --- | --- | --- | --- |
| `LLM_PROVIDER` | no | `bedrock` | LLM provider: `bedrock` or `watsonx_ai` |
| `LLM_MODEL_ID` | no | `openai.gpt-oss-120b-1:0` | Model id. Bedrock: model or inference profile id. watsonx.ai: required, for example `openai/gpt-oss-120b` (the Bedrock default id does not work there) |
| `LLM_REGION` | no | `us-east-1` | Bedrock region |
| `LLM_AWS_ACCESS_KEY_ID` | no | | AWS access key; goes together with the secret |
| `LLM_AWS_SECRET_ACCESS_KEY` | no | | AWS secret key |
| `LLM_AWS_SESSION_TOKEN` | no | | AWS session token |
| `LLM_WATSONX_URL` | with `watsonx_ai` | | watsonx.ai endpoint, for example `https://us-south.ml.cloud.ibm.com` |
| `LLM_WATSONX_API_KEY` | with `watsonx_ai` | | IBM Cloud API key |
| `LLM_WATSONX_PROJECT_ID` | one of the two | | watsonx.ai project; wins when the space is also set |
| `LLM_WATSONX_SPACE_ID` | one of the two | | watsonx.ai deployment space; not needed when the project id is set |

With no AWS key set the driver uses the default credential chain of boto3 (environment, instance or pod role). Bedrock is called through the Converse API.

Bedrock stays the default. To label with watsonx.ai set `LLM_PROVIDER=watsonx_ai` (or pass `--llm-provider watsonx_ai` to the driver) together with the model id, the URL, the API key and a project or space. The driver exchanges the API key for an IBM Cloud IAM token and calls `POST {url}/ml/v1/text/chat`. The `LLM_AWS_*` and `LLM_REGION` values are ignored then. A missing value fails the run at start, before the corpus is read.

The LLM settings reach the driver as `spark.taxonomy.llm_*` in the Spark conf. The printed payload shows keys, secrets and session tokens as `***`, the watsonx.ai API key included.

## Running

### Generating parameters for manual job submission

To generate configuration and arguments for a manual taxonomy job submission in the watsonx.data / CPD Spark UI:

```bash
uv run python -m rag_accelerator.spark.spark_submit generate_parameters taxonomy_pipeline --index my-index --analytics-index my_analytics
```

### Submit

```bash
uv run python -m rag_accelerator.spark.spark_submit taxonomy_pipeline --index my-index \
  --analytics-index my_analytics --dry-run
uv run python -m rag_accelerator.spark.spark_submit taxonomy_pipeline --index my-index \
  --analytics-index my_analytics --wait --app-args --level document --max-levels 3
uv run python -m rag_accelerator.spark.spark_submit {status,wait,cancel} <application id>
```

Run `--dry-run` first: it prints the redacted payload (conf and driver arguments) and stops before the upload and the submission.

`taxonomy_pipeline` options (defaults are those of `TaxonomyOptions` in `spark_submit/payload.py`):

| Option | Default | Meaning |
| --- | --- | --- |
| `--index` | none, required | corpus collection or index name. Milvus names have hyphens replaced by underscores |
| `--analytics-index` | none | also save the report into this collection or index |
| `--slices` | `8` | parallel scan slices of the corpus |
| `--app-name` | `rag-taxonomy-<index>` | `spark.app.name` |
| `--executors` | `2` | number of executors |
| `--executor-cores` | `2` | cores per executor |
| `--executor-memory` | `8g` | |
| `--driver-cores` | `4` | |
| `--driver-memory` | `16g` | |
| `--conf KEY=VALUE` | | extra Spark conf, repeatable; applied last, so it overrides anything the CLI sets |
| `--dry-run` | off | print the payload only |
| `--wait` | off | follow the run until it ends |
| `--poll` | `10.0` | seconds between polls |
| `--timeout` | none | seconds; the wait stops with an error, the application keeps running |
| `--app-args ...` | | driver flags passed through as they are; must be the last option |

Executors only scan, so they stay small. The driver holds the corpus and runs UMAP and clustering, so size it for the corpus. Put the resource options before `--app-args`: everything after it goes to the driver, which rejects options it does not know.

### Driver flags

Driver flags go after `--app-args`.

| Flag | Default | Meaning |
| --- | --- | --- |
| `--level` | `document` | `document` or `chunk` |
| `--sample-rate` | `1.0` | fraction of documents (document level) or chunks kept |
| `--domain-description` | inferred | domain text given to the labeling prompts; when unset the LLM infers it from the tree |
| `--hierarchy-method` | `kmeans` | `kmeans` or `hdbscan` |
| `--cluster-selection` | `leaf` | HDBSCAN selection, `leaf` or `eom` |
| `--max-levels`, `--max-branches` | `4`, `6` | tree depth and fan-out |
| `--min-cluster-size`, `--min-samples` | unset | HDBSCAN parameters |
| `--doc-size-limit` | `50000` | characters kept per document (per chunk in chunk mode) |
| `--min-document-threshold` | `20` | fall back to chunk level when fewer documents are found |
| `--no-llm` | off | label with keywords, make no LLM calls, needs no LLM settings |
| `--llm-provider` | `LLM_PROVIDER`, else `bedrock` | provider of the labeling model: `bedrock` or `watsonx_ai` |
| `--llm-max-tokens` | `512` | answer limit per labeling call |
| `--text-field`, `--vector-field`, `--document-id-field`, `--chunk-seq-field` | store layout | override the fields to read |

Field defaults follow the ingestion layout: Milvus reads `text`, `dense`, `document_id` and `metadata["chunk_seq"]` (a JSON subpath); Elasticsearch reads `text`, `content_vector`, `document_id` and `metadata.chunk_seq`. A corpus of another layout needs the overrides, for example `--vector-field custom_vector`. Chunks are grouped by `document_id`. The `source_ids` of the report hold the `document_id` values.

### Run id and report

`taxonomy_pipeline` creates one run id (the current time in seconds), passes it to the driver as `--run-id` and prints, after the submission:

```
application: <application id>
run id: <run id>
reports: s3://<output bucket>/<key prefix of S3_OUTPUT_URL>reports/<index>/taxonomy/
```

Following, status and cancel work as for ingestion (see the operator guide, "Follow, status, cancel").

## Vectors

The job embeds nothing: it pools the vectors the ingestion job stored. A collection without the vector field fails the run, and chunks without a usable vector are dropped.

The corpus must hold vectors of one model. Vectors of another dimension are ignored when the vectors of a document are pooled, and a mixed corpus gives a meaningless tree.

## Tuning

- The driver holds every document (text capped by `--doc-size-limit`, vector pooled), so its memory grows with the document count. Raise `--driver-memory` or lower `--sample-rate`.
- The executors send the scanned corpus to the driver, and `spark.driver.maxResultSize` caps the total size of those results. It defaults to `4g` for this job. If a run fails with `Total size of serialized results ... is bigger than spark.driver.maxResultSize`, raise it with `--conf spark.driver.maxResultSize=<size>` and keep it below `--driver-memory`.
- Chunk level collects every chunk on the driver.
- The labeler makes its LLM calls one after another, because a node's label depends on its siblings' labels. A large tree takes as long as the model needs. `--llm-max-tokens` limits each answer.

## Reading the report

- `s3://<output bucket>/<key prefix of S3_OUTPUT_URL>reports/<index>/taxonomy/taxonomy_<report_version>.json` is always written (to the output location, `S3_OUTPUT_URL`). `<report_version>` is a UTC timestamp formatted as `YYYYMMDD_HHMMSS`. The object has two parts:
  - `metadata`: `index_name`, `report_type` (`taxonomy`), `report_version` and `generated_at` (ISO 8601, UTC, microseconds).
  - `data`: `taxonomy_total_chunks`, `taxonomy_max_levels` and `taxonomy_nodes`. Each node has `node_id`, `level`, `theme_title`, `size`, `keywords`, `parent_id` (empty for the root) and `source_ids` (source document ids).
- `s3://<output bucket>/<key prefix of S3_OUTPUT_URL>reports/<index>/taxonomy/taxonomy_description_<report_version>.txt` is written together with the report. It holds the same text as the `description` of the stored record: the topic tree followed by one `Keywords:` line with up to 20 merged keywords.
- Both files are automatically promoted to `s3://<output bucket>/<key prefix of S3_OUTPUT_URL>reports/<index>/taxonomy/latest_taxonomy.json` and `latest_taxonomy.txt` via server-side copy.
- With `--analytics-index` a record that points to the S3 object is also saved into that collection (Milvus, created when missing) or index (Elasticsearch). It holds `id` (a UUID), `report_type` (`taxonomy`), `report_version`, `generated_at`, `status` (`success`), `description` and `data_path` (the `s3://` URI of the report).
- The data is written first and the record last. Readers only look up the record, so it is the commit point: the report and the description are uploaded to S3 first, under keys that carry the run's timestamp, and the record is stored only after both uploads succeeded. A failed S3 upload stores no record. A failed store write fails the run and leaves the two S3 objects without a record that points to them; they are harmless and can be removed with an S3 lifecycle rule or by hand.
- An existing analytics collection created with an earlier schema has to be dropped or recreated: the record has different fields.

The driver prints one JSON line with `index`, `unit`, `total_chunks`, `total_documents`, `nodes`, `leaves`, `unassigned`, `reconciled`, `root_theme`, `seconds`, `report`, `description` (the `s3://` URI of the description file) and, with `--analytics-index`, `stored`. It exits with 1 when `reconciled` is false, that is, when the loaded entries, the leaf sizes, the unassigned entries and the loader counts do not add up.

### Verification check

To quickly verify the generated taxonomy report JSON and description file in S3, inspect the tree structure, and verify the analytics collection/index record in Milvus or Elasticsearch:

```bash
uv run python scripts/verify_pipeline.py taxonomy --index my-index --analytics-index my_analytics
```

Options:
- `--index <name>`: corpus collection or index name (required)
- `--analytics-index <name>`: analytics collection or index name
- `--version <timestamp>`: specific report version `YYYYMMDD_HHMMSS` (defaults to `latest_taxonomy.json`)
- `--store {milvus,elasticsearch}`: vector store type (defaults to `STORE` environment variable or `milvus`)
- `--max-nodes <n>`: maximum top-level branches to preview in tree structure (default 5)
- `--json`: output structured check results in JSON

To verify both the ingested vector corpus and the generated taxonomy in one call:

```bash
uv run python scripts/verify_pipeline.py all --index my-index --analytics-index my_analytics --run-id <ingestion_run_id>
```

## Troubleshooting

- `=== DRIVER CRASH ===` in the driver log: the traceback follows it. The cluster's failure answer does not carry it, so read the driver log.
- `corpus '<index>' is empty`: the collection or index has no rows. Ingest documents first.
- Collection not found: check `--index`. Milvus names have hyphens replaced by underscores.
- Keyword titles such as one-word labels in a run with an LLM: every labeling call failed and the labeler fell back to keywords. Check the driver log, `LLM_MODEL_ID` and the credentials: `LLM_REGION` and the AWS keys for Bedrock, `LLM_WATSONX_URL`, the API key and the project or space for watsonx.ai.
- A resource option after `--app-args`: the driver exits with a usage error. Move it before `--app-args`.
- `--store elasticsearch` creates the analytics index with standard property mappings (`id`, `report_type`, `report_version`, `generated_at`, `status`, `description`, `data_path`) if it does not exist.
