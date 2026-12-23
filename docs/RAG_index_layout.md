# RAG Index Layout


## Data Types

|Data Type |Format                          | Milvus Data Type   | Elasticsearch Data Type|
|:---------|:-------------------------------|--------------------|------------------------|
|UUID      |8-4-4-4-12 hex pattern          |VARCHAR(34)         |keyword                 |
|HEX(32)   |32 byte (64 chars) hex string   |VARCHAR(64)         |keyword                 |
|HEX(48)   |48 byte (96 chars) hex string   |VARCHAR(96)         |keyword                 |
|ISOFORMAT |yyyy-mm-ddThh:mm:ss.nnnnnn+00:00|VARCHAR(64)         |date                    |
|STRING    |                                |VARCHAR(65535)      |text or keyword         |
|STRING(x) |                                |VARCHAR(x)          |keyword                 |
|INT       |                                |INT32               |integer                 |
|VECTOR    |                                |FLOAT_VECTOR        |dense_vector            |


## Transaction


### &lt;indexname&gt; (Corpus Index)


|Field                       | Data Type |Elasticsearch Data Type            |Scope    | Description                                   |
|:---------------------------|-----------|-----------------------------------|---------|-----------------------------------------------|
|id                          | UUID      |`_id` of the Elasticsearch document|         | chunk ID                                      |
|document_id                 | UUID      |keyword                            |         | document ID (foreign key `*-doc.document_id`) |
|title                       | STRING    |text (with `.keyword` subfield)    |         | chunk title (copy of `metadata.title`)        |
|document_url                | STRING    |keyword                            |         | document URL (copy of `metadata.document_url`)|
|text                        | STRING    |text                               |         | text chunk                                    |
|content_vector              | VECTOR    |dense_vector                       |Elasticsearch| text vector   |
|model_id                    | STRING    |text (with `.keyword` subfield)    |Elasticsearch| ID of the Elasticsearch model that computed `content_vector`; only with `--es-model-id` (added by the inference processor) |
|dense                       | VECTOR    |                                   |Milvus   | dense text vector                             |
|sparse                      | VECTOR    |                                   |Milvus   | sparse text vector (needed for hybrid search) |
|metadata.title              | STRING    |text (with `.keyword` subfield)    |         | chunk title                                   |
|metadata.page_number        | INT       |integer                            |         | page number in document                       |
|metadata.chunk_seq          | INT       |integer                            |         | chunk number                                  |
|metadata.document_url       | STRING    |keyword                            |         | document S3 URL (same as `*-doc` `metadata.filepath`) |



### &lt;indexname&gt;-doc Index

|Field                          | Data Type |Elasticsearch Data Type            |Scope    | Description                                   |
|:------------------------------|-----------|-----------------------------------|---------|-----------------------------------------------|
|document_id                    | UUID      |keyword (also `_id`)               |         | document ID                                   |
|chunk_count                    | INT       |integer                            |         | number of chunks                              |
|created_at                     | ISOFORMAT |date                               |         | creation timestamp                            |
|modified_at                    | ISOFORMAT |date                               |         | modification timestamp                        |
|status                         | STRING    |keyword                            |         | ingestion status (completed, failed)          |
|metadata.source_id             | HEX(32)   |keyword                            |         | document source id                            |
|metadata.source_system         | STRING    |keyword                            |         | source system name                            |
|metadata.title                 | STRING    |text                               |         | document title                                |
|metadata.doc_version           | STRING    |keyword                            |         | document version (etag)                       |
|metadata.filepath              | STRING    |keyword                            |         | document S3 URL (`https://<endpoint>/<bucket>/<key>`) |
|metadata.markdownfilepath      | STRING    |keyword                            |         | S3 URL of intermediary markdown file          |



### &lt;indexname&gt;-log Index

|Field                           |Item Field     | Data Type       |Scope    | Description                                      |
|:-------------------------------|:--------------|-----------------|---------|--------------------------------------------------|
|id                                             || UUID            |         | log entry ID                                     |
|query_type                                     || STRING          |         | type of request: `search` or `question`          |
|query                                          || STRING          |         | query                                            |
|response                                       || STRING          |         | response                                         |
|created_at                                     || ISOFORMAT       |         | creation timestamp                               |
|source_documents                               || ARRAY           |         |                                                  |
|^|page_content                                  | STRING          |         | document content                                 |
|^|metadata.id                                   | UUID            |         | document chunk ID (foreign key `<indexname>.id`) |
|^|metadata.chunk_seq                            | INT             |         | document chunk number                            |
|^|metadata.title                                | STRING          |         | document chunk title                             |
|^|metadata.source                               | STRING          |         |                                                  |
|^|metadata.category                             | STRING          |         |                                                  |
|^|metadata.document_url                         | STRING          |         | document URL                                     |
|^|metadata.score                                | FLOAT           |         | search score                                     |
|documents_hash                                 || HEX(48)         |         | hash based on source documents                   |
|extensions.client_info                         || ANY OPTIONAL    |         | info added by client                             |
|extensions.&lt;custom_field&gt;                || ANY OPTIONAL    |         | additional fields set by customization           |
|telemetry.elapsed_times.embedding_generation   || STRING OPTIONAL |         | elpased time breakdown                           |
|telemetry.elapsed_times.document_retrieval     || STRING OPTIONAL |         | ^                                                |
|telemetry.elapsed_times.check_for_logged_result|| STRING OPTIONAL |         | ^                                                |
|telemetry.elapsed_times.text_generation        || STRING OPTIONAL |         | ^                                                |
|telemetry.llm.latency.invocation_latency       || STRING OPTIONAL |         | LLM time consumption                             |
|telemetry.llm.latency.network_latency          || STRING OPTIONAL |         | ^                                                |
|telemetry.llm.token_usage.input_tokens         || INT OPTIONAL    |         | LLM resource consumption                         |
|telemetry.llm.token_usage.output_tokens        || INT OPTIONAL    |         | ^                                                |
|telemetry.llm.token_usage.total_tokens         || INT OPTIONAL    |         | ^                                                |
|telemetry.llm.token_usage.tokens_per_second    || FLOAT OPTIONAL  |         | ^                                                |
|telemetry.llm.token_usage.stop_reason          || STRING OPTIONAL |         | ^                                                |
|feedback                                       || ARRAY           |         | ^                                                |
|^|value                                         | INT             |         | feedback rating (0 ... 100)                      |
|^|comment                                       | STRING          |         | feedback comment                                 |
|^|timestamp                                     | ISOFORMAT       |         | creation timestamp                               |
|query_filter                                   || STRING          |         | query filter                                     |
|reuse.active                                   || STRING          |         | reuse status (`active`, `<query filter>`)        |
|reuse.count                                    || INT             |         | number of times result has been reused           |
|reuse.last_reuse_timestamp                     || ISOFORMAT       |         | last recently reuse timestamp                    |
|reuse.scope                                    || STRING          |         | kind of reuse (`all`, `generation`)              |
|query_vector                                   || VECTOR          |         | query vector                                     |



## Analytics 

### &lt;indexname&gt;-analytics Index (report type "kci")


|Field          | Data Type       |Scope    | Description                                           |
|:--------------|-----------------|---------|-------------------------------------------------------|
|id             | UUID            |         | report entry ID                                       |
|report_type    | STRING          |         | fixed value: `kci`                                    |
|version        | STRING          |         | incremental version value                             |
|generated_at   | ISOFORMAT       |         | report generation timestamp                           |
|status         | STRING          |         | report status (e.g. `success`)                        |
|data_path      | STRING          |         | S3 path to the full report data object                |

S3 report data object stored at `data_path`:

|Field                                   |Item Field                  | Data Type       |Scope    | Description                                             |
|:---------------------------------------|:---------------------------|-----------------|---------|-------------------------------------------------------- |
|metadata.index_name                     |                            | STRING          |         | index name                                              |
|metadata.report_type                    |                            | STRING          |         | fixed value: `kci`                                      |
|metadata.version                        |                            | STRING          |         | incremental version value                               |
|metadata.generated_at                   |                            | ISOFORMAT       |         | report generation timestamp                             |
|data.period_days                        |                            | INT             |         | analysis period in days                                 |
|data.total_recordings                   |                            | INT             |         | total number of recordings                              |
|data.analysis_mode                      |                            | STRING          |         | analysis mode (e.g. `hybrid`)                           |
|data.coverage_rate                      |                            | FLOAT           |         | coverage rate [0..1]                                    |
|data.corpus_relevance_enabled           |                            | BOOLEAN         |         | whether corpus relevance is enabled                     |
|data.topics                             |                            | ARRAY           |         | list of topic entries                                   |
|^                                       |topic_id                    | INT             |         | topic identifier                                        |
|^                                       |label                       | STRING          |         | topic label                                             |
|^                                       |popularity                  | INT             |         | topic popularity count                                  |
|^                                       |knowledge_coverage          | INT             |         | knowledge coverage score                                |
|^                                       |weighted_coverage           | INT             |         | weighted coverage score                                 |
|^                                       |gap_rate                    | FLOAT           |         | gap rate [0..1]                                         |
|^                                       |corpus_relevance.document_count | INT         |         | number of relevant documents                            |
|^                                       |corpus_relevance.avg_similarity | FLOAT       |         | average similarity [0..1]                               |
|^                                       |corpus_relevance.weighted_similarity | FLOAT  |         | weighted similarity score                               |
|^                                       |corpus_relevance.sample_doc_ids | ARRAY       |         | sample document UUIDs                                   |
|data.knowledge_gaps                     |                            | ARRAY           |         | list of knowledge gap entries                           |
|^                                       |gap_count                   | INT             |         | number of gaps                                          |
|^                                       |topic_id                    | INT             |         | related topic identifier                                |
|^                                       |topic_label                 | STRING          |         | related topic label                                     |
|^                                       |consolidated_concepts       | STRING          |         | consolidated gap concept description                    |
|data.duration_seconds                   |                            | FLOAT           |         | report generation duration in seconds                   |


## &lt;indexname&gt;-analytics Index (report type "feedback")


|Field          | Data Type       |Scope    | Description                                           |
|:--------------|-----------------|---------|-------------------------------------------------------|
|id             | UUID            |         | report entry ID                                       |
|report_type    | STRING          |         | fixed value: `feedback`                               |
|version        | STRING          |         | incremental version value                             |
|generated_at   | ISOFORMAT       |         | report generation timestamp                           |
|status         | STRING          |         | report status (e.g. `success`)                        |
|data_path      | STRING          |         | S3 path to the full report data object                |

S3 report data object stored at `data_path`:

|Field                                   |Item Field                  | Data Type       |Scope    | Description                                             |
|:---------------------------------------|:---------------------------|-----------------|---------|-------------------------------------------------------- |
|metadata.index_name                     |                            | STRING          |         | index name                                              |
|metadata.report_type                    |                            | STRING          |         | fixed value: `feedback`                                 |
|metadata.version                        |                            | STRING          |         | incremental version value                               |
|metadata.generated_at                   |                            | ISOFORMAT       |         | report generation timestamp                             |
|data.period_days                        |                            | INT             |         | analysis period in days                                 |
|data.total_interactions                 |                            | INT             |         | total number of feedback entries                        |
|data.positive_feedback                  |                            | INT             |         | number of positive feedback entries                     |
|data.negative_feedback                  |                            | INT             |         | number of negative feedback entries                     |
|data.topics                             |                            | ARRAY           |         | list of topics                                          |
|^                                       |topic_id                    | INT             |         | topic ID                                                |
|^                                       |label                       | STRING          |         | topic label                                             |
|^                                       |record_count                | INT             |         | number of records assigned by topic modelling           |
|^                                       |popularity                  | INT             |         | number of documents assigned to topic                   |
|^                                       |eval_rating.positive        | INT             |         | number of positive ratings                              |
|^                                       |eval_rating.negative        | INT             |         | number of negative ratings                              |
|^                                       |eval_rating.na              | INT             |         | number of unrated entries                               |
|^                                       |coverage                    | INT             |         | coverage score                                          |
|data.topic_detection.status             |                            | STRING          |         | topic detection status (e.g. `success`)                 |
|data.topic_detection.num_topics         |                            | INT             |         | number of detected topics                               |
|data.topic_detection.record_count       |                            | INT             |         | number of records processed                             |
|data.topic_detection.method             |                            | STRING          |         | detection method (e.g. `top2vec`)                       |


## &lt;indexname&gt;-analytics Index (report type "taxonomy")


|Field          | Data Type       |Scope    | Description                                           |
|:--------------|-----------------|---------|-------------------------------------------------------|
|id             | UUID            |         | report entry ID                                       |
|report_type    | STRING          |         | fixed value: `taxonomy`                               |
|report_version | STRING          |         | incremental version value                             |
|generated_at   | ISOFORMAT       |         | report generation timestamp                           |
|status         | STRING          |         | report status (e.g. `success`)                        |
|description    | STRING          |         | taxonomy description (for use by agents)              |
|data_path      | STRING          |         | S3 path to the full taxonomy data object              |

S3 taxonomy data object stored at `data_path`:

|Field                                   |Item Field                  | Data Type       |Scope    | Description                                             |
|:---------------------------------------|:---------------------------|-----------------|---------|-------------------------------------------------------- |
|metadata.index_name                     |                            | STRING          |         | index name                                              |
|metadata.report_type                    |                            | STRING          |         | fixed value: `taxonomy`                                 |
|metadata.report_version                 |                            | STRING          |         | incremental version value                               |
|metadata.generated_at                   |                            | ISOFORMAT       |         | report generation timestamp                             |
|data.taxonomy_total_chunks              |                            | INT             |         | total number of chunks in taxonomy                      |
|data.taxonomy_max_levels                |                            | INT             |         | maximum depth of taxonomy tree                          |
|data.taxonomy_nodes                     |                            | ARRAY           |         | list of taxonomy node entries                           |
|^                                       |node_id                     | STRING          |         | node identifier (e.g. `root.2.0`)                       |
|^                                       |level                       | INT             |         | depth level of node                                     |
|^                                       |theme_title                 | STRING          |         | node theme title                                        |
|^                                       |size                        | INT             |         | number of chunks in node                                |
|^                                       |keywords                    | ARRAY           |         | list of keywords for node                               |
|^                                       |parent_id                   | STRING          |         | parent node ID (empty string for root node)             |
|^                                       |source_ids                  | ARRAY           |         | list of document UUIDs                                  |
