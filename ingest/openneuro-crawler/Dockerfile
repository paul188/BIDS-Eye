FROM python:3.12-slim

WORKDIR /app

COPY BIDS-SQL/  /app/BIDS-SQL/
COPY ingest/openneuro-crawler/ /app/crawler/
# For the post-crawl steps (post_crawl.py): dataset descriptions, README
# profiles and word forms import the backend's code, the shared LLM client and
# the vocabulary (also read by remote/participant_codes.py). All of backend/:
# a module missing here would only be logged and its step skipped
# (backend/tests/ingest/test_crawler_image.py). Editable installs, as in the
# backend image: the modules read the YAML and JSON files next to them.
COPY backend/ /app/backend/
COPY constraints.txt /app/constraints.txt

# Every pip call is constrained to the pinned versions in constraints.txt, as
# in the backend image. Before, BIDS-SQL and the crawler were installed without
# it and pulled whatever was newest (botocore, aiobotocore, s3fs, fsspec).
ENV PIP_CONSTRAINT=/app/constraints.txt

RUN pip install --no-cache-dir -e /app/BIDS-SQL && \
    pip install --no-cache-dir -e /app/backend/vocabulary && \
    pip install --no-cache-dir -e /app/crawler && \
    pip install --no-cache-dir google-genai sqlglot bidsschematools
# sqlglot: services/indexing/dataset_description.py and the sources it reads
# build their SQL with it; without it both post-crawl LLM steps are skipped.
# bidsschematools: the sidecar keys the search compares
# (services/schema/sidecar_fields.py), for the sidecar_values step.

WORKDIR /app/crawler

CMD ["python", "crawler_service.py"]
