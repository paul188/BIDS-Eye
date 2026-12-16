# BIDS-Eye API

The search API that the web page at <https://bidseye.xyz> uses. It is open to
other clients under the same limits. Base address: `https://bidseye.xyz/api`.
All requests and answers are JSON.

The API has no version number yet. Fields may be added, and the fields marked
"for debugging" below may change or go without notice.

## Access

Searching needs no account. A client that is not signed in is a guest and is
counted by its network address.

There are no API keys. Signing in works only in a browser, through GitHub, and
sets a session cookie; it gives a user their own daily count instead of the
address's, and the saved-search routes below. A signed-in `POST` must also send
the `bids_eye_csrf` cookie's value in the `x-csrftoken` header. A guest request
needs neither cookie nor header.

Questions are sent to language-model providers to be translated into a
database query. See the privacy notice on the site before sending personal
data in a question.

## Limits

| Request | Limit |
|---|---|
| `POST /api/query` | 10 per minute and 20 per UTC day, per signed-in user or per guest address |
| `POST /api/query`, all guests together | 300 per UTC day |
| `GET /api/query/{query_id}` | 60 per minute |
| Saved searches, `GET /api/auth/me`, `GET /api/catalogue` | 120 per minute |

The day counts start again at 00:00 UTC. A refused request counts against
nothing. A question that someone else is searching for at the same moment
shares that search's answer but still counts.

A request over a limit gets status 429, a `Retry-After` header in seconds, and
this body:

```json
{
  "detail": {
    "code": "rate_limit_exceeded",
    "category": "search",
    "window": "day",
    "limit": 20,
    "retry_after": "2026-12-11T00:00:00+00:00",
    "guest": true,
    "shared": false
  }
}
```

`shared` is true when the limit for all guests together was reached.

For more than 20 searches a day, for example to evaluate the search, write to
the maintainers instead of spreading requests over addresses.

## Search

### `POST /api/query`

Ask a question in plain language.

```bash
curl -X POST https://bidseye.xyz/api/query \
  -H 'Content-Type: application/json' \
  -d '{"question": "EEG datasets with a resting-state task in children"}'
```

Body: `question`, a string of 1 to 2000 characters after surrounding
whitespace is removed.

A search can take up to a minute, because a language model reads the question.
Set the client's timeout to at least 120 seconds.

Answer:

```json
{
  "answer": {
    "message": "…",
    "filters": [ … ],
    "datasets": [ … ],
    "query_id": "3f2a…",
    "total": 57,
    "page": 1,
    "page_size": 20,
    "has_more": true,
    "translation": { … }
  },
  "history_id": null
}
```

| Field | Meaning |
|---|---|
| `message` | One sentence for the reader about the result. |
| `filters` | How the question was understood, one entry per condition (below). Empty when the query has no readable conditions. |
| `datasets` | The first 20 matching datasets, best first (below). |
| `query_id` | Names this search for 30 minutes, for fetching further pages. |
| `total` | Number of matching datasets. |
| `page`, `page_size`, `has_more` | Position in the result. |
| `translation` | For debugging: the SQL that ran (`sql`, `params`), `explanation`, `self_corrected`, ranking inputs, `value_fixes`. Not a stable part of the API. |
| `history_id` | Id of the saved search, for a signed-in user who turned saving on; otherwise `null`. |

### `GET /api/query/{query_id}`

Another page of a search. It runs no language model and does not count as a
search.

```bash
curl 'https://bidseye.xyz/api/query/3f2a…?page=2&page_size=100'
```

| Parameter | Default | Range |
|---|---|---|
| `page` | 1 | from 1 |
| `page_size` | 20 | 1 to 100; larger values are read as 100 |

The answer is the `answer` object of `POST /api/query`, without the outer
wrapper.

A `query_id` lasts 30 minutes, or less when the server restarts or more than
500 searches are open. After that the request gets status 410; ask the
question again.

### `GET /api/catalogue`

What the search covers: `datasets`, the number of OpenNeuro datasets without
those removed or deprecated there, and `last_updated`, the UTC day a dataset
was last read from OpenNeuro (`"2026-12-04"`, or `null`). Open to everyone.

### A dataset

| Field | Meaning |
|---|---|
| `id` | BIDS-Eye's own id (UUID). |
| `name` | Title. |
| `accession_id` | The archive's id, for example `ds004015`. |
| `source_type` | The archive, for example `openneuro`. |
| `remote_url` | Address of the dataset at the archive. |
| `bids_version`, `dataset_type`, `validation_status` | As recorded in the dataset. |
| `authors`, `institutions` | Lists of names. |
| `description_text` | The dataset's description. |
| `subject_count` | Number of participants. |
| `participant_summary` | `total`, `female`, `male`, `age_min`, `age_max`, and `diagnoses` (value to number of participants). |
| `snippet` | A passage of the README: the part that matches the question's words, else its start. Matched words stand between `⟦` and `⟧`. |
| `generated_summary` | Two or three sentences written by a language model, only where the README is thin. |
| `linked_paper` | The dataset's paper: `title`, `year`, `url`, `relation` (`reports` or `larger_sample`), `relation_label`. |
| `match_reasons` | Why the dataset matched, for conditions that can match in several ways, for example "Age: 12 of 40 participants aged 4–23 months". |
| `deprecated_reason` | Set when the dataset is gone from its archive or marked deprecated there. |
| `license` | What the uploader's License field says: `label` (for example `CC BY 4.0`, `not stated` or `other terms`), `meaning` in plain words, and `url` of the license or `null`. |
| `uncertain_level`, `uncertain_reasons` | 1 = probably relevant, 2 = possibly relevant, with the reason (for example "ages not recorded"); 0 or `null` = every condition confirmed. |

Any field except `id`, `name`, `dataset_type`, `source_type` and
`match_reasons` can be `null`.

### A filter

One condition of the question as the search understood it.

| Field | Meaning |
|---|---|
| `id` | Position in the query: `w0` a WHERE condition, `h0` HAVING, `o0` ORDER BY, `w0n` the meanings a topic excludes. |
| `kind` | `diagnosis`, `modality`, `task`, `age`, `sex`, `subjects`, `count`, `text`, `topic`, `sense`, `column`, `sort` or `other`. |
| `field` | What the condition is about, for example "Diagnosis". |
| `label` | The value asked for, for example "Parkinson's disease". |
| `negated` | True when datasets must not match. |
| `text_words` | Words also searched in the dataset's text. A `text` filter is only these. |
| `detail` | A longer description. |
| `values`, `shown` | For a label that lists values: all of them, and how many the label shows. |

A condition that appears as `text` was searched as words in the title,
labels, description, README, README summaries and linked papers, not in a
structured field. Check the
filters before relying on a result: a field name such as `EEGReference`
written as a plain word is searched as text, and the text does not include
sidecar files.

## Saved searches

For signed-in users only; each route acts on the user's own entries.

| Route | Does |
|---|---|
| `GET /api/history` | `enabled`, `retention_days`, and `entries`, newest first. |
| `PUT /api/history/enabled` | Body `{"enabled": true}` or `false`. Turning it off deletes every saved search. |
| `GET /api/history/{id}` | One saved search as it was answered. |
| `DELETE /api/history/{id}` | Deletes it; status 204. |

## Sign-in

| Route | Does |
|---|---|
| `GET /api/auth/github` | Redirects the browser to GitHub. |
| `GET /api/auth/github/callback` | Finishes the sign-in, sets the session cookie, redirects to the page. |
| `POST /api/auth/logout` | Ends the session. |
| `GET /api/auth/me` | The signed-in user's GitHub login; 401 for a guest. |

## Errors

Every error has the body `{"detail": …}`; `detail` is a sentence, except for
429 (above) and 422.

| Status | Meaning |
|---|---|
| 401 | Not signed in, on a route that needs it. |
| 409 | Saving searches needs a fresh sign-in. |
| 410 | The `query_id` has expired. |
| 422 | The body or a parameter is invalid, for example an empty question. `detail` lists the faults. |
| 429 | A limit is reached. |
| 503 | The search is busy; try again in a minute. |
| 500 | Anything else. |

Every answer carries an `X-Request-ID` header. Quote it when reporting a
problem.

## Running locally

The backend alone also serves FastAPI's generated reference at `/docs` and
`/openapi.json`, and `GET /health`. The public site does not pass these three
through. Guest search is off unless `GUEST_SEARCH` is set; the limits are
`DAILY_MESSAGE_LIMIT` and `GUEST_DAILY_SEARCH_LIMIT_ALL`
(`backend/config/settings.py`, `backend/security/rate_limits.py`).
