# Précis backend

The RAG service behind Précis, a news-analysis app for
civil-services aspirants. It ingests newspaper clippings, groups them into
**events** tagged with 16 syllabus topics, and serves Claude-written
analysis, story tracing, "ask the sources" answers and quizzes. Every output
is grounded **only** in the clippings of the period the reader picked.

It reuses the stack of
[Newspaper_ingestion](https://github.com/apkeng/Newspaper_ingestion): the
same local embedding model, Chroma as the vector store, and Claude with
schema-enforced JSON output.

## How it works

```
e-paper PDF (whole edition) --> per page: Claude splits into articles (news / opinion kept)
        |                                         |
        +-----------------------------------------+--> one clipping per article
clipping (JSON or PDF) --> chunk --> local embeddings --> Chroma `clippings`
        |
        +--> nearest events (Chroma `events`, ±10 days) --> Claude: topics + same event or new?
                                                                  |
                                                    SQLite: clipping -> event, event topics

reader --> /events?from&to&topics          list events in a period
       --> /events/{id}                    Claude analysis, citing sources [n]   (cached)
       --> /events/{id}/ask                retrieve passages in period -> Claude answer
       --> /events/{id}/trace              related events (Claude-judged links + shared topics),
                                           day-by-day coverage, how each paper framed it
       --> /quizzes                        Claude drafts questions from the period's clippings
```

| Stage | Tool | Cost |
|---|---|---|
| PDF text extraction | `pypdf` | Free |
| Chunking | `app/chunking.py` (from Newspaper_ingestion) | Free |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) | Free, local CPU |
| Vector database | `chromadb` (embedded, on disk) | Free |
| Records & caches | SQLite (stdlib), beside the Chroma dir | Free |
| LLM | Claude API (`claude-opus-5`, same as Newspaper_ingestion) | Paid, per token |

**Events.** When a clipping arrives, its nearest existing events from the
surrounding days are shown to Claude with the clipping. Claude tags the
syllabus topics, then either picks the event the clipping reports on or
starts a new one with a neutral headline. Clippings that touch none of the 14
topics are kept as `off_syllabus` and never appear in the app.

**Whole editions.** `POST /editions/pdf` takes a full day's e-paper. Text
extraction and cleanup were checked on an 18-page edition of The Hindu
International; the Claude splitting step has not yet been run against a
real edition. pypdf's text comes out in column
order with ligature glyphs (`/f_i`, `ﬀ`) and words hyphenated across lines.
`app/text_cleanup.py` repairs those, then one Claude call per page splits it
into articles. Claude returns each article's text verbatim and labels it
news, opinion or other. Adverts, indexes, sport and entertainment are dropped
before any tagging cost. A story continued on another page becomes two
clippings, which the event matcher joins into one event. A full edition costs
roughly 65k input and up to ~50k output tokens to split, plus a small tagging
call per article: about $2 on `claude-opus-5`.

**Who can ingest.** Ingestion is internal-only. The Précis admin panel
(`/admin` in the frontend) signs people in with Google through Firebase
Authentication. The backend verifies the Firebase ID token and accepts only
verified emails on `ADMIN_EMAIL_DOMAIN` (`apokryfon.com`); other Google
accounts get a 403. Each edition records who uploaded it. Scripts use the
`X-API-Key` header with `INGEST_API_KEY` instead, and those uploads are
recorded as `api-key`. Requests with neither are refused. The event list
(headlines) stays open; an event's analysis and chronology need a signed-in
reader (any account, no subscription).

**Paid quizzes.** Quizzes need a signed-in reader (any Google or
email + password account in the same Firebase project) with paid access;
internal users always have it. There is no payment gateway: the app shows the
reader a UPI QR code (`GET /account/payment`) for `SUBSCRIPTION_PRICE_INR` with
a 6-character reference in the payment note; after paying they press *I've
paid* (`POST /account/confirm-payment`, which only records it, no email). An
admin matches the payment by
that reference and, in the admin panel's Subscribers tab, grants
`SUBSCRIPTION_DAYS` of access, which also emails the reader a sign-in link.
Without access, quiz endpoints answer `402`.

**Caching.** Event analysis, paper framing, the per-event practice quiz and
event-to-event link verdicts are stored after the first request. When a new
clipping joins an event, that event's cached outputs are cleared so they're
regenerated from the fuller set of sources.

**Short quizzes, not padded ones.** Claude is told to write *up to* the
requested number of questions and to stop when the material runs out.
Questions that cite another event's clipping, use a topic the event doesn't
carry, or don't have exactly four options are dropped. The response includes
`requested` so the UI can say the quiz came out shorter than asked.

**Refusal fallbacks.** Calls opt into Claude's server-side fallback
(`fallbacks: "default"`, beta `server-side-fallback-2026-07-01`). If a safety
classifier declines a request, which can happen on hard news such as
attacks or security incidents, the API re-runs it on Anthropic's
recommended fallback model instead of failing.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...   # or `ant auth login` once
uvicorn app.main:app --reload
```

The first call that touches embeddings downloads `all-MiniLM-L6-v2` (~90MB)
from Hugging Face and caches it.

Load the sample clippings (the placeholder stories from the design):

```bash
python scripts/seed_sample.py
```

Ingest a real e-paper edition:

```bash
python scripts/ingest_edition.py th_international_01_10_2026.pdf "The Hindu" 2026-10-01
```

Or with Docker: `docker compose up --build` (pass `ANTHROPIC_API_KEY`).

## Configuration

All via environment variables (see `app/config.py`):

| Variable | Default | Meaning |
|---|---|---|
| `ANTHROPIC_MODEL` | `claude-opus-5` | Claude model |
| `ANTHROPIC_MAX_TOKENS` | `16000` | Max output tokens per call |
| `ANTHROPIC_API_KEY` | *(unset)* | Claude API key (or `ant auth login`) |
| `ANTHROPIC_WORKSPACE_ID` | *(unset)* | Only for keys not scoped to a workspace |
| `EMBEDDING_MODEL_NAME` | `sentence-transformers/all-MiniLM-L6-v2` | Local embedding model |
| `CHROMA_PERSIST_DIR` | `./data/chroma` | Vector store location |
| `SQLITE_PATH` | `<chroma dir>/../precis.db` | Records and caches |
| `INGEST_API_KEY` | *(unset)* | Key for ingestion scripts (`X-API-Key`); unset means only signed-in admins can ingest |
| `FIREBASE_PROJECT_ID` | `newsdigest-9fd33` | Firebase project the admin panel signs in with; must match the frontend's |
| `ADMIN_EMAIL_DOMAIN` | `apokryfon.com` | Verified emails on this domain are admins |
| `UPI_VPA` / `UPI_PAYEE_NAME` | *(unset)* / `Apokryfon` | UPI ID payments go to; unset means *Confirm payment* is refused (`503`) |
| `SUBSCRIPTION_PRICE_INR` / `SUBSCRIPTION_DAYS` | `250` / `30` | Price and length of one subscription period |
| `RESEND_API_KEY` | *(unset)* | Resend key for the payment and login emails |
| `MAIL_FROM` | `Truesight <support@truesight.community>` | Sender; its domain must be verified in Resend |
| `APP_URL` | `https://reader-nine-sigma.vercel.app` | Reader app, linked from the emails |
| `CORS_ALLOWED_ORIGINS` | `http://localhost:5173` | Comma-separated browser origins |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1500` / `200` | Chunking (characters) |
| `DEFAULT_TOP_K` | `8` | Passages retrieved for "ask the sources" |
| `EVENT_MATCH_CANDIDATES` / `EVENT_MATCH_WINDOW_DAYS` | `5` / `10` | Events shown to Claude when filing a clipping |
| `TRACE_CANDIDATES` | `8` | Similar events checked for a direct link |
| `QUIZ_MAX_EVENTS` / `QUIZ_CLIPPINGS_PER_EVENT` | `24` / `2` | Material sent per quiz |
| `EXCERPT_CHARS` | `2400` | Max characters of each clipping sent to Claude |
| `TRACE_MAX_DAYS` | `120` | Longest period the coverage chart covers |

## API

JSON field names are camelCase. Dates are `YYYY-MM-DD`. 🔒 needs an
internal sign-in (`Authorization: Bearer <Firebase ID token>`) or
`X-API-Key`; 🛡 needs an internal sign-in; 👤 needs any sign-in; 💳 needs
a sign-in with quiz access (`402` without).

| Method & path | Purpose |
|---|---|
| `GET /topics` | The 16 topics (id, name, short label, exam paper), question formats, difficulties |
| `GET /stats` | Papers indexed, clippings this month, last ingest time |
| `POST /clippings` | 🔒 Ingest `{paper, date, page?, title, text}`. Returns `202` with `status: "processing"` |
| `POST /clippings/pdf` | 🔒 Same, as multipart (`file`, `paper`, `date`, `title`, `page?`) |
| `POST /editions/pdf` | 🔒 Whole e-paper as multipart (`file`, `paper`, `date`). Returns `202`; split into articles in the background |
| `GET /editions/{id}` | 🔒 Progress: `pages`, `pagesDone`, `status`, clippings by status, `events` formed |
| `GET /clippings/{id}` | Status: `processing` / `ready` / `off_syllabus` / `failed` and its `eventId` |
| `GET /admin/me` | 🛡 The signed-in admin's email (the panel's access check) |
| `GET /admin/editions?limit=50` | 🛡 Recent editions with progress and uploader, plus known paper names |
| `GET /admin/editions/{id}/articles` | 🛡 An edition's articles: page, headline, status, the event each joined |
| `GET /admin/subscribers` | 🛡 Reader accounts with payment/access status, plus `counts` (`accounts`, `paymentConfirmed`, `awaitingActivation`, `active`) |
| `POST /admin/subscribers/{uid}/login-email` | 🛡 `{days}`: add `days` of access (default 30; `0` only resends) and email the reader a sign-in link |
| `GET /account` | 👤 The reader's account (created on first call): `status` `new` / `payment_pending` / `active` / `expired`, `quizAccess`, `accessUntil`, `ref` |
| `GET /account/payment` | 👤 `upiUri`, `qrPng` (PNG data URL), `upiId`, `payeeName`, `amountInr`, `days`, `ref` for the payment screen |
| `POST /account/confirm-payment` | 👤 The reader says they've paid: records it (no email); returns the account |
| `GET /account/clippings` | 👤 "My clippings": the events this reader saved, newest first, each with `note`, `savedAt`, `updatedAt` |
| `PUT /account/clippings/{eventId}` | 👤 Save an event, or set its note (`{"note": "..."}`, up to 5000 characters; leave it out to keep the note) |
| `DELETE /account/clippings/{eventId}` | 👤 Remove a saved event; returns those left |
| `GET /events?from&to&topics=a,b&q&limit&offset` | Events in the period, gzip-compressed. Omit `topics` for all, or pass it empty for none; `q` keeps events whose title or summary has every word; `limit`/`offset` page them. `total` and `clippingCount` cover every match; `topicCounts` the whole period (with `q`) |
| `GET /events/{id}` | 👤 Event with numbered `sources` and `analysis` (`whatHappened`, `whyItMatters` with `[n]` citations, `prelimsFacts`, `gsPaper`, `mainsQuestion`, `timeline`) |
| `GET /events/{id}/trace?from&to` | 👤 `days` (clippings per day on the story and on related events), `related` (`kind: "direct" \| "theme"` and a reason), `outsideCount` / `outsideRange` (direct links outside the period), `framing` per paper |
| `GET /events/{id}/quiz` | 💳 Three-question practice quiz for one event |
| `POST /quizzes` | 💳 `{from, to, topics, formats, length, difficulty, eventIds?}` → `{questions, requested}` |

Errors: `404` for an unknown id, `409` when a quiz has no material, `422`
for bad input, `502` when Claude fails or its output doesn't validate.

Example:

```bash
curl -X POST localhost:8000/clippings -H 'Content-Type: application/json' -d '{
  "paper": "The Courier", "date": "2026-09-28", "page": 1,
  "title": "Cyclone makes landfall in Odisha",
  "text": "The storm crossed the coast near Paradip ..."
}'
curl 'localhost:8000/events?from=2026-09-01&to=2026-09-30&topics=geo,envsec'
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use a fake embedding function and a fake Claude, so they run
offline with no model download and no API key.

## Known limitations

- Scanned or image-only PDFs aren't OCR'd.
- Page splitting relies on PDF text order. A layout that interleaves two
  stories line by line can merge or split them; the e-paper checked here
  extracts column by column.
- Event matching only looks ±`EVENT_MATCH_WINDOW_DAYS` around a clipping's
  date, so a story that resurfaces weeks later starts a new event. The trace
  screen still links the two through Claude's direct-link check.
- Ingestion runs as an in-process background task. A restart mid-ingest
  leaves that clipping `processing`; re-post it.
- There is no per-user data for readers. Clippings are shared by every
  reader; only ingestion and the admin endpoints are protected.
- Admin access is all-or-nothing by email domain. There are no roles yet,
  so anyone on the domain can ingest.
