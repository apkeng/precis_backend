"""FastAPI app for Précis: ingest newspaper clippings into events, then serve
event analysis, story tracing and quizzes - all grounded in the clippings of
the period the reader picked.

Routes that may have to wait on Claude run in their own thread pool
(`_claude_route`), so a queue of slow Claude calls never holds up cheap reads
such as the event list. Ingestion pre-generates each event's outputs (see
app/pregenerate.py), so those routes are usually just reading the cache."""
from __future__ import annotations

import functools
import re
from contextlib import asynccontextmanager
from typing import Callable, TypeVar

import anyio
import anyio.to_thread
from datetime import date

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

from app import analysis, mailer, ocr, payments, quiz, store
from app.auth import Caller, Reader, require_admin, require_ingest_access, require_quiz_access, require_reader
from app.config import settings
from app.editions import process_edition
from app.embeddings import LocalEmbeddingFunction
from app.ingestion import process_clipping
from app.llm import LLMGenerationError, SchemaValidationError
from app.pregenerate import prepare_events
from app.pdf_processor import EmptyPdfError, is_supported_upload, load_pages
from app.text_cleanup import clean_extracted_text
from app.schemas import (
    AccountOut,
    PaymentOut,
    AdminSubscribers,
    AdminArticles,
    AdminEditions,
    AdminMe,
    LoginEmailIn,
    ClippingIn,
    ClippingOut,
    EditionOut,
    EventDetail,
    EventListResponse,
    EventSummary,
    QuizIn,
    QuizResponse,
    SavedEventIn,
    SavedEventOut,
    SavedEventsResponse,
    StatsResponse,
    SubscriberCounts,
    SubscriberOut,
    TopicsResponse,
    TraceResponse,
)
from app.topics import DIFFICULTIES, QUESTION_FORMATS, TOPIC_IDS, TOPICS


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Load the embedding model (and the scikit-learn it pulls in) once, before
    # serving. Loaded lazily inside a background ingest instead, a one-off
    # import failure - e.g. Windows Application Control blocking a DLL - leaves
    # a half-imported module behind and every later clipping fails with it.
    LocalEmbeddingFunction()(["warm-up"])
    yield


app = FastAPI(
    lifespan=lifespan,
    title="Précis backend",
    description=(
        "Newspaper clippings grouped into syllabus-tagged events, with "
        "Claude-written analysis and quizzes grounded in those clippings."
    ),
    version="0.1.0",
)

_T = TypeVar("_T")
_claude_limiter: anyio.CapacityLimiter | None = None


async def _claude_route(fn: Callable[..., _T], *args) -> _T:
    """Run `fn(*args)` - sync code that may call Claude - in the thread pool
    kept for such work. Waiting for a free thread there costs no thread."""
    global _claude_limiter
    if _claude_limiter is None:
        _claude_limiter = anyio.CapacityLimiter(settings.claude_route_threads)
    return await anyio.to_thread.run_sync(functools.partial(fn, *args), limiter=_claude_limiter)


# Event lists over a long period run to hundreds of KB of JSON, and the
# backend's uplink is slow: compressed, they shrink several times over.
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_allowed_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(LLMGenerationError)
@app.exception_handler(SchemaValidationError)
def llm_error_handler(_request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=502, content={"detail": str(exc)})


@app.exception_handler(mailer.MailError)
def mail_error_handler(_request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=502, content={"detail": str(exc)})


@app.exception_handler(payments.PaymentsNotConfigured)
def payments_unconfigured_handler(_request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(ValueError)
def value_error_handler(_request, exc: ValueError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


def _date_param(value: str, name: str) -> str:
    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"{name} must be YYYY-MM-DD.") from exc
    return value


def _event_or_404(event_id: str) -> store.Event:
    try:
        return store.get_event(event_id)
    except store.NotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"No event with id {event_id!r}.") from exc


def _summary(e: store.Event) -> EventSummary:
    return EventSummary(
        id=e.id,
        date=e.date,
        title=e.title,
        dek=e.dek,
        topics=e.topics,
        clipping_count=e.clipping_count,
        paper_count=e.paper_count,
    )


def _excerpt(text: str, limit: int = 280) -> str:
    """The clipping's opening sentence or two, cut at a word boundary."""
    text = " ".join(text.split())
    sentences = re.split(r"(?<=[.!?])\s+", text)
    out = sentences[0]
    if len(sentences) > 1 and len(out) + len(sentences[1]) < limit:
        out += " " + sentences[1]
    if len(out) > limit:
        out = out[:limit].rsplit(" ", 1)[0] + "…"
    return out


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/topics", response_model=TopicsResponse)
def topics() -> TopicsResponse:
    return TopicsResponse(
        topics=[{"id": t.id, "name": t.name, "short": t.short, "group": t.group} for t in TOPICS],
        formats=QUESTION_FORMATS,
        difficulties=DIFFICULTIES,
    )


@app.get("/stats", response_model=StatsResponse)
def stats() -> StatsResponse:
    return StatsResponse(**store.index_stats(date.today().isoformat()[:7]))


# --- Ingestion ---------------------------------------------------------------


def _clipping_out(c: store.Clipping) -> ClippingOut:
    return ClippingOut(
        id=c.id, paper=c.paper, date=c.date, page=c.page, title=c.title,
        status=c.status, error=c.error, event_id=c.event_id,
    )


@app.post("/clippings", response_model=ClippingOut, status_code=202, dependencies=[Depends(require_ingest_access)])
def ingest_clipping(body: ClippingIn, background_tasks: BackgroundTasks) -> ClippingOut:
    clipping = store.create_clipping(body.paper, body.date, body.page, body.title, body.text)
    background_tasks.add_task(_process_and_prepare, clipping.id)
    return _clipping_out(clipping)


def _process_and_prepare(clipping_id: str) -> None:
    process_clipping(clipping_id)
    prepare_events([store.get_clipping(clipping_id).event_id])


def _ingest_pdf(clipping_id: str, uploads: list[bytes]) -> None:
    try:
        pages = load_pages(uploads)
        text = clean_extracted_text("\n\n".join(t for t in map(ocr.page_text, pages) if t.strip()))
        if not text.strip():
            raise EmptyPdfError("No readable text found in this clipping, even on its scan.")
    except Exception as exc:  # noqa: BLE001 - surfaced through the clipping's status
        store.set_clipping_status(clipping_id, "failed", str(exc))
        return
    store.set_clipping_text(clipping_id, text)
    _process_and_prepare(clipping_id)


async def _read_uploads(files: list[UploadFile]) -> list[bytes]:
    """Bytes of each upload; 400 unless every one is a PDF or a supported image.
    Checked by content, not the declared type (phones and scanners vary)."""
    uploads = [await f.read() for f in files]
    if not uploads or not all(is_supported_upload(data) for data in uploads):
        raise HTTPException(
            status_code=400, detail="Upload a PDF, or scanned pages as JPEG, PNG, WEBP or TIFF images."
        )
    if len(uploads) > 1 and any(data.startswith(b"%PDF") for data in uploads):
        raise HTTPException(status_code=400, detail="Upload one PDF, or several images - not both.")
    return uploads


@app.post(
    "/clippings/pdf", response_model=ClippingOut, status_code=202, dependencies=[Depends(require_ingest_access)]
)
async def ingest_clipping_pdf(
    background_tasks: BackgroundTasks,
    file: list[UploadFile] = File(..., description="Clipping PDF (text layer or scanned), or scan image(s)."),
    paper: str = Form(..., min_length=1),
    date_: str = Form(..., alias="date"),
    title: str = Form(..., min_length=1),
    page: int | None = Form(default=None),
) -> ClippingOut:
    uploads = await _read_uploads(file)
    _date_param(date_, "date")
    clipping = store.create_clipping(paper, date_, page, title, "")
    background_tasks.add_task(_ingest_pdf, clipping.id, uploads)
    return _clipping_out(clipping)


@app.get("/clippings/{clipping_id}", response_model=ClippingOut)
def get_clipping(clipping_id: str) -> ClippingOut:
    try:
        return _clipping_out(store.get_clipping(clipping_id))
    except store.NotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"No clipping with id {clipping_id!r}.") from exc


def _edition_out(edition: store.Edition) -> EditionOut:
    progress = store.edition_progress(edition.id)
    return EditionOut(
        **edition.__dict__ | {"clippings": progress["by_status"], "events": progress["events"]}
    )


@app.post("/editions/pdf", response_model=EditionOut, status_code=202)
async def ingest_edition(
    background_tasks: BackgroundTasks,
    file: list[UploadFile] = File(
        ..., description="A whole day's e-paper PDF (text or scanned), or one scan image per page, in order."
    ),
    paper: str = Form(..., min_length=1),
    date_: str = Form(..., alias="date"),
    caller: Caller = Depends(require_ingest_access),
) -> EditionOut:
    """Split every page into articles and ingest each one. Scanned pages are
    read by Claude vision. Poll GET /editions/{id} for progress - a full
    edition takes a few minutes."""
    uploads = await _read_uploads(file)
    _date_param(date_, "date")
    edition = store.create_edition(paper.strip(), date_, uploaded_by=caller.label)
    background_tasks.add_task(process_edition, edition.id, uploads)
    return _edition_out(edition)


def _edition_or_404(edition_id: str) -> store.Edition:
    try:
        return store.get_edition(edition_id)
    except store.NotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"No edition with id {edition_id!r}.") from exc


@app.get("/editions/{edition_id}", response_model=EditionOut, dependencies=[Depends(require_ingest_access)])
def get_edition(edition_id: str) -> EditionOut:
    return _edition_out(_edition_or_404(edition_id))


# --- Admin panel (internal users only) ---------------------------------------


@app.get("/admin/me", response_model=AdminMe)
def admin_me(caller: Caller = Depends(require_admin)) -> AdminMe:
    return AdminMe(email=caller.label)


@app.get("/admin/editions", response_model=AdminEditions, dependencies=[Depends(require_admin)])
def admin_editions(limit: int = Query(default=50, ge=1, le=200)) -> AdminEditions:
    return AdminEditions(
        editions=[_edition_out(e) for e in store.list_editions(limit)], papers=store.known_papers()
    )


@app.get(
    "/admin/editions/{edition_id}/articles", response_model=AdminArticles, dependencies=[Depends(require_admin)]
)
def admin_edition_articles(edition_id: str) -> AdminArticles:
    _edition_or_404(edition_id)
    return AdminArticles(articles=store.edition_clippings(edition_id))


def _subscriber_out(s: store.Subscriber) -> SubscriberOut:
    return SubscriberOut(**s.__dict__, status=s.status(payments.today()))


@app.get("/admin/subscribers", response_model=AdminSubscribers, dependencies=[Depends(require_admin)])
def admin_subscribers() -> AdminSubscribers:
    subs = [_subscriber_out(s) for s in store.list_subscribers()]
    return AdminSubscribers(
        counts=SubscriberCounts(
            accounts=len(subs),
            payment_confirmed=sum(s.payment_confirmed_at is not None for s in subs),
            awaiting_activation=sum(s.status == "payment_pending" for s in subs),
            active=sum(bool(s.access_until and s.access_until >= payments.today()) for s in subs),
        ),
        subscribers=subs,
    )


@app.post("/admin/subscribers/{uid}/login-email", response_model=SubscriberOut)
def admin_send_login_email(uid: str, body: LoginEmailIn, caller: Caller = Depends(require_admin)) -> SubscriberOut:
    """Grant `days` of quiz access (0 for none) and email the reader a link to sign in."""
    try:
        sub = store.get_subscriber(uid)
    except store.NotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"No reader with id {uid!r}.") from exc
    return _subscriber_out(payments.grant_and_email(sub, body.days, caller.label))


# --- Reader accounts ---------------------------------------------------------


def _account_out(reader: Reader, s: store.Subscriber) -> AccountOut:
    today = payments.today()
    return AccountOut(
        email=s.email, name=s.name, internal=reader.internal, status=s.status(today),
        quiz_access=reader.internal or bool(s.access_until and s.access_until >= today),
        access_until=s.access_until, payment_confirmed_at=s.payment_confirmed_at, ref=s.ref,
        price_inr=settings.subscription_price_inr, days=settings.subscription_days,
    )


@app.get("/account", response_model=AccountOut)
def account(reader: Reader = Depends(require_reader)) -> AccountOut:
    """The signed-in reader's account, created on first call."""
    return _account_out(reader, store.upsert_subscriber(reader.uid, reader.email, reader.name))


@app.get("/account/payment", response_model=PaymentOut)
def payment_details(reader: Reader = Depends(require_reader)) -> PaymentOut:
    """What the reader pays, and the UPI QR code to scan for it."""
    sub = store.upsert_subscriber(reader.uid, reader.email, reader.name)
    return PaymentOut(**payments.payment_details(sub))


@app.post("/account/confirm-payment", response_model=AccountOut)
def confirm_payment(reader: Reader = Depends(require_reader)) -> AccountOut:
    """The reader says they've paid: record it for the admin to match."""
    sub = store.upsert_subscriber(reader.uid, reader.email, reader.name)
    return _account_out(reader, payments.confirm_payment(sub))


# "My clippings": events a reader saved, with their notes. Any account may;
# each reader only ever reaches their own.


def _saved_out(s: store.SavedEvent) -> SavedEventOut:
    return SavedEventOut(event=_summary(s.event), note=s.note, saved_at=s.saved_at, updated_at=s.updated_at)


@app.get("/account/clippings", response_model=SavedEventsResponse)
def saved_events(reader: Reader = Depends(require_reader)) -> SavedEventsResponse:
    return SavedEventsResponse(clippings=[_saved_out(s) for s in store.list_saved_events(reader.uid)])


@app.put("/account/clippings/{event_id}", response_model=SavedEventOut)
def save_event(event_id: str, body: SavedEventIn, reader: Reader = Depends(require_reader)) -> SavedEventOut:
    """Save an event, or change the note on one already saved."""
    _event_or_404(event_id)
    return _saved_out(store.save_event(reader.uid, event_id, body.note))


@app.delete("/account/clippings/{event_id}", response_model=SavedEventsResponse)
def unsave_event(event_id: str, reader: Reader = Depends(require_reader)) -> SavedEventsResponse:
    """Take an event out of the reader's clippings; returns what's left."""
    store.unsave_event(reader.uid, event_id)
    return saved_events(reader)


# --- Reading -----------------------------------------------------------------


@app.get("/events", response_model=EventListResponse)
def list_events(
    date_from: str = Query(..., alias="from"),
    date_to: str = Query(..., alias="to"),
    topics: str | None = Query(
        default=None, description="Comma-separated topic ids; omit for all, empty for none."
    ),
    q: str | None = Query(default=None, max_length=200, description="Words that must all appear in the title or summary."),
    limit: int | None = Query(default=None, ge=0, le=1000, description="Page size; omit for every match."),
    offset: int = Query(default=0, ge=0),
) -> EventListResponse:
    _date_param(date_from, "from")
    _date_param(date_to, "to")
    in_range = store.list_events(date_from, date_to, query=q)
    wanted = None if topics is None else {t for t in topics.split(",") if t}
    events = in_range if wanted is None else [e for e in in_range if wanted.intersection(e.topics)]
    page = events[offset:] if limit is None else events[offset : offset + limit]
    return EventListResponse(
        events=[_summary(e) for e in page],
        total=len(events),
        clipping_count=sum(e.clipping_count for e in events),
        topic_counts={t: sum(t in e.topics for e in in_range) for t in TOPIC_IDS},
    )


# The event list (headlines) is public; an event's analysis and chronology
# need a signed-in reader.


@app.get("/events/{event_id}", response_model=EventDetail, dependencies=[Depends(require_reader)])
async def get_event(event_id: str) -> EventDetail:
    return await _claude_route(_event_detail, event_id)


def _event_detail(event_id: str) -> EventDetail:
    event = _event_or_404(event_id)
    clippings = store.event_clippings(event.id)
    return EventDetail(
        **_summary(event).model_dump(),
        sources=[
            {"n": i, "id": c.id, "paper": c.paper, "date": c.date, "page": c.page,
             "title": c.title, "excerpt": _excerpt(c.text)}
            for i, c in enumerate(clippings, start=1)
        ],
        analysis=analysis.event_analysis(event),
    )


@app.get("/events/{event_id}/trace", response_model=TraceResponse, dependencies=[Depends(require_reader)])
async def trace(
    event_id: str,
    date_from: str = Query(..., alias="from"),
    date_to: str = Query(..., alias="to"),
) -> TraceResponse:
    _date_param(date_from, "from")
    _date_param(date_to, "to")
    return await _claude_route(_trace, event_id, date_from, date_to)


def _trace(event_id: str, date_from: str, date_to: str) -> TraceResponse:
    event = _event_or_404(event_id)
    rel = analysis.related_events(event, date_from, date_to)
    return TraceResponse(
        event=_summary(event),
        days=analysis.coverage_days(event, rel["related"], date_from, date_to),
        related=[{**r, "event": _summary(r["event"])} for r in rel["related"]],
        outside_count=rel["outside_count"],
        outside_range=rel["outside_range"],
        framing=analysis.framing(event),
    )


# --- Quizzes -----------------------------------------------------------------


@app.get("/events/{event_id}/quiz", response_model=QuizResponse, dependencies=[Depends(require_quiz_access)])
async def event_quiz(event_id: str) -> QuizResponse:
    return await _claude_route(_event_quiz, event_id)


def _event_quiz(event_id: str) -> QuizResponse:
    event = _event_or_404(event_id)
    questions = quiz.event_quiz(event, QUESTION_FORMATS)
    return QuizResponse(questions=questions, requested=quiz.EVENT_QUIZ_LENGTH)


@app.post("/quizzes", response_model=QuizResponse, dependencies=[Depends(require_quiz_access)])
async def create_quiz(body: QuizIn) -> QuizResponse:
    # Usually just reads pools, but may draft some for older events.
    return await _claude_route(_create_quiz, body)


def _create_quiz(body: QuizIn) -> QuizResponse:
    events = store.list_events(body.date_from, body.date_to, body.topics)
    if body.event_ids is not None:
        wanted = set(body.event_ids)
        events = [e for e in events if e.id in wanted]
    if not events:
        raise HTTPException(status_code=409, detail="No events in this period match the selected topics.")
    try:
        questions = quiz.build(events, body.topics, body.formats, body.length, body.difficulty)
    except quiz.NoMaterialError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return QuizResponse(questions=questions, requested=body.length)
