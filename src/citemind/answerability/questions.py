"""Questions for the build, written by a local model from the corpus sections.

Three kinds: ans (answered by one section), near (same topic and vocabulary, but the document does
not say it) and oos (about something else). One model, one request at a time, unloaded after.
"""

import json
import logging
from typing import Protocol

import httpx

from citemind.provider.spans import Span

log = logging.getLogger("citemind.answerability")
TRIES = 3
ANS_PER_SPAN = 4
NEAR_CALLS = 3  # near-miss prompts per document, six questions each
MAX_NEAR_CHARS = 6000


class Generator(Protocol):
    model: str

    def chat(self, messages: list[dict[str, str]], json_mode: bool = False, **opts) -> str: ...

    def unload(self) -> None: ...


def span_id(s: Span) -> str:
    return f"{s.doc_id}#s{s.n}"


def _ans(about: str, s: Span) -> str:
    return f"""{about}
Below is one section of a help document.
Title: {s.title}
Section: {" > ".join(s.heading_path)}
---
{s.text[:2500]}
---
Write {ANS_PER_SPAN} different questions a real customer would type, each fully answerable from THIS section alone. Vary phrasing (casual, formal, short, with a personal situation). Do not copy the section heading or reuse its exact wording. Return JSON {{"questions":[...]}}."""  # noqa: E501


def _near(about: str, title: str, text: str) -> str:
    return f"""{about}
Below is a full help document.
Title: {title}
---
{text[:MAX_NEAR_CHARS]}
---
Write 6 NEAR-MISS customer questions: same topic and product vocabulary as this document, but each asks for a specific fee, limit, rate, term, deadline, or product variant that this document does NOT state (so the document cannot answer it). They must be realistic things a customer would ask. Do not ask something the document answers. Return JSON {{"questions":[...]}}."""  # noqa: E501


def _oos(about: str, title: str) -> str:
    return f"""{about}
Write 6 questions a customer might type into the help chat that are NOT about the topic "{title}": either other products or services this document does not cover, or completely off-topic everyday questions. Vary phrasing. Return JSON {{"questions":[...]}}."""  # noqa: E501


def ask(client: Generator, prompt: str, temperature: float) -> list[str] | None:
    """The questions of one reply, or None after TRIES bad replies."""
    for _ in range(TRIES):
        try:
            reply = client.chat(
                [{"role": "user", "content": prompt}], json_mode=True,
                temperature=temperature, num_predict=700,
            )  # fmt: skip
            found = json.loads(reply)["questions"]
            if isinstance(found, list):
                # llama3.1:8b often wraps each question as {"question": ...} or {"text": ...}
                items = [next(iter(q.values()), None) if isinstance(q, dict) and len(q) == 1 else q
                         for q in found]
                return [q for q in items if isinstance(q, str)]
        except httpx.HTTPError, ValueError, KeyError, TypeError:
            continue
    return None


def generate(client: Generator, spans: list[Span], about: str) -> tuple[list[dict], int]:
    """Raw questions as {kind, doc, q, span} and the number of prompts that failed."""
    by_doc: dict[str, list[Span]] = {}
    for s in spans:
        by_doc.setdefault(s.doc_id, []).append(s)
    jobs = [("ans", s.doc_id, span_id(s), _ans(about, s), 0.7) for s in spans]
    for doc, group in by_doc.items():
        text = "\n\n".join(s.text for s in group)
        jobs += [("near", doc, None, _near(about, group[0].title, text), 0.9)] * NEAR_CALLS
        jobs.append(("oos", doc, None, _oos(about, group[0].title), 0.7))
    raw: list[dict] = []
    failed = 0
    try:
        for kind, doc, sid, prompt, temperature in jobs:
            found = ask(client, prompt, temperature)
            failed += found is None
            raw += [{"kind": kind, "doc": doc, "span": sid, "q": q.strip()} for q in found or []]
    finally:
        try:
            client.unload()  # one model at a time: free the memory before the next step
        except (httpx.HTTPError, OSError) as err:  # never replace the error that got us here
            log.warning("could not unload the question model: %s", type(err).__name__)
    return raw, failed
