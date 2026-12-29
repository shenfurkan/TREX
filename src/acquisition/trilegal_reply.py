"""Reading the TRILEGAL service's replies until a finished population arrives."""

import re
import ssl
import time
from urllib.parse import urljoin, urlparse
import requests

from trex.runtime.transport import AcquisitionFailure
from trex.acquisition.trilegal_errors import TrilegalUnavailableError
from trex.acquisition.trilegal_forms import LinkParser
from trex.acquisition.trilegal_output import TRILEGAL_NORMAL_TERMINATION


FORM_URL = "https://stev.oapd.inaf.it/cgi-bin/trilegal_1.6"
# TRILEGAL holds the submission open while the simulation queues. Live
# submissions have stayed unanswered past both 120 s and 300 s, so the POST
# waits twice the longest observed non-answer; page reads keep the caller's
# short socket timeout.
SUBMISSION_TIMEOUT_SECONDS = 600.0

# The standalone poller runs under one absolute window, so a slow per-attempt
# transfer cannot extend its attempt count into an unbounded session.
STANDALONE_POLL_ATTEMPTS = 90
STANDALONE_POLL_INTERVAL_SECONDS = 10.0
STANDALONE_POLL_DEADLINE_SECONDS = STANDALONE_POLL_ATTEMPTS * STANDALONE_POLL_INTERVAL_SECONDS


def _http_unavailable(response, what):
    """A TRILEGAL HTTP error; 429 and 5xx are retryable provider states, other codes are not."""
    status = int(response.status_code)
    retryable = status == 429 or 500 <= status < 600
    reason = "{0} returned HTTP {1}".format(what, status)
    failure = AcquisitionFailure(urlparse(FORM_URL).hostname, "http_status", retryable, 1, reason, status,
                                 "HTTPError")
    return TrilegalUnavailableError("TRILEGAL " + reason, failure)


def _response_text(response, limit, what, *, check_budget=None):
    """Read one bounded streamed provider reply and always release its connection."""
    try:
        if 300 <= response.status_code < 400:
            raise TrilegalUnavailableError("TRILEGAL redirects are not permitted")
        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            raise _http_unavailable(response, what) from exc
        payload = bytearray()
        for block in response.iter_content(65536):
            if check_budget is not None:
                check_budget()
            if len(payload) + len(block) > limit:
                raise TrilegalUnavailableError("TRILEGAL response exceeds the network policy size bound")
            payload.extend(block)
        return payload.decode(response.encoding or "utf-8")
    except UnicodeError as exc:
        raise TrilegalUnavailableError("TRILEGAL response has invalid text encoding") from exc
    finally:
        response.close()


def _certificate_failure(exc):
    """Whether a TLS error is a certificate trust failure AIA completion may repair.

    Hostname mismatches and self-signed chains are included so they reach the
    AIA verifier, which then refuses them explicitly instead of the caller
    guessing from an unverified chain.
    """
    for _ in range(8):
        if exc is None:
            break
        if isinstance(exc, ssl.SSLCertVerificationError) or any(
            marker in str(exc).lower() for marker in
            ("certificate", "hostname mismatch", "unknown ca", "self signed", "self-signed")
        ):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def result_url(form_url, page):
    """Select a result link from the provider, never a foreign host."""
    parser = LinkParser()
    parser.feed(page)
    parser.close()
    if not parser.hrefs:
        said = " ".join(re.sub(r"<[^>]*>", " ", page).split())[:300] or "an empty page"
        raise TrilegalUnavailableError(
            "TRILEGAL did not return a result link; it answered: {0}".format(said), retryable=True)
    host = urlparse(form_url).netloc
    for href in parser.hrefs:
        url = urljoin(form_url, href)
        parsed = urlparse(url)
        if parsed.scheme == "https" and parsed.netloc == host and "/tmp/" in parsed.path:
            return url
    raise TrilegalUnavailableError(
        "TRILEGAL returned an unexpected result link: {0} (page links: {1})".format(
            urljoin(form_url, parser.hrefs[0]), [urljoin(form_url, href) for href in parser.hrefs]))


_RESULT_TAIL_BYTES = 65536


def _termination_line(text):
    """The last non-empty line of a candidate result, as termination evidence."""
    return next((line.strip() for line in reversed(text.splitlines()) if line.strip()), "")


def _suffix_reply(response, limit, what, *, check_budget):
    """Read one bounded reply; return ``(body, total_bytes)`` for a proven suffix read.

    ``total_bytes`` is None when the provider ignored the requested range and
    served the whole body. A Content-Range that does not end at a declared total
    is refused: without that proof the bytes cannot stand in for the result tail.
    """
    try:
        if 300 <= response.status_code < 400:
            raise TrilegalUnavailableError("TRILEGAL redirects are not permitted")
        if response.status_code == 206:
            if (response.headers.get("Content-Encoding") or "identity").lower() != "identity":
                raise TrilegalUnavailableError("TRILEGAL partial result is content-encoded; its range is unverifiable")
            content_range = str(response.headers.get("Content-Range") or "").strip()
            try:
                unit, _, span = content_range.partition(" ")
                first, _, last = span.partition("/")
                start, end = (int(value) for value in first.split("-"))
                total = int(last)
            except ValueError as exc:
                raise TrilegalUnavailableError(
                    "TRILEGAL partial result has no verifiable Content-Range") from exc
            if unit != "bytes" or start < 0 or end < start or end != total - 1:
                raise TrilegalUnavailableError("TRILEGAL partial result has an inconsistent Content-Range")
        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            raise _http_unavailable(response, what) from exc
        payload = bytearray()
        for block in response.iter_content(65536):
            check_budget()
            if len(payload) + len(block) > limit:
                raise TrilegalUnavailableError("TRILEGAL response exceeds the network policy size bound")
            payload.extend(block)
        if response.status_code != 206:
            return bytes(payload), None
        if len(payload) != end - start + 1:
            raise TrilegalUnavailableError("TRILEGAL partial result length differs from its declared range")
        return bytes(payload), total
    finally:
        response.close()


def poll_result(session, url, *, timeout, attempts, interval, sleep, check_shutdown, progress_callback,
                deadline=None, max_response_bytes=100_000_000):
    """Poll a result with bounded attempts and an optional absolute deadline.

    ``deadline`` is one ``time.monotonic()`` instant; requests cap their socket
    timeout by the remaining budget, and a late reply cannot be admitted.
    Each poll first reads only
    the last :data:`_RESULT_TAIL_BYTES` through a suffix range and asks for the
    whole body only after that tail shows normal termination. A provider that
    ignores the range serves the whole body, so the previous transfer cost is
    the fallback, never a correctness dependency. The admitted text is always a
    whole body whose last non-empty line is the normal-termination footer; an
    abnormal footer or data after it never becomes a population.
    """
    from trex.populations.trilegal_table import TRILEGAL_FOOTER_MARKER
    from trex.runtime.progress import emit_progress

    started = time.monotonic()
    def request_timeout():
        check_shutdown()
        remaining = None if deadline is None else deadline - time.monotonic()
        if remaining is not None and remaining <= 0:
            raise TrilegalUnavailableError(
                "TRILEGAL simulation did not terminate before its absolute deadline ({0:.0f}s elapsed)".format(
                    time.monotonic() - started), retryable=True)
        return timeout if remaining is None else min(timeout, remaining)

    for attempt in range(attempts):
        request_timeout()
        emit_progress(progress_callback, step="TRILEGAL simulation", done=attempt, total=attempts,
                      sub_phase="polling", note="attempt {0}/{1}, elapsed {2:.0f}s".format(
                          attempt + 1, attempts, time.monotonic() - started))
        response = session.get(url, timeout=request_timeout(), stream=True, allow_redirects=False,
                               headers={"Range": "bytes=-{0}".format(_RESULT_TAIL_BYTES)})
        if response.status_code == 404:
            response.close()
        else:
            body, total = _suffix_reply(response, max_response_bytes, "result download",
                                        check_budget=request_timeout)
            request_timeout()
            if total is None:
                # The provider ignored the range and sent the whole body.
                try:
                    text = body.decode("utf-8")
                except UnicodeError as exc:
                    raise TrilegalUnavailableError("TRILEGAL response has invalid text encoding") from exc
                last = _termination_line(text)
            else:
                # A suffix can begin inside a multi-byte character; only the
                # final ASCII footer line is read here. The whole body below is
                # decoded strictly, exactly as a full reply would be.
                last = _termination_line(body.decode("utf-8", "ignore"))
                text = None
                if last.startswith(TRILEGAL_NORMAL_TERMINATION):
                    # The tail is readiness evidence, not the complete
                    # population: admit only a whole body that ends with the
                    # same footer, so a race with further provider output
                    # cannot enter as a truncated result.
                    full = session.get(url, timeout=request_timeout(), stream=True, allow_redirects=False)
                    text = _response_text(full, max_response_bytes, "result download",
                                          check_budget=request_timeout)
                    last = _termination_line(text)
                elif last.startswith(TRILEGAL_FOOTER_MARKER):
                    error = TrilegalUnavailableError("TRILEGAL terminated abnormally: {0}".format(last))
                    # The provider's job is over, so a rerun must submit anew
                    # rather than poll this terminated result link.
                    error.trilegal_job_finished = True
                    raise error
            if text is not None and last.startswith(TRILEGAL_NORMAL_TERMINATION):
                request_timeout()
                emit_progress(progress_callback, step="TRILEGAL simulation", done=attempts, total=attempts,
                              sub_phase="complete", note="terminated normally after {0:.0f}s".format(
                                  time.monotonic() - started))
                return text
            if last.startswith(TRILEGAL_FOOTER_MARKER):
                error = TrilegalUnavailableError("TRILEGAL terminated abnormally: {0}".format(last))
                error.trilegal_job_finished = True
                raise error
        if attempt + 1 < attempts:
            wait = interval
            if deadline is not None:
                wait = min(wait, max(0.0, deadline - time.monotonic()))
            sleep(wait)
    raise TrilegalUnavailableError(
        "TRILEGAL simulation did not terminate within the polling budget of {0} attempts ({1:.0f}s elapsed)".format(
            attempts, time.monotonic() - started), retryable=True)
