"""Component tests of the HTTP API (DESIGN, section 6.1.1) with the test client of aiohttp.

The api runs over the transcription service with the fake worker pool, the fake decoder, the
fake splitter and a fake clock. The upload of a request is the text "<tag> <chunks>" of
fake_pipeline. A chunk ends only when the test ends it, except with auto_complete.
"""

import asyncio
import dataclasses
import re
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path

import aiohttp
import pytest
from aiohttp import test_utils, web

from fake_pipeline import BAD, CHUNK_SAMPLES, FakeClock, FakeDecoder, FakeSplitter, chunk_tag, upload
from fake_vad import FakeVad
from fake_worker_pool import FakeCall, FakeWorkerPool
from gustaw_audio_service.config import BYTES_PER_MB, Config, DecodeConfig, RequestsConfig, load_config
from gustaw_audio_service.main.api import Api
from gustaw_audio_service.main.jobs import MemoryJobStore
from gustaw_audio_service.main.merger import OverlapMerger
from gustaw_audio_service.main.selection import RequestClass
from gustaw_audio_service.main.service import ScheduledTranscriptionService
from gustaw_audio_service.shared import ChunkFailedError, FailureReason, WorkerPoolStoppedError
from test_selection import (
    ALIASES,
    COMBO,
    CONFIGURATIONS,
    LARGE,
    MODELS,
    PARAKEET_MAX_CHUNK_S,
    PARAKEET_NPU,
    TURBO,
    fake_pool,
)

TEST_TIMEOUT_S: float = 10.0
TTL_S: float = 3600.0
CREATED: int = 1_700_000_000
WALL_TIME: float = 1_800_000_000.5
# MAX_UPLOAD of the tests: 2048 bytes.
MAX_UPLOAD_MB: float = 2048 / (1024 * 1024)
JOB_ID = re.compile(r"job_[0-9a-f]{32}")

type Fields = Mapping[str, str]
type Body = Callable[["Harness"], Awaitable[None]]


def _config(limit: int, non_priority_limit: int, max_memory_bytes: int) -> Config:
    base = load_config()
    return dataclasses.replace(
        base,
        configurations=CONFIGURATIONS,
        aliases=ALIASES,
        models=MODELS,
        decode=DecodeConfig(concurrency=1, max_upload_mb=MAX_UPLOAD_MB),
        requests=RequestsConfig(
            limit=limit,
            non_priority_limit=non_priority_limit,
            retry_after_s=5,
            max_memory_mb=max_memory_bytes / BYTES_PER_MB,
            priority_memory_reserve_mb=0.0,
        ),
    )


@dataclasses.dataclass
class Parts:
    pool: FakeWorkerPool
    decoder: FakeDecoder
    clock: FakeClock
    service: ScheduledTranscriptionService
    api: Api


type Client = test_utils.TestClient[web.Request, web.Application]


class Harness:
    """The api with the fakes, and a test client, in the event loop of one test."""

    def __init__(self, folder: Path, client: Client, parts: Parts) -> None:
        self.folder = folder
        self.client = client
        self.parts = parts

    @property
    def pool(self) -> FakeWorkerPool:
        return self.parts.pool

    @property
    def decoder(self) -> FakeDecoder:
        return self.parts.decoder

    @property
    def clock(self) -> FakeClock:
        return self.parts.clock

    @property
    def api(self) -> Api:
        return self.parts.api

    @property
    def service(self) -> ScheduledTranscriptionService:
        return self.parts.service

    def call(self, tag: int, index: int) -> FakeCall:
        value = chunk_tag(tag, index)
        found = [call for call in self.pool.running() if call.tag == value]
        assert len(found) == 1, f"chunk {value} does not run"
        return found[0]

    async def complete(self, tag: int, index: int) -> None:
        self.pool.complete(self.call(tag, index))
        await settle()

    async def post(self, path: str, fields: Fields, file: bytes | None = None) -> aiohttp.ClientResponse:
        # Without a file, FormData sends a urlencoded body unless it must use multipart.
        form = aiohttp.FormData(default_to_multipart=True)
        if file is not None:
            form.add_field("file", file, filename="audio.wav", content_type="audio/wav")
        for name, value in fields.items():
            form.add_field(name, value)
        return await self.client.post(path, data=form)

    def files(self) -> list[Path]:
        return sorted(self.folder.iterdir()) if self.folder.exists() else []


async def settle() -> None:
    """Let each task of the event loop run until it waits for a fake."""
    for _ in range(50):
        await asyncio.sleep(0)


def _run(
    tmp_path: Path,
    body: Body,
    auto_complete: bool = False,
    limit: int = 8,
    non_priority_limit: int = 4,
    max_memory_bytes: int = 4096 * BYTES_PER_MB,
) -> None:
    async def main() -> None:
        folder = tmp_path / "audio"
        config = _config(limit, non_priority_limit, max_memory_bytes)
        pool: FakeWorkerPool = fake_pool(auto_complete=auto_complete)
        decoder = FakeDecoder(folder)
        clock = FakeClock()
        service = ScheduledTranscriptionService.from_config(
            config, decoder, FakeSplitter(vad=FakeVad()), OverlapMerger(config.merge.min_match_words), pool, FakeVad(), clock
        )
        jobs = MemoryJobStore(TTL_S, clock, lambda: WALL_TIME)
        api = Api(config, service, pool, jobs, created=CREATED)
        client = test_utils.TestClient(test_utils.TestServer(api.application()))
        async with client:
            harness = Harness(folder, client, Parts(pool, decoder, clock, service, api))
            await body(harness)
            api.close()
            await settle()
        assert harness.files() == [], "a temporary audio file stays"

    asyncio.run(asyncio.wait_for(main(), TEST_TIMEOUT_S))


async def _error(response: aiohttp.ClientResponse, status: int, error_type: str, code: str, param: str | None) -> None:
    assert response.status == status
    body = await response.json()
    assert set(body) == {"error"}
    error = body["error"]
    assert set(error) == {"message", "type", "code", "param"}
    assert (error["type"], error["code"], error["param"]) == (error_type, code, param)
    assert isinstance(error["message"], str) and error["message"]


# Each case: the form fields, the upload, the status, the code and the param of the error.
type ErrorCase = tuple[Fields, bytes | None, int, str, str | None]

INVALID_CASES: dict[str, ErrorCase] = {
    "no file": ({"model": TURBO}, None, 400, "invalid_value", "file"),
    "no model": ({}, upload(1), 400, "invalid_value", "model"),
    "empty model": ({"model": " "}, upload(1), 400, "invalid_value", "model"),
    "response_format text": ({"model": TURBO, "response_format": "text"}, upload(1), 400, "invalid_value", "response_format"),
    "speakers unknown": ({"model": TURBO, "speakers": "all"}, upload(1), 400, "invalid_value", "speakers"),
    "priority not a boolean": ({"model": TURBO, "priority": "yes"}, upload(1), 400, "invalid_value", "priority"),
    "priority in upper case": ({"model": TURBO, "priority": "TRUE"}, upload(1), 400, "invalid_value", "priority"),
    "audio_preprocessing not a boolean": (
        {"model": TURBO, "audio_preprocessing": "no"},
        upload(1),
        400,
        "invalid_value",
        "audio_preprocessing",
    ),
    "unknown language": ({"model": TURBO, "language": "xx"}, upload(1), 400, "invalid_value", "language"),
    "language of the alias parakeet": ({"model": "parakeet", "language": "ja"}, upload(1), 400, "invalid_value", "language"),
    "prompt over MAX_FIELD": ({"model": TURBO, "prompt": "x" * (64 * 1024 + 1)}, upload(1), 400, "invalid_value", "prompt"),
    "unknown model": ({"model": "whisper-tiny"}, upload(1), 404, "model_not_found", "model"),
    "removed model auto": ({"model": "auto"}, upload(1), 404, "model_not_found", "model"),
    "unknown model and language": ({"model": "whisper-tiny", "language": "xx"}, upload(1), 404, "model_not_found", "model"),
    "empty model and unknown language": ({"model": " ", "language": "xx"}, upload(1), 400, "invalid_value", "model"),
    "decode failed": ({"model": TURBO}, BAD, 400, "decode_failed", "file"),
    "too large": ({"model": TURBO}, b"1 1" + b" " * 2046, 413, "upload_too_large", "file"),
}


async def _post_case(harness: Harness, path: str, case: ErrorCase) -> aiohttp.ClientResponse:
    fields, file, _, _, _ = case
    return await harness.post(path, fields, file)


def _type_of(status: int) -> str:
    return "server_error" if status >= 500 else "invalid_request_error"


@pytest.mark.parametrize("case", list(INVALID_CASES.values()), ids=list(INVALID_CASES))
def test_transcription_errors_give_the_error_form(tmp_path: Path, case: ErrorCase) -> None:
    async def body(harness: Harness) -> None:
        _, _, status, code, param = case
        response = await _post_case(harness, "/v1/audio/transcriptions", case)
        await _error(response, status, _type_of(status), code, param)
        assert len(harness.service.requests) == 0

    _run(tmp_path, body, auto_complete=True)


def test_transcription_returns_json_and_verbose_json(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        response = await harness.post("/v1/audio/transcriptions", {"model": "default"}, upload(1, 2))
        assert response.status == 200
        assert await response.json() == {"text": "c100 c101"}
        assert harness.pool.calls[0].configuration_id == TURBO
        fields = {
            "model": LARGE,
            "priority": " true ",
            # A field that is not in the form table has no effect, also the removed field preferences.
            "preferences": "speed,,background",
            "response_format": "verbose_json",
            "language": " PL ",
            "prompt": "Gustaw",
            "speakers": "diarize",
            "unknown_field": "ignored",
        }
        response = await harness.post("/v1/audio/transcriptions", fields, upload(2, 2))
        assert response.status == 200
        result = await response.json()
        assert result == {
            "text": "c200 c201",
            "language": "pl",
            "duration": 0.02,
            "segments": [
                {"start": 0.0, "end": 0.01, "text": "c200", "language": "pl"},
                {"start": 0.01, "end": 0.02, "text": "c201", "language": "pl"},
            ],
            "model": [LARGE],
            "warnings": [],
        }
        assert [(call.language, call.prompt) for call in harness.pool.calls[2:]] == [("pl", "Gustaw")] * 2

    _run(tmp_path, body, auto_complete=True)


def test_the_fields_priority_and_audio_preprocessing_reach_the_request(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        cases: tuple[tuple[int, Fields, RequestClass], ...] = (
            (1, {"model": TURBO, "priority": "false"}, RequestClass.NORMAL),
            (2, {"model": TURBO, "priority": "true"}, RequestClass.PRIORITY),
            (3, {"model": TURBO}, RequestClass.PRIORITY),
            (4, {"model": TURBO, "priority": ""}, RequestClass.PRIORITY),
        )
        for tag, fields, _ in cases:
            # The decode waits: each request stays in the request list.
            harness.decoder.gates.close(tag)
            response = await harness.post("/v1/audio/jobs", fields, upload(tag))
            assert response.status == 202
        assert [request.request_class for request in harness.service.requests.requests] == [item[2] for item in cases]
        # audio_preprocessing is true by default.
        assert [request.audio_preprocessing for request in harness.service.requests.requests] == [True] * 4
        harness.decoder.gates.close(5)
        response = await harness.post("/v1/audio/jobs", {"model": TURBO, "audio_preprocessing": "false"}, upload(5))
        assert response.status == 202
        assert harness.service.requests.requests[-1].audio_preprocessing is False

    _run(tmp_path, body)


def test_a_combined_result_lists_the_primary_then_the_guard(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        fields = {"model": COMBO, "response_format": "verbose_json"}
        response = await harness.post("/v1/audio/transcriptions", fields, upload(1, 1))
        assert response.status == 200
        result = await response.json()
        assert (result["text"], result["model"]) == ("c100", [TURBO, PARAKEET_NPU])
        assert sorted(call.configuration_id for call in harness.pool.calls) == sorted([TURBO, PARAKEET_NPU])

    _run(tmp_path, body, auto_complete=True)


def test_a_body_that_is_not_a_multipart_form_gives_400(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        response = await harness.client.post("/v1/audio/transcriptions", json={"model": TURBO})
        await _error(response, 400, "invalid_request_error", "invalid_value", None)
        form = aiohttp.FormData()
        form.add_field("file", upload(1), filename="a.wav")
        form.add_field("model", TURBO)
        form.add_field("model", LARGE)
        response = await harness.client.post("/v1/audio/transcriptions", data=form)
        await _error(response, 400, "invalid_request_error", "invalid_value", "model")

    _run(tmp_path, body, auto_complete=True)


def test_a_body_over_the_limit_gives_413_before_the_read(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        # A body over MAX_UPLOAD and the form overhead: the Content-Length gives the answer.
        data = b"x" * (2048 + 1024 * 1024 + 1)
        response = await harness.client.post(
            "/v1/audio/transcriptions", data=data, headers={"Content-Type": "multipart/form-data; boundary=b"}
        )
        await _error(response, 413, "invalid_request_error", "upload_too_large", "file")
        # An upload of exactly MAX_UPLOAD passes the limit: the fake decoder then rejects it.
        response = await harness.post("/v1/audio/transcriptions", {"model": TURBO}, BAD + b" " * (2048 - len(BAD)))
        await _error(response, 400, "invalid_request_error", "decode_failed", "file")

    _run(tmp_path, body, auto_complete=True)


def test_a_full_request_list_gives_429_with_retry_after(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        harness.decoder.gates.close(1)
        response = await harness.post("/v1/audio/jobs", {"model": TURBO}, upload(1))
        assert response.status == 202
        for path in ("/v1/audio/transcriptions", "/v1/audio/jobs"):
            response = await harness.post(path, {"model": "default"}, upload(2))
            await _error(response, 429, "rate_limit_error", "request_list_full", None)
            assert response.headers["Retry-After"] == "5"
        harness.decoder.gates.open(1)
        await settle()

    _run(tmp_path, body, auto_complete=True, limit=1, non_priority_limit=1)


def test_audio_over_the_free_memory_gives_413_request_memory_exceeded(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        # The limit is 2 chunks of decoded audio of the fake decoder and the upload; the upload has 3 chunks.
        response = await harness.post("/v1/audio/transcriptions", {"model": TURBO}, upload(1, 3))
        await _error(response, 413, "invalid_request_error", "request_memory_exceeded", "file")
        response = await harness.post("/v1/audio/jobs", {"model": TURBO}, upload(2, 3))
        assert response.status == 202
        job_id = (await response.json())["id"]
        await settle()
        job = await (await harness.client.get(f"/v1/audio/jobs/{job_id}")).json()
        assert (job["status"], job["error"]["code"]) == ("failed", "request_memory_exceeded")
        response = await harness.post("/v1/audio/transcriptions", {"model": TURBO}, upload(3, 2))
        assert response.status == 200

    _run(tmp_path, body, auto_complete=True, max_memory_bytes=2 * CHUNK_SAMPLES * 4 + 64)


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (ChunkFailedError(TURBO, FailureReason.TIMEOUT, "fake", 2), "chunk_failed"),
        (WorkerPoolStoppedError(), "internal_error"),
    ],
    ids=["chunk_failed", "internal_error"],
)
def test_a_failed_request_gives_500(tmp_path: Path, error: Exception, code: str) -> None:
    async def body(harness: Harness) -> None:
        task = asyncio.create_task(harness.post("/v1/audio/transcriptions", {"model": TURBO}, upload(1)))
        await _wait_for(lambda: bool(harness.pool.running()))
        harness.pool.fail(harness.call(1, 0), error)
        response = await task
        await _error(response, 500, "server_error", code, None)

    _run(tmp_path, body)


async def _wait_for(condition: Callable[[], bool]) -> None:
    while not condition():
        await asyncio.sleep(0.001)


def test_a_client_that_closes_the_connection_cancels_the_request(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        task = asyncio.create_task(harness.post("/v1/audio/transcriptions", {"model": TURBO}, upload(1, 2)))
        await _wait_for(lambda: bool(harness.pool.running()))
        assert len(harness.service.requests) == 1
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await _wait_for(lambda: len(harness.service.requests) == 0)
        call = harness.call(1, 0)
        # The running chunk is not stopped. Its result is ignored, and the second chunk does not run.
        harness.pool.complete(call)
        await settle()
        assert [item.tag for item in harness.pool.calls] == [chunk_tag(1, 0)]

    _run(tmp_path, body)


def test_a_waiting_request_gets_503_when_the_service_stops(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        task = asyncio.create_task(harness.post("/v1/audio/transcriptions", {"model": TURBO}, upload(1)))
        await _wait_for(lambda: bool(harness.pool.running()))
        harness.api.close()
        response = await task
        await _error(response, 503, "server_error", "service_stopping", None)
        response = await harness.post("/v1/audio/jobs", {"model": TURBO}, upload(2))
        await _error(response, 503, "server_error", "service_stopping", None)
        await _error(await harness.client.get("/v1/models"), 503, "server_error", "service_stopping", None)
        harness.pool.complete(harness.call(1, 0))
        await settle()

    _run(tmp_path, body)


def _job_fields(job: Mapping[str, object]) -> set[str]:
    return set(job)


JOB_FIELDS: set[str] = {"id", "object", "status", "created_at", "chunks_done", "chunks_total", "result", "error"}


def test_job_lifecycle_and_ttl(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        harness.decoder.gates.close(1)
        response = await harness.post("/v1/audio/jobs", {"model": TURBO, "response_format": "verbose_json"}, upload(1, 2))
        assert response.status == 202
        job = await response.json()
        assert _job_fields(job) == JOB_FIELDS
        assert JOB_ID.fullmatch(job["id"])
        assert response.headers["Location"] == f"/v1/audio/jobs/{job['id']}"
        assert (job["object"], job["status"], job["created_at"]) == ("audio.job", "queued", int(WALL_TIME))
        assert (job["chunks_done"], job["chunks_total"], job["result"], job["error"]) == (0, None, None, None)
        path = f"/v1/audio/jobs/{job['id']}"

        async def get() -> dict[str, object]:
            response = await harness.client.get(path)
            assert response.status == 200
            value: dict[str, object] = await response.json()
            return value

        harness.decoder.gates.open(1)
        await settle()
        state = await get()
        assert (state["status"], state["chunks_done"], state["chunks_total"]) == ("running", 0, 2)
        await harness.complete(1, 0)
        state = await get()
        assert (state["status"], state["chunks_done"], state["result"]) == ("running", 1, None)
        await harness.complete(1, 1)
        state = await get()
        assert (state["status"], state["chunks_done"], state["error"]) == ("done", 2, None)
        result = state["result"]
        assert isinstance(result, dict)
        assert (result["text"], result["model"]) == ("c100 c101", [TURBO])
        # The job stays for JOB_RESULT_TTL after done.
        harness.clock.advance(TTL_S - 1)
        await settle()
        assert (await get())["status"] == "done"
        harness.clock.advance(1)
        await settle()
        response = await harness.client.get(path)
        await _error(response, 404, "invalid_request_error", "job_not_found", None)

    _run(tmp_path, body)


def test_a_failed_job_has_the_error_and_stays_for_the_ttl(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        response = await harness.post("/v1/audio/jobs", {"model": TURBO}, BAD)
        assert response.status == 202
        job_id = (await response.json())["id"]
        await settle()
        response = await harness.client.get(f"/v1/audio/jobs/{job_id}")
        job = await response.json()
        assert (job["status"], job["result"], job["chunks_total"]) == ("failed", None, None)
        assert job["error"]["code"] == "decode_failed"
        assert set(job["error"]) == {"message", "type", "code", "param"}
        response = await harness.post("/v1/audio/jobs", {"model": TURBO}, upload(2))
        stopped_id = (await response.json())["id"]
        await settle()
        harness.pool.fail(harness.call(2, 0), WorkerPoolStoppedError())
        await settle()
        job = await (await harness.client.get(f"/v1/audio/jobs/{stopped_id}")).json()
        assert (job["status"], job["error"]["type"], job["error"]["code"]) == ("failed", "server_error", "internal_error")
        harness.clock.advance(TTL_S)
        await settle()
        for item in (job_id, stopped_id):
            response = await harness.client.get(f"/v1/audio/jobs/{item}")
            assert response.status == 404

    _run(tmp_path, body)


@pytest.mark.parametrize("case", list(INVALID_CASES.values()), ids=list(INVALID_CASES))
def test_job_errors_of_the_form_give_the_error_form(tmp_path: Path, case: ErrorCase) -> None:
    async def body(harness: Harness) -> None:
        _, _, status, code, param = case
        response = await _post_case(harness, "/v1/audio/jobs", case)
        if code == "decode_failed":
            # A job answers at once: the decode error is in the job.
            assert response.status == 202
            job_id = (await response.json())["id"]
            await settle()
            job = await (await harness.client.get(f"/v1/audio/jobs/{job_id}")).json()
            assert (job["status"], job["error"]["code"], job["error"]["param"]) == ("failed", code, param)
            return
        await _error(response, status, _type_of(status), code, param)
        assert len(harness.service.requests) == 0

    _run(tmp_path, body, auto_complete=True)


def test_unknown_jobs_give_404(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        for method in ("GET", "DELETE"):
            response = await harness.client.request(method, "/v1/audio/jobs/job_0123")
            await _error(response, 404, "invalid_request_error", "job_not_found", None)

    _run(tmp_path, body)


def test_delete_cancels_a_running_job_and_removes_a_done_job(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        response = await harness.post("/v1/audio/jobs", {"model": TURBO}, upload(1, 2))
        job_id = (await response.json())["id"]
        await settle()
        call = harness.call(1, 0)
        response = await harness.client.delete(f"/v1/audio/jobs/{job_id}")
        assert response.status == 200
        assert await response.json() == {"id": job_id, "object": "audio.job.deleted", "deleted": True}
        assert len(harness.service.requests) == 0
        assert (await harness.client.get(f"/v1/audio/jobs/{job_id}")).status == 404
        # The running chunk ends; its result is ignored and the second chunk does not run.
        harness.pool.complete(call)
        await settle()
        assert harness.pool.running() == []
        response = await harness.post("/v1/audio/jobs", {"model": TURBO}, upload(2))
        done_id = (await response.json())["id"]
        await settle()
        await harness.complete(2, 0)
        assert (await (await harness.client.get(f"/v1/audio/jobs/{done_id}")).json())["status"] == "done"
        assert (await harness.client.delete(f"/v1/audio/jobs/{done_id}")).status == 200
        assert (await harness.client.get(f"/v1/audio/jobs/{done_id}")).status == 404
        assert (await harness.client.delete(f"/v1/audio/jobs/{done_id}")).status == 404

    _run(tmp_path, body)


def test_models_lists_the_configurations_then_the_aliases(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        response = await harness.client.get("/v1/models")
        assert response.status == 200
        models = await response.json()
        assert models["object"] == "list"
        entries = {entry["id"]: entry for entry in models["data"]}
        assert list(entries) == [*CONFIGURATIONS, *ALIASES]
        common = {"object": "model", "created": CREATED, "owned_by": "gustaw_audio_service"}
        assert entries[TURBO] == {
            "id": TURBO,
            **common,
            "engine": "whisper",
            "model_name": "turbo",
            "backend": "GPU",
            "traits": [],
            "max_chunk_s": 30,
            "capabilities": ["language_detection", "prompt", "word_times"],
        }
        assert entries[PARAKEET_NPU]["traits"] == ["no_hallucination"]
        assert entries[PARAKEET_NPU]["max_chunk_s"] == PARAKEET_MAX_CHUNK_S
        assert entries[PARAKEET_NPU]["capabilities"] == ["word_times"]
        assert entries[COMBO] == {
            "id": COMBO,
            **common,
            "primary": TURBO,
            "guard": PARAKEET_NPU,
            "max_chunk_s": PARAKEET_MAX_CHUNK_S,
        }
        for alias, target in ALIASES.items():
            assert entries[alias] == {"id": alias, **common, "alias_of": target}

    _run(tmp_path, body)


def test_unknown_paths_and_methods_give_the_error_form(tmp_path: Path) -> None:
    async def body(harness: Harness) -> None:
        await _error(await harness.client.get("/v1/unknown"), 404, "invalid_request_error", "unknown_url", None)
        await _error(await harness.client.delete("/v1/models"), 405, "invalid_request_error", "method_not_allowed", None)

    _run(tmp_path, body)
