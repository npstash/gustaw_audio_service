# Design — Audio service

This project uses the service variant of the SDD process. Section 6 defines the required behaviour of the service.

Not implemented: this document is the design before the implementation. [ADR-20261115-service_split](https://github.com/npstash/voice_code/blob/main/sdd/adr/ADR-20261115-service_split.md) of voice_code proposes the change that uses this service.

## 1. Overview

The audio service changes speech to text for several clients. A client sends audio and gets the transcript. On request, the service also tells who spoke. The service shares one GPU and one NPU between all requests.

## 2. Architectural drivers

- Functional requirements: none. This project has no SRS.
- Quality attributes: none defined. This project has no QAS.
- Constraints:
  - Target machine: nuc15, with one Intel GPU and one Intel NPU. No engine runs on the CPU.
  - The GPU runs one chunk at a time. The NPU runs one chunk at a time. Section 9.3 gives the measurements behind this.
  - Whisper runs only on the GPU. Parakeet runs on the GPU and on the NPU.
  - The service listens on `127.0.0.1` only, with no TLS and no authentication.
  - The service needs no mounted media folder. A client uploads its audio.
  - The real speaker provider is out of scope. This design defines its interface.

## 3. System context (C4 level 1)

System boundary: the audio service. Persona DB is a separate project.

```mermaid
flowchart TD
    C1[Voice client of voice_code<br/><i>client</i>] -->|audio in, transcript out; HTTP| S[Audio service<br/><i>this system</i>]
    C2[RAG client<br/><i>client, future</i>] -->|recordings in, transcripts out; HTTP| S
    S -->|fingerprint in, identity out; HTTP| P[Persona DB<br/><i>external system</i>]
    S -->|model download, HTTPS| H[Hugging Face<br/><i>external system</i>]
```

- **Voice client:** sends short clips of voice commands. It needs the answer fast.
- **RAG client:** sends long recordings, e.g. phone calls. It has no time limit.
- **Persona DB:** holds the voice fingerprints and the metadata of each identity.
- **Hugging Face:** the source of the models.

## 4. Containers (C4 level 2)

One Docker container with several processes.

```mermaid
flowchart TD
    C[Client] -->|HTTP, OpenAI transcription API| M
    subgraph S[Audio service container]
        M[Main process<br/><i>Python, aiohttp</i>] -->|chunks and results, pipes| W1[Worker: Whisper turbo, GPU]
        M --> W2[Worker: Whisper large-v3, GPU]
        M --> W3[Worker: Parakeet, GPU]
        M --> W4[Worker: Parakeet, NPU]
        M -->|audio stream| F[ffmpeg<br/><i>one process for each decode</i>]
        MD[(Models folder)]
        T[(Temporary audio files)]
    end
    M -->|HTTP| P[Persona DB]
```

- **Main process:** the API, the decode, the split into chunks, the request list, the chunk scheduler, the merge of the chunk results, the speaker step.
- **Worker:** one process for each configuration. It holds one loaded model and transcribes one chunk at a time.
- **ffmpeg:** changes an upload to 16 kHz mono PCM.
- **Models folder:** the downloaded models and the compile caches of OpenVINO. It is a Docker volume.
- **Temporary audio files:** the decoded audio of each request, inside the container.

Each configuration has its own process because Whisper is about two times slower when other GPU models are loaded in the same process (section 9.3).

## 5. Components (C4 level 3)

### 5.1 Main process

```mermaid
flowchart TD
    subgraph M[Main process]
        API[api] --> SEL[selection]
        API --> DEC[decoder]
        API --> RL[request list]
        DEC --> SPL[splitter]
        RL --> SCH[chunk scheduler]
        SCH --> WP[worker pool]
        WP --> MRG[merger]
        MRG --> SPK[speakers]
        SPK --> PC[persona client]
        API --> JOBS[job store]
    end
```

- **api:** the HTTP operations, the validation, the error answers.
- **selection:** finds the configuration and the class of a request from `model` and `preferences` (section 6.1.2).
- **decoder:** runs ffmpeg and writes the decoded audio to a temporary file.
- **splitter:** cuts the audio into chunks (section 6.1.4).
- **request list:** holds the accepted requests and applies the limits.
- **chunk scheduler:** decides which request gets its next chunk transcribed, and on which backend (section 6.1.3).
- **worker pool:** starts the worker processes, sends chunks, gets results, starts a worker again after a crash.
- **merger:** puts the chunk results in order and joins them (section 6.1.4).
- **speakers:** the speaker provider and the build of the dialogue (section 6.1.5).
- **persona client:** the calls to Persona DB.
- **job store:** the jobs and their results, in memory.

### 5.2 Worker

- **engine provider:** the interface to one speech engine. The configuration gives the provider and the backend of each worker.
  - **whisper:** OpenVINO GenAI `WhisperPipeline`. Timestamps on. The vocabulary prompt goes with each call.
  - **parakeet:** Parakeet TDT 0.6b v3 with OpenVINO. The feature step uses one CPU thread. The provider builds the word times from the token times.

## 6. Interfaces

### 6.1 Container interfaces

#### 6.1.1 HTTP API

HTTP on SERVICE_HOST (`127.0.0.1`), port SERVICE_PORT (38445). No authentication. The API follows the OpenAI transcription API, with added fields. A client that ignores the added fields works without change.

| Operation | Description |
| --- | --- |
| `POST /v1/audio/transcriptions` | Body: a multipart form (see "Request"). Transcribes audio of any length. The answer comes when all chunks are done. If the client closes the connection, the service cancels the request. |
| `POST /v1/audio/jobs` | The same form. Answer `202` `Job` at once, with the job ID and the state `queued`. |
| `GET /v1/audio/jobs/{id}` | `Job`: the state (`queued`, `running`, `done`, `failed`, `cancelled`), the number of chunks done and in total, and the result when the state is `done`. |
| `DELETE /v1/audio/jobs/{id}` | Cancels a job that is not done. Removes the job and its result. |
| `GET /v1/models` | The list of the allowed configurations (see "Configurations"). |
| Errors | The OpenAI error form: `error` with `message`, `type` and `code`. `400` for a bad request, `404`, `413` for an upload over MAX_UPLOAD (30 MB), `429` with the header `Retry-After` when the request list is full. `500` when a chunk fails ("Failures"). `400` for audio that the decoder cannot read. |

**Request.** Form fields:

| Field | Required | Description |
| --- | --- | --- |
| `file` | yes | The audio. Each format that ffmpeg reads. WAV with 16 kHz mono PCM skips the decode. |
| `model` | yes | The ID of a configuration, or `auto`. |
| `language` | no | ISO 639-1 code. It forces the language. Without it, the engine detects the language, if it can. |
| `prompt` | no | Vocabulary for the engine, if the engine supports it. |
| `response_format` | no | `json` (default): only `text`. `verbose_json`: all fields. Other values give `400`. |
| `preferences` | no | Added field. An ordered list of the labels `performance`, `quality`, `background`, separated by commas. |
| `speakers` | no | Added field. `none` (default), `identify` or `diarize`. |

A function that the configuration does not support is not an error. The result says that it was not possible.

**Result.** `verbose_json` returns:

| Field | Description |
| --- | --- |
| `text` | The full transcript. |
| `language` | The language with the most audio, or `null` if the engine detects none. |
| `duration` | The length of the audio in seconds. |
| `segments` | A list. Each segment has `start`, `end`, `text` and `language`. |
| `model` | Added field. The ID of each configuration that did the work. |
| `warnings` | Added field. A list, e.g. a merge that kept the text of an overlap two times. |
| `speakers_status` | Added field, only on request. `done` or `not_possible`, with a `reason`. |
| `speakers` | Added field, only on request. A list. Each entry has a label of this result (`S1`), `identity` (the ID in Persona DB, or `null`), `metadata` (or `null`) and `score`. |
| `dialogue` | Added field, only for `diarize`. A list of turns. Each turn has `speaker`, `start`, `end` and `text`. |

The result has no word list. The service uses word times only inside.

**Failures.** A worker that ends or gives an error during a chunk:

- The service starts the worker again and runs the chunk again, one time.
- If the chunk fails again, a synchronous request gets `500` with the error form. A job gets the state `failed`, with the error text. The other chunks of the request are not run.
- The other requests continue. A request on the same backend waits for the new worker.

**Jobs.** A job follows the same selection and scheduling rules as a synchronous request. The job store is in memory. A restart of the service loses each job. A result stays for JOB_RESULT_TTL (3600 s).

**Configurations.** A configuration is one engine with one model. It can name one backend. A configuration with no backend runs on each backend that has the model. Each one has:

| Property | Description |
| --- | --- |
| `id` | The value for `model`. |
| `engine`, `model_name` | E.g. `whisper`, `large-v3-turbo`. |
| `backend` | `GPU`, `NPU`, or not present. |
| `quality` | `fast` or `accurate`. |
| `max_chunk_s` | The maximum chunk length, with the overlap. |
| `capabilities` | `language_detection`, `prompt`, `word_times`. |

`GET /v1/models` returns only the allowed configurations, with these properties as added fields.

Default set:

| ID | Engine | Model | Backend | Quality | Max chunk | Language detection | Prompt |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `whisper-turbo-gpu` | whisper | large-v3-turbo | GPU | fast | 30 s | yes | yes |
| `whisper-large-v3-gpu` | whisper | large-v3 | GPU | accurate | 30 s | yes | yes |
| `parakeet-gpu` | parakeet | tdt-0.6b-v3 | GPU | fast | 32 s | no | no |
| `parakeet-npu` | parakeet | tdt-0.6b-v3 | NPU | fast | 32 s | no | no |
| `parakeet` | parakeet | tdt-0.6b-v3 | — | fast | 32 s | no | no |

Each configuration has word times. Each configuration with a backend is one worker, and all workers load at the start of the service. A configuration with no backend loads nothing. It uses the workers of the same engine and model.

The same model must behave in the same way on each backend: the same limits and the same capabilities. Thus the chunks of one request can run on different backends.

#### 6.1.2 Selection

The selection gives each request a configuration and a class.

**Class.** The speed labels are `performance` and `background`. If both are present, the first one wins.

| Class | Condition |
| --- | --- |
| performance | The speed label is `performance`. |
| background | The speed label is `background`. |
| normal | No speed label. |

**Configuration.**

- `model` is a configuration ID: the request uses only that configuration. The speed labels are allowed. The label `quality` gives `400`.
  - With a backend in the configuration, the request uses only that backend.
  - With no backend in the configuration, the request can use each backend that has the model.
- `model` is `auto`: the engine is DEFAULT_ENGINE (`whisper`). The service never selects between engines itself.
  - If `quality` comes before `performance`, or `performance` is not present, the model is the `accurate` one of the engine.
  - If `performance` comes before `quality`, or `quality` is not present, the model is the `fast` one.
  - If no label is present, the labels of DEFAULT_PREFERENCES (`performance`) apply.
  - If the engine has only one quality, `quality` has no effect.
  - The request can use each backend that has the selected model.

**Backend.**

The class limits the backends that the request can use:

- A performance request uses the GPU. It also uses the NPU, if its configuration allows.
- A normal request uses the GPU.
- A background request uses the NPU. It uses the GPU only if its model has no NPU configuration.

#### 6.1.3 Request list and chunk scheduler

**Request list.** The service accepts REQUEST_LIMIT (8) requests at a time, synchronous calls and jobs together. At most NON_PERFORMANCE_REQUEST_LIMIT (4) of them are not performance requests. A request over a limit gets `429` with `Retry-After` RETRY_AFTER (5 s). There is no other limit.

**Slots.** The scheduler has two slots: the GPU and the NPU. Each slot runs one chunk. A chunk that runs is never stopped.

**Rules.** When a slot is free, the scheduler selects the next chunk in this order:

1. **Performance.** The oldest performance request gets all its chunks before any other request. While a performance request is in work, no chunk of another request starts. If its configuration allows both backends, it uses both slots, and its chunks can finish out of order.
2. **Grace.** After the last performance request is complete, the GPU takes no chunk of another class for PERFORMANCE_PREFERENCE_REQUEST_GRACE (60 s). The NPU stays in use.
3. **Normal.** The oldest normal request gets its chunks on the GPU, one at a time, until it is complete.
4. **Background.** The oldest background request gets its chunks one at a time, until it is complete. It runs on the NPU beside a normal request on the GPU. A background request that needs the GPU runs only when no normal request waits.

Result of the rules: a voice command waits for at most one chunk of another request, and only when no performance request came in the grace time before it.

#### 6.1.4 Decode, split and merge

**Decode.**

- ffmpeg runs as one process for each upload. The main process stays free for connections.
- At most DECODE_CONCURRENCY (1) ffmpeg processes run at a time.
- The decoded audio goes to a temporary file. The service deletes it when the request ends.
- A request enters the request list at once. Its chunks are ready for the scheduler after the decode.

**Split.** The maximum chunk length is `max_chunk_s` of the configuration.

- Audio that is not longer than the maximum is one chunk.
- The splitter cuts at a silence that lies after the middle of the maximum chunk length. A voice activity detector finds the silence.
- If there is no such silence, the splitter cuts at the maximum length. The next chunk then starts OVERLAP (4 s) before the cut.

**Merge.** The merger puts the chunk results in the order of the audio.

- After a cut at a silence, it joins the texts.
- After a cut with an overlap, it looks for the same words in both texts, from the start of the overlap. It joins at the first match.
- With no match, it joins at the start of the overlap by the word times.
- With no match and no word times, it keeps both texts and adds a warning.

**Language.** Each chunk detects its own language. Each segment carries the language of its chunk.

#### 6.1.5 Speakers

- `identify`: one fingerprint for the whole audio. The result has one speaker. It needs no word times.
- `diarize`: the provider finds who spoke when. The service uses the word times of the engine to give each speaker their text. Without word times, the status is `not_possible`.

**Persona DB.** For each fingerprint the service calls Persona DB ([DESIGN of Persona DB](https://github.com/npstash/gustaw_persona_db/blob/main/sdd/DESIGN.md), section 6.1.1):

1. `POST /identify` with the fingerprint and the model ID.
2. A match: the result gets the identity, the metadata and the score. The service adds the audio of the speaker as a new sample of the identity.
3. No match: the service makes a new identity with the fingerprint and the audio of the speaker. The result gets the new identity with no metadata.
4. The service submits no audio that is shorter than MIN_SAMPLE_SECONDS (3 s).

If Persona DB is not reachable, the service returns the transcript. The speakers have no identity. `speakers_status` is `done` with the reason `persona_db_unavailable`.

#### 6.1.6 Command line

| Operation | Description |
| --- | --- |
| `run.sh download` | Downloads the models into the models folder. |
| `run.sh test` | Installs the test dependencies in a venv and runs the tests. |
| `update.sh` | Host: pulls the repository, builds the image and runs `docker compose up -d`. |

### 6.2 Component interfaces

| Component | Interface | Used by |
| --- | --- | --- |
| api | The operations of section 6.1.1 | clients |
| selection | The configuration and the class of a request (section 6.1.2) | api |
| decoder | Audio in, a temporary file of decoded audio out | api |
| splitter | Decoded audio in, chunks out (section 6.1.4) | request list |
| request list | Add a request, the limits, the state of each request | api, chunk scheduler |
| chunk scheduler | The next chunk and its backend (section 6.1.3) | worker pool |
| worker pool | Run a chunk on a worker; a result or an error | chunk scheduler |
| merger | Chunk results in, the result of the request out (section 6.1.4) | request list |
| speakers | The speakers of a request (section 6.1.5) | api |
| persona client | The calls to Persona DB (section 6.1.5) | speakers |
| job store | Store, read and delete a job and its result | api |
| engine provider | Load a model, transcribe a chunk (section 6.2.2) | worker |

#### 6.2.1 Speaker provider

The configuration value SPEAKER_PROVIDER (`none`) selects it. The interface has two functions:

| Function | In | Out |
| --- | --- | --- |
| fingerprint | Audio | One fingerprint and the ID of its model |
| diarize | Audio | A list of turns (start, end, speaker label) and one fingerprint for each speaker |

The provider `none` answers `not_possible` to both. A real provider is a later decision.

#### 6.2.2 Engine provider

The interface to one speech engine on one backend. The configuration gives the provider and the backend of each worker. **MISSING:** the functions of the interface.

## 7. Key flows

### 7.1 Voice command

```mermaid
sequenceDiagram
    participant C as Voice client
    participant M as Main process
    participant W as Worker (GPU)
    C->>M: POST /v1/audio/transcriptions (WAV, preferences)
    M->>M: selection: performance, one chunk
    M->>W: chunk (after a chunk that runs, if any)
    W-->>M: text, language, times
    M-->>C: result
    M->>M: start PERFORMANCE_PREFERENCE_REQUEST_GRACE
```

### 7.2 Long recording as a job

```mermaid
sequenceDiagram
    participant C as RAG client
    participant M as Main process
    participant F as ffmpeg
    participant W as Worker
    C->>M: POST /v1/audio/jobs (file, background)
    M-->>C: 202 job ID
    M->>F: decode
    F-->>M: PCM in a temporary file
    M->>M: split at silences
    loop each chunk, when the scheduler gives the slot
        M->>W: chunk
        W-->>M: text
    end
    M->>M: merge
    C->>M: GET /v1/audio/jobs/{id}
    M-->>C: done, result
```

## 8. Data model

### 8.1 State

- No state on disk except the models folder.
- In memory: the request list, the chunks that wait, the job store, the time of the last performance request.
- Temporary: one audio file for each request.

### 8.2 Configuration

`config/config.yaml` holds the default values. It holds no secrets. The service needs no vault.

| Key | Content |
| --- | --- |
| `server.host`, `server.port` | SERVICE_HOST, SERVICE_PORT |
| `configurations.<id>` | `engine`, `model`, `backend` (optional), `quality`, `max_chunk_s` |
| `models.<name>` | The Hugging Face repository and the revision of each model |
| `selection.default_engine`, `selection.default_preferences` | DEFAULT_ENGINE, DEFAULT_PREFERENCES |
| `requests.limit`, `requests.non_performance_limit`, `requests.retry_after_s` | REQUEST_LIMIT, NON_PERFORMANCE_REQUEST_LIMIT, RETRY_AFTER |
| `scheduler.performance_preference_request_grace_s` | PERFORMANCE_PREFERENCE_REQUEST_GRACE |
| `decode.concurrency`, `decode.max_upload_mb` | DECODE_CONCURRENCY, MAX_UPLOAD |
| `split.overlap_s` | OVERLAP |
| `jobs.result_ttl_s` | JOB_RESULT_TTL |
| `speakers.provider`, `speakers.min_sample_s` | SPEAKER_PROVIDER, MIN_SAMPLE_SECONDS |
| `persona_db.url` | PERSONA_DB_URL |

## 9. Deployment

### 9.1 Container

- One Docker container on nuc15, with the host network.
- Devices: `/dev/dri` (GPU) and `/dev/accel/accel0` (NPU). The image holds the user-space NPU driver.
- The image holds the code. `update.sh` on the host pulls, builds and starts the container. A restart of the container does not update the code.
- `compose.yaml` of this project defines the container, with the restart policy `unless-stopped`.
- The service downloads its models at the first start.

| Dependency | Container | Use |
| --- | --- | --- |
| Python 3.14, aiohttp | Main process | HTTP server |
| OpenVINO, OpenVINO GenAI | Workers | Inference on the GPU and the NPU |
| ffmpeg | Main process | Decode |
| A voice activity detector model | Main process | Split at a silence |
| Intel NPU driver (user space) | Workers | NPU |

### 9.2 Memory

Measured on nuc15 with the default set, one process for each configuration, idle after the load:

| Part | Memory |
| --- | --- |
| Processes | 2.7 GB |
| GPU (from system RAM) | 6.3 GB |
| NPU (from system RAM) | 1.7 GB |
| Total | 10.7 GB |

The first compile for the NPU after a model or driver change needs about 6 GB more for about 35 s.

### 9.3 Measurements on nuc15

The design rules come from these measurements (OpenVINO 2026.4.1, 30 s Polish clip, median):

| Measurement | Result |
| --- | --- |
| Whisper turbo, GPU, alone | 1.0 to 1.2 s |
| Whisper large-v3, GPU, alone | 4.2 s |
| Parakeet, GPU, alone | 0.23 to 0.29 s |
| Parakeet, NPU (32 s window), alone | 0.58 s |
| Whisper turbo while the NPU works | 1.31 s |
| Two chunks at the same time on the GPU | 1.03 to 1.24 times faster than in sequence; each chunk slower; one pair not reliable |
| Whisper turbo with four engines in one process | 1.87 to 1.93 s |
| Whisper turbo with four processes | 1.00 to 1.18 s |
| Whisper on the CPU, one thread | 21 to 35 s |
| Parakeet, one call with 63 s of audio | Text missing; 38 s was complete |
| Parakeet on the NPU | Only with a fixed input length |
| Parakeet, 8-bit model | Not usable |
| Stop of a chunk that runs | Whisper: only without timestamps. Parakeet: not possible. |

## 10. Architecture decisions

The decisions are in [ADL.md](ADL.md). This project has no ADR.

## 11. Open issues

- **MISSING:** the real speaker provider, and how the scheduler plans its work on the GPU or the NPU.
- **MISSING:** the voice activity detector of the splitter.
- Whisper large-v3 returned Croatian and wrong text for one 5.6 s Polish clip. Whisper turbo was correct.
- Not measured: the error rate of Parakeet for Polish on a large set.
- Not measured: Whisper and Parakeet with noise or silence.
- Not measured: the merge after a cut with an overlap.
- Not measured: the power use of the NPU against the GPU.

## 12. Default values

| Name | Default | Unit | Configuration key | Meaning |
| --- | --- | --- | --- | --- |
| SERVICE_HOST | `127.0.0.1` | — | `server.host` | Address that the service listens on |
| SERVICE_PORT | 38445 | — | `server.port` | Port of the service |
| DEFAULT_ENGINE | `whisper` | — | `selection.default_engine` | Engine for `model=auto` |
| DEFAULT_PREFERENCES | `performance` | — | `selection.default_preferences` | Labels of a request with `model=auto` and no labels |
| REQUEST_LIMIT | 8 | requests | `requests.limit` | Maximum number of requests in the request list |
| NON_PERFORMANCE_REQUEST_LIMIT | 4 | requests | `requests.non_performance_limit` | Maximum number of requests that are not performance requests |
| RETRY_AFTER | 5 | s | `requests.retry_after_s` | Value of the header `Retry-After` |
| PERFORMANCE_PREFERENCE_REQUEST_GRACE | 60 | s | `scheduler.performance_preference_request_grace_s` | Time after a performance request in which the GPU takes no other class |
| DECODE_CONCURRENCY | 1 | processes | `decode.concurrency` | Maximum number of ffmpeg processes |
| MAX_UPLOAD | 30 | MB | `decode.max_upload_mb` | Maximum size of an upload |
| OVERLAP | 4 | s | `split.overlap_s` | Overlap of two chunks after a cut with no silence |
| JOB_RESULT_TTL | 3600 | s | `jobs.result_ttl_s` | Time that the result of a job stays |
| SPEAKER_PROVIDER | `none` | — | `speakers.provider` | Speaker provider |
| MIN_SAMPLE_SECONDS | 3 | s | `speakers.min_sample_s` | Minimum audio length for a submission to Persona DB |
| PERSONA_DB_URL | `http://127.0.0.1:38446` | — | `persona_db.url` | Address of Persona DB |
