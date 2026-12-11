# Design — Audio service

This project uses the service variant of the SDD process. Section 6 defines the required behaviour of the service.

Not implemented: the speakers (section 6.1.5; [#1](https://github.com/npstash/gustaw_audio_service/issues/1), [#2](https://github.com/npstash/gustaw_audio_service/issues/2), [#3](https://github.com/npstash/gustaw_audio_service/issues/3)). The open work is in the [GitHub issues](https://github.com/npstash/gustaw_audio_service/issues). [ADR-20261115-service_split](https://github.com/npstash/voice_code/blob/main/sdd/adr/ADR-20261115-service_split.md) of voice_code describes the use of this service by voice_code.

## 1. Overview

The audio service changes speech to text for several clients. A client sends audio and gets the transcript. On request, the service also tells who spoke. The service shares one GPU and one NPU between all requests.

## 2. Architectural drivers

- Functional requirements: none. This project has no SRS.
- Quality attributes: none defined. This project has no QAS.
- Constraints:
  - Target host: one Intel GPU and one Intel NPU. No engine runs on the CPU.
  - The GPU runs one chunk at a time. The NPU runs one chunk at a time.
  - Whisper runs only on the GPU. Parakeet runs on the GPU and on the NPU. Each engine provider declares its backends (section 6.2.2).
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
        M[Main process<br/><i>Python, aiohttp, OpenVINO</i><br/>API, decode, split, preprocessing,<br/>scheduling, repetition check, merge] -->|chunks and results, pipes| W1[Worker: Whisper turbo, GPU]
        M --> W2[Worker: Whisper large-v3, GPU]
        M --> W3[Worker: Parakeet, GPU]
        M --> W4[Worker: Parakeet, NPU]
        M -->|audio stream| F[ffmpeg<br/><i>one process for each decode</i>]
        MD[(Models folder)]
        T[(Temporary audio files)]
    end
    M -->|HTTP| P[Persona DB]
```

- **Main process:** the API, the decode, the voice activity detector, the split into chunks, the preprocessing of each chunk, the request list, the chunk scheduler, the repetition check, the merge of the two chunk results of a combined configuration, the merge of the chunk results, the speaker step. Section 5.1 describes its components.
- **Worker:** one process for each worker configuration (section 6.1.1). It holds one loaded model and transcribes one chunk at a time.
- **ffmpeg:** changes an upload to 16 kHz mono PCM.
- **Models folder:** the downloaded models and the compile caches of OpenVINO. It is in the cache folder, a host folder (section 9.1).
- **Temporary audio files:** the decoded audio of each request, in a `tmpfs` of the container.

Each worker configuration has its own process.

- The main process starts each worker with `multiprocessing` in the `spawn` mode. Each worker has one pipe to the main process.
- The messages on the pipe are typed objects (section 6.2.4). A chunk goes on the pipe as float32 PCM.
- The worker pool starts the workers one after the other.
- The HTTP server opens only after each worker reports that its model is loaded.
- If a model does not load at the start, the service stops with an exit code that is not zero. Docker then starts it again.
- If a worker does not load its model at a restart, the ready requests of that worker fail. The worker pool starts the worker again at the next chunk for that worker.
- The worker pool runs a failed chunk again one time (section 6.2.3).

## 5. Components (C4 level 3)

### 5.1 Main process

```mermaid
flowchart TD
    subgraph M[Main process]
        API[api] --> SEL[selection]
        API --> DEC[decoder]
        API --> RL[request list]
        DEC --> SPL[splitter]
        SPL -->|audio longer than max_chunk_s| VAD[voice activity detector]
        SPL -->|chunks, speech probabilities| PRE[preprocessing]
        PRE -->|speech probabilities of a chunk| VAD
        PRE -->|joined speech parts| WP
        RL --> SCH[chunk scheduler]
        SCH --> WP[worker pool]
        WP -->|chunk results, time map| CR[chunk results]
        CR -->|one chunk result for each chunk| MRG[merger]
        MRG --> SPK[speakers]
        SPK --> PC[persona client]
        API --> JOBS[job store]
        API --> TR[transcription]
        TR --> SEL
        TR --> RL
        TR --> DEC
        TR --> PRE
        TR --> CR
    end
```

- **api:** the HTTP operations, the validation, the error answers.
- **selection:** finds the configuration and the class of a request from `model`, `language` and `priority` (section 6.1.2).
- **decoder:** runs ffmpeg and writes the decoded audio to a temporary file.
- **splitter:** cuts the audio into chunks (section 6.1.4).
- **voice activity detector:** the speech probabilities of audio, for the splitter and the preprocessing (section 6.2.5).
- **preprocessing:** finds the speech parts of each chunk, joins them for the workers, and maps the times of each chunk result back to the chunk (section 6.1.4, flow in section 7.3).
- **chunk results:** the repetition check of a chunk result, and the merge of the two chunk results of a combined configuration into one chunk result (section 6.1.4).
- **request list:** holds the accepted requests and applies the limits.
- **chunk scheduler:** decides which request gets its next chunk on a free slot (section 6.1.3).
- **worker pool:** starts the worker processes, sends chunks, gets results, starts a worker again after a failure, runs a failed chunk again one time (section 6.2.3).
- **merger:** joins the chunk results in the order of the chunks (section 6.1.4).
- **speakers:** the speaker provider and the build of the dialogue (section 6.1.5).
- **persona client:** the calls to Persona DB.
- **job store:** the jobs and their results, in memory.
- **transcription:** the owner of each request from its acceptance to its result: selection, request list, decode, split, preprocessing, chunk scheduler, worker pool, chunk results, merge (section 6.2.6).

### 5.2 Worker

- **worker loop:** loads the model, then transcribes the chunks of the pipe (section 6.2.4).
- **registry:** loads the engine provider of each engine from its reference in the section `engines` of the configuration file (section 8.2). The code uses no engine name.
- **engine provider:** the interface to one speech engine (section 6.2.2). The configuration gives the provider and the backend of each worker.
  - **whisper:** OpenVINO GenAI `WhisperPipeline`, with word timestamps on. Each call asks for segment times and word times. The vocabulary prompt goes with each call as `hotwords`. A request language goes to the call. Without it, the pipeline detects the language.
    - The construction sets `word_timestamps`. With the OpenVINO model cache on, it also sets the OpenVINO property `CACHE_DIR` (section 6.2.2).
    - Each call sets `return_timestamps`, `word_timestamps` and the task `transcribe`. A request language goes as the token `<|xx|>`.
    - Each call uses greedy decoding: the default of the pipeline.
    - The provider removes the white space at the start and the end of each text and word.
    - It limits each time to the chunk. A segment with an end before its start ends at the end of the chunk.
    - A result with no segments gives one segment for the full chunk, if its text is not empty.
    - The language of the chunk result is the detected language, else the request language.
  - **parakeet:** Parakeet TDT 0.6b v3 with OpenVINO. The model is the fp32 ONNX export of `istupakov/parakeet-tdt-0.6b-v3-onnx`: an encoder, a decoder with the joint network, and the vocabulary. OpenVINO reads the ONNX files at the load. The service converts no model.
    - **Features.** The provider computes the 128 mel features of the NeMo preprocessor with NumPy, on one CPU thread: pre-emphasis 0.97, a reflection of 256 samples at each end of the chunk (a chunk of one sample gets copies of that sample), a symmetric Hann window of 400 samples in an FFT of 512, a step of 160 samples, a Slaney mel filterbank, the log with the guard 2⁻²⁴, and a normalization of each feature over the frames of the chunk. Thus a chunk of N samples has N // 160 + 1 frames.
    - **Encoder.** The encoder has one static input of PARAKEET_WINDOW (30 s), 3001 frames, on the GPU and on the NPU. The provider pads the features of a chunk with zeros and gives the true frame count. A chunk with more than 3001 frames is a failed chunk. PARAKEET_WINDOW is the chunk limit of the provider (section 6.2.2). One encoder frame is PARAKEET_FRAME (80 ms) of audio.
    - **Decoder.** The decoder with the joint network runs on the backend of the encoder. The provider runs the greedy decode of the token-and-duration transducer (TDT): for each step, the joint network gives a token or blank and a duration of 0 to 4 encoder frames. The provider keeps each token with its frame. At most PARAKEET_MAX_SYMBOLS (10) tokens follow each other with no duration.
    - **Words.** The provider removes each special token of the vocabulary, e.g. `<unk>` or `<|pl|>`: a token that starts with `<` and ends with `>`. A word starts at a token that starts with `▁`. Its start is the frame of its first token. Its end is the frame of its last token plus the duration of that token, at least one frame. The provider limits each time to the chunk.
    - **Segments.** A segment ends after a word that ends with `.`, `?` or `!`, and at the end of the chunk. Its start and its end are the times of its first and its last word. Its text is its words, separated by one space.
    - **Language.** The model detects no language. The language of the chunk result is the request language, else none. The provider ignores the prompt.

## 6. Interfaces

### 6.1 Container interfaces

#### 6.1.1 HTTP API

HTTP on SERVICE_HOST (`127.0.0.1`), port SERVICE_PORT (38445). No authentication. The API follows the OpenAI transcription API. Some fields are extensions: they are not fields of the OpenAI API. The column "OpenAI field" of each table shows them. A client that ignores the extension fields works.

| Operation | Description |
| --- | --- |
| `POST /v1/audio/transcriptions` | Body: a multipart form (see "Request"). Transcribes audio of any length. The answer comes when all chunks are done. If the client closes the connection, the service cancels the request. |
| `POST /v1/audio/jobs` | The same form. Answer `202` `Job` at once, with the job ID and the state `queued`. |
| `GET /v1/audio/jobs/{id}` | `Job` (see "Jobs"). `404` for an unknown job. |
| `DELETE /v1/audio/jobs/{id}` | Cancels a job that is not done (see "Cancellation"). Removes the job and its result. `404` for an unknown job. |
| `GET /v1/models` | The list of the configurations and of the aliases (see "Configurations"). |
| Errors | The OpenAI error form: `error` with `message`, `type`, `code` and `param` (see "Errors"). |

**Request.** Form fields:

| Field | Required | OpenAI field | Description |
| --- | --- | --- | --- |
| `file` | yes | yes | The audio. Each format that ffmpeg reads. WAV with 16 kHz mono PCM skips the decode. |
| `model` | yes | yes | The ID of a configuration or an alias (section 6.1.2). |
| `language` | no | yes | ISO 639-1 code. It forces the language. Without it, the engine detects the language, if it can. |
| `prompt` | no | yes | Vocabulary for the engine, if the engine supports it. |
| `response_format` | no | yes | `json` (default): only `text`. `verbose_json`: all fields. Other values give `400`. |
| `priority` | no | no | `true` (default) or `false`. `true` makes a priority request (section 6.1.3). |
| `audio_preprocessing` | no | no | `true` (default) or `false`. With `true`, the workers get only the speech parts of each chunk (section 6.1.4). |
| `speakers` | no | no | `none` (default), `identify` or `diarize`. |

The body is `multipart/form-data`. Other content types give `400` `invalid_value`.

- A field that is not in the table has no effect.
- A field of the table that is two times in the form gives `400` `invalid_value`.
- The service ignores the white space at the start and the end of each text field.
- An empty `language`, `prompt`, `response_format`, `speakers`, `priority` or `audio_preprocessing` counts as not given.
- `priority` and `audio_preprocessing` accept only `true` and `false`. Another value gives `400` `invalid_value`.
- The service changes `language` to lowercase. Each worker of the configuration must know the language (section 6.1.2). The engine provider of the worker gives its languages (section 6.2.2).
- A text field is at most MAX_FIELD (64 KiB). A longer field gives `400` `invalid_value`.
- The body is at most MAX_UPLOAD (300 MB) and FORM_OVERHEAD (1 MiB). One MB of MAX_UPLOAD is 1 048 576 bytes.
- The service accepts each value of `speakers`. The result has no speaker fields: the speakers are not implemented ([#1](https://github.com/npstash/gustaw_audio_service/issues/1)).

A function that the worker of the request does not support is not an error. The result says that it was not possible. A `prompt` for a worker with no `prompt` capability has no effect. If the worker of the request, or the primary of a combined configuration, has no `prompt` capability, the result gets a warning with the code `prompt_ignored`. A guard without the capability gives no warning: the text comes from the primary.

**Result.** `verbose_json` returns:

| Field | OpenAI field | Description |
| --- | --- | --- |
| `text` | yes | The full transcript. |
| `language` | yes | The language with the most audio, or `null` if the engine detects none. |
| `duration` | yes | The length of the audio in seconds. |
| `segments` | yes | A list. Each segment has `start`, `end`, `text` and `language`. |
| `model` | no | A list with the configuration ID of each worker that did the work: one item, or two items for a combined configuration (primary, then guard). |
| `warnings` | no | A list. Each warning has `code` and `message`. The codes: `overlap_text_kept` (a merge kept the text of an overlap two times), `prompt_ignored` (the worker of the request, or the primary of a combined configuration, has no `prompt` capability). |
| `speakers_status` | no | Only on request. `done` or `not_possible`, with a `reason`. |
| `speakers` | no | Only on request. A list. Each entry has a label of this result (`S1`), `identity` (the ID in Persona DB, or `null`), `metadata` (or `null`) and `score`. |
| `dialogue` | no | Only for `diarize`. A list of turns. Each turn has `speaker`, `start`, `end` and `text`. |

The result has no word list. The service uses word times only inside. Each time of the result has TIME_DECIMALS (3) decimals.

**Errors.**

| Status | `type` | `code` | Cause |
| --- | --- | --- | --- |
| `400` | `invalid_request_error` | `invalid_value` | A missing or bad field: a `language` that a worker of the configuration does not know, a `response_format`, `speakers`, `priority` or `audio_preprocessing` value that is not known. |
| `400` | `invalid_request_error` | `decode_failed` | Audio that the decoder cannot read. |
| `404` | `invalid_request_error` | `model_not_found` | A `model` that is not a configuration and not an alias. |
| `404` | `invalid_request_error` | `job_not_found` | A job ID that is not in the job store. |
| `413` | `invalid_request_error` | `upload_too_large` | An upload over MAX_UPLOAD (300 MB). |
| `413` | `invalid_request_error` | `request_memory_exceeded` | An upload or decoded audio that does not fit into the free memory of the request (section 6.1.3). |
| `429` | `rate_limit_error` | `request_list_full` | The request list is full. The answer has the header `Retry-After`. |
| `500` | `server_error` | `chunk_failed` | A chunk failed two times (see "Failures"). |
| `500` | `server_error` | `internal_error` | Each other error of a request, e.g. a stopped worker pool. The service logs the error. |
| `503` | `server_error` | `service_stopping` | The service stops (section 6.1.6). A synchronous request that waits gets this answer too. |
| `404` | `invalid_request_error` | `unknown_url` | A path with no operation. |
| `405` | `invalid_request_error` | `method_not_allowed` | A method that the path does not have. |

`param` is the name of the form field of the error, or `null`. The answer `429` has `Retry-After` RETRY_AFTER (5 s).

**Failures.** A worker fails a chunk when it ends, gives an error, or gives no result in CHUNK_TIMEOUT (300 s). After the timeout, the worker pool stops the worker.

- The service starts the worker again and runs the chunk again, one time: a chunk runs at most CHUNK_ATTEMPTS (2) times. The chunk runs on the new worker before each other chunk of that worker.
- If the chunk fails again, a synchronous request gets `500` with the error form. A job gets the state `failed`, with the error. The other chunks of the request are not run.
- The other requests continue. A request of the same worker waits for the new worker.
- If the new worker does not load its model, each other ready request of that worker fails with the same error. A request that decodes and the requests of other workers continue. A request never moves to another worker.

**Cancellation.** A synchronous client closes the connection, or a client deletes a job that is not done:

- The request leaves the request list at once.
- The chunks of the request that did not start do not run.
- A chunk of the request that runs is not stopped. The service ignores its result.

**Jobs.** A job follows the same selection and scheduling rules as a synchronous request. The job store is in memory. A restart of the service loses each job. A job stays for JOB_RESULT_TTL (3600 s) after it is `done` or `failed`.

- `POST /v1/audio/jobs` checks the form, the selection and the request list before the answer. These errors give the same answers as a synchronous request. A decode error goes into the job.
- The answer `202` has the header `Location` with the path of the job.
- `DELETE` answers `200` with `id`, `object` (`audio.job.deleted`) and `deleted` (`true`).

`Job` has these fields:

| Field | Description |
| --- | --- |
| `id` | `job_` and a random UUID in hex. |
| `object` | `audio.job`. |
| `status` | `queued` (from the acceptance to the start of the first chunk), `running`, `done` or `failed`. |
| `created_at` | The time of the request, in Unix seconds. |
| `chunks_done` | The number of chunks done. |
| `chunks_total` | The number of chunks, or `null` before the split. |
| `result` | The result in the `response_format` of the request, or `null`. |
| `error` | The object in `error` of the error form (`message`, `type`, `code`, `param`), or `null`. |

**Configurations.** A configuration is a worker configuration or a combined configuration.

- A worker configuration fixes the engine, the model and the backend. It is one worker process.
- A combined configuration names two worker configurations on different backends. The model of one of them has the trait NO_HALLUCINATION (`no_hallucination`): this worker is the guard. The other worker is the primary. A combined configuration has no worker of its own (section 6.1.4, "Combined configuration").
- An alias is a name of a configuration. The configuration file gives the aliases. The alias DEFAULT_ALIAS (`default`) is required.

The model of a worker has `traits` and `max_chunk_s` (section 8.2). The code reads the traits and the facts of the engine providers (section 6.2.2). It uses no engine name and no model name. A worker has these properties:

| Property | Description |
| --- | --- |
| `id` | The value for `model`. |
| `engine`, `model_name` | E.g. `whisper`, `large-v3-turbo`. |
| `backend` | `GPU` or `NPU`. |
| `traits` | The traits of its model, e.g. `no_hallucination`. A list, also empty. |
| `max_chunk_s` | The maximum chunk length of its model, with the overlap. |
| `capabilities` | `language_detection`, `prompt`, `word_times`. |

`GET /v1/models` returns the OpenAI list form: `object` is `list`. `data` has the entries of the configurations in the order of the file, then the entries of the aliases in the order of the file.

- Each entry has the OpenAI fields `id`, `object` (`model`), `created` (the start time of the service) and `owned_by` (`gustaw_audio_service`).
- The other fields of an entry are extensions.
- The entry of a worker configuration has the properties above. `traits` and `capabilities` are lists.
- The entry of a combined configuration has the fields `primary` and `guard` (the IDs of its two worker configurations) and `max_chunk_s` (section 6.1.2).
- The entry of an alias has one more field `alias_of`: the ID of its configuration.

Default engines:

| Engine | Engine provider | Backends | Chunk limit |
| --- | --- | --- | --- |
| `whisper` | `gustaw_audio_service.worker.whisper:WhisperProvider` | GPU | none |
| `parakeet` | `gustaw_audio_service.worker.parakeet:ParakeetProvider` | GPU, NPU | PARAKEET_WINDOW (30 s) |

Default set of worker configurations:

| ID | Engine | Model | Backend | Traits | Max chunk | Language detection | Prompt |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `whisper-turbo-gpu` | whisper | large-v3-turbo | GPU | — | 30 s | yes | yes |
| `whisper-large-v3-gpu` | whisper | large-v3 | GPU | — | 30 s | yes | yes |
| `parakeet-gpu` | parakeet | tdt-0.6b-v3 | GPU | no_hallucination | 30 s | no | no |
| `parakeet-npu` | parakeet | tdt-0.6b-v3 | NPU | no_hallucination | 30 s | no | no |

Default combined configuration:

| ID | Primary | Guard |
| --- | --- | --- |
| `whisper-turbo-parakeet-combo` | `whisper-turbo-gpu` | `parakeet-npu` |

Default aliases:

| Alias | Configuration |
| --- | --- |
| `whisper` | `whisper-turbo-gpu` |
| `parakeet` | `parakeet-gpu` |
| `default` | `whisper-turbo-gpu` |

Each worker has word times. All workers load at the start of the service.

#### 6.1.2 Selection

The selection gives each request its configuration and its class.

- `model` is the ID of a configuration or an alias. An alias gives its configuration. Another value gives `404` `model_not_found`. An empty value gives `400` `invalid_value` with the param `model`.
- With `language`, each worker of the configuration must know the language. Else the request gets `400` `invalid_value` with the param `language`.
- Without `language`, a worker with the capability `language_detection` detects the language. The chunk results of another worker have no language.
- A prompt that a worker cannot use gives the result warning `prompt_ignored` (section 6.1.1).
- The service never selects a configuration by the audio, e.g. by its length.

**Class.** The field `priority` sets the class: priority (`true`, the default) or normal (`false`).

**Order of the errors.** The selection checks the fields in this order. The first error is the answer.

1. `model`: an empty value gives `400` `invalid_value`. An unknown value gives `404` `model_not_found`.
2. `language`: a language that a worker of the configuration does not know gives `400` `invalid_value`.

**Result.** The selection gives the configuration (one worker, or a primary and a guard), the class and the maximum chunk length: `max_chunk_s` of the model of the worker. For a combined configuration, it is the smaller value of the two models.

#### 6.1.3 Request list and chunk scheduler

**Request list.** The service accepts REQUEST_LIMIT (8) requests at a time, synchronous calls and jobs together. At most NON_PRIORITY_REQUEST_LIMIT (4) of them are not priority requests. A request over a limit gets `429` with `Retry-After` RETRY_AFTER (5 s).

**Memory.** The memory of all requests in the request list is at most MAX_REQUEST_MEMORY (4096 MB). The service has no limit of the audio time.

- The memory of a request is its upload until the end of its decode, then its decoded audio: float32 at 16 kHz, about 220 MB for each hour. The decoded audio is in a tmpfs (section 9.2).
- A request that is not a priority request can use MAX_REQUEST_MEMORY less PRIORITY_MEMORY_RESERVE (100 MB). Only priority requests can use the reserve.
- The free memory of a request is its limit less the memory of the other requests in the list.
- An upload over the free memory of its class gets `413` `request_memory_exceeded`. The request does not enter the list.
- The decoder stops when the upload and the decoded audio fill the free memory. The request then gets `413` `request_memory_exceeded`.
- Two decodes can run at a time, e.g. a WAV upload beside ffmpeg. Thus the service checks the limit again after each decode.
- A request frees its memory when it leaves the request list.

**Slots.** The scheduler has two slots: the GPU and the NPU. Each slot runs one chunk. A chunk that runs is never stopped. A request runs all its chunks on the slot of its worker, one chunk at a time. Thus its chunk results arrive in the order of the audio.

- A chunk of a combined request runs on both slots at the same time: the primary on its slot, the guard on its slot. It starts only when both slots are free. The chunk ends when both results are there. A failure of one of the two chunks fails the request at this end.

**Ready requests.** A request is ready when its decode and its split are done. A chunk that runs again after a failure goes first on its worker ("Failures" in section 6.1.1).

**Rules.** When a slot is free, the scheduler selects the next chunk in this order:

1. **Priority.** The oldest priority request gets all its chunks before each other request. Priority requests run in arrival order. From the acceptance of a priority request to its end, no chunk of another request starts on any slot. This also applies during its decode. All slots also stay locked while a chunk of a priority request runs, also after that request ended.
2. **Grace.** The grace starts when the last chunk of the last priority request with a started chunk ends. This also applies when that request fails or is cancelled after the start of a chunk. A priority request with no chunk that started starts no grace, e.g. after a failure of its decode or its split, or a cancellation before its first chunk. For PRIORITY_GRACE (60 s), the GPU takes no chunk of a normal request. The NPU stays in use, except for a combined normal request: it needs the GPU too.
3. **Normal.** The oldest ready normal request gets its chunks on the slot of its worker, one at a time.

Details of the rules:

- The order of the classes is priority, then normal.
- A normal request that started keeps its slot until it is complete, against the other normal requests.
- A priority request gets the slot after the chunk that runs.
- The scheduler skips a normal request that is not ready. An older request that becomes ready later waits.

Result of the rules: a voice command waits for at most one chunk of another request, and only when no priority request came in the grace time before it.

#### 6.1.4 Decode, split and merge

**Decode.**

- ffmpeg runs as one process for each upload. The main process stays free for connections.
- At most DECODE_CONCURRENCY (1) ffmpeg processes run at a time.
- The decoded audio goes to a temporary file: raw float32 little-endian PCM, 16 kHz, mono. The service deletes the file when the request ends.
- A WAV upload with 16 kHz mono 16-bit PCM skips ffmpeg. The main process changes its samples to the same file format.
- If ffmpeg cannot read the upload, the request gets `400` with the code `decode_failed`. An upload with no audio samples gets the same answer.
- The decode gets a maximum number of samples: the free memory of the request less its upload (section 6.1.3). ffmpeg gets a time limit of this number of samples and DECODE_LIMIT_MARGIN (160 samples). The WAV fast path compares the number of samples before it writes the file.
- A request enters the request list at once. Its chunks are ready for the scheduler after the decode.

**Split.** The maximum chunk length is the maximum chunk length of the configuration (section 6.1.2).

- Audio that is not longer than the maximum is one chunk. The splitter runs no voice activity detector on it.
- The voice activity detector is Silero VAD v6.2 in the if-less ONNX format (opset 18). OpenVINO runs it in the main process on the device VAD_DEVICE (`CPU`). The model compiles only on the CPU plugin: the GPU and NPU plugins of the target host reject it.
- A silence is a pause of MIN_SILENCE (0.3 s) or longer.
- The window of a cut starts at the middle of the maximum chunk length and ends at the maximum. The splitter selects the last silence in the window. It cuts at the middle of that silence.
  - A silence that lies partly in the window counts with its part in the window. The cut is at the middle of that part.
  - The window of a chunk after a cut with an overlap starts at the start of that chunk, with its overlap.
- If there is no silence in the window, the splitter cuts at the maximum length. The next chunk then starts OVERLAP (4 s) before the cut.

**Preprocessing.** With `audio_preprocessing` `true`, each worker gets only the speech parts of each chunk. Section 7.3 shows the flow.

- The voice activity detector gives the speech probabilities of the chunk. The splitter gives them for audio that it split. Else the service runs the detector on the chunk, in a thread.
- The service finds the speech parts of each chunk after the split. The request is ready after this step.
- A speech part is a run of speech frames with the hysteresis of the splitter (section 6.2.5). Only the part of a speech part in the chunk counts. Each part gets PREPROCESS_MARGIN (0.2 s) before and after it, inside the chunk. Parts that touch or overlap become one part.
- The worker gets the speech parts of the chunk, joined in their order, with no gap.
- A time map changes each word time and each segment time of the chunk result back to the time of the chunk. A start time at a join goes to the part after it, an end time to the part before it. The merger thus gets times of the uploaded audio.
- A chunk with no speech part gets an empty chunk result: no text, no language, no segments and an empty word list. No worker runs it, and it uses no slot. A request whose other chunks have no speech part completes at once, also in the grace time.
- The service applies no noise removal.

**Repetition check.** Each chunk result of a worker whose model has no trait NO_HALLUCINATION (`no_hallucination`) gets a check. A repetition is a phrase of REPEAT_WORDS (6) words that occurs more than REPEAT_MAX (3) times. The words are normalized: lowercase and with no punctuation.

- The check counts only occurrences that do not overlap, from left to right.
- A word of only punctuation is not a word of a phrase. It goes with the occurrence before it.
- The check uses the words of the chunk result. Without word times, it uses the words of the texts of the segments.
- A segment that loses a word gets the text of its other words. A segment with no word left goes away.

- A worker configuration: the first occurrence of each repeated phrase stays. The service removes the other occurrences from the words, the segments and the text of the chunk result. It decodes no chunk again.
- A combined configuration: see "Combined configuration".

**Combined configuration.** The service merges the two chunk results of each chunk into one chunk result. Then the merger joins the chunks as for a worker configuration.

- A primary chunk result with a repetition is replaced by the guard chunk result.
- Else the primary text stays. The service removes the primary words in each time range of at least GUARD_GAP (1 s) in which the guard has no word. The range is in the chunk, also at its start and its end. A word is in the range if its middle is in it. The service removes these words also from the segments and the text.
- The language of the merged chunk result is the language of the primary.
- Both chunk results need word times. Without the word times of one of them, the primary chunk result stays as it is.

**Merge.** The merger joins the chunk results in the order of the chunks. All times of the result are from the start of the audio.

- After a cut at a silence, it joins the texts.
- After a cut with an overlap, it compares normalized words: lowercase and with no punctuation.
  - It takes the words of the first chunk that lie in the overlap by their word times.
  - It looks for the first run of MERGE_MIN_MATCH_WORDS (2) words that is in both texts.
  - It joins the first chunk up to the match with the second chunk from the match.
  - It removes or shortens the segments of the second chunk before the join.
- With no match, it joins at the start of the overlap by the word times.
- With no match and no word times, it keeps both texts and adds a warning.
- A match needs the word times of both chunks. Without the word times of the second chunk, the merger joins at the start of the overlap. Only without the word times of the first chunk does it keep both texts.
- The text of the result is the texts of its segments, separated by one space.

**Language.** Each chunk detects its own language. Each segment carries the language of its chunk. The language of the result is the language with the most audio. The count uses the length of each chunk with no overlap. If two languages have the same amount of audio, the first one in the audio wins.

#### 6.1.5 Speakers

- `identify`: one fingerprint for the whole audio. The result has one speaker. It needs no word times.
- `diarize`: the provider finds who spoke when. The service uses the word times of the engine to give each speaker their text. Without word times, the status is `not_possible`.
- With `diarize`, a configuration with a worker that has no capability `word_times` gives `400` `invalid_value`, right after the check of `language` (section 6.1.2). Not implemented ([#1](https://github.com/npstash/gustaw_audio_service/issues/1)).

**Persona DB.** For each fingerprint the service calls Persona DB ([DESIGN of Persona DB](https://github.com/npstash/gustaw_persona_db/blob/main/sdd/DESIGN.md), section 6.1.1):

1. `POST /identify` with the fingerprint and the model ID.
2. A match: the result gets the identity, the metadata and the score. The service adds the audio of the speaker as a new sample of the identity.
3. No match: the service makes a new identity with the fingerprint and the audio of the speaker. The result gets the new identity with no metadata.
4. The service submits no audio that is shorter than MIN_SAMPLE_SECONDS (3 s).

If Persona DB is not reachable, the service returns the transcript. The speakers have no identity. `speakers_status` is `done` with the reason `persona_db_unavailable`.

#### 6.1.6 Command line

| Operation | Description |
| --- | --- |
| `python -m gustaw_audio_service [--config FILE] download` | Downloads each model of the configuration that is not in the models folder (section 9.1). |
| `python -m gustaw_audio_service [--config FILE] serve` | Downloads the models, then starts the service. The image runs `serve`. SIGTERM and SIGINT stop it. |
| `run.sh download [--config FILE]` | In the venv of the project: `download`. It gives its options to the command before the sub-command. |
| `run.sh test [pytest args]` | Installs the test dependencies in a venv and runs the tests. The tests with the mark `target` do not run. On the target host, `-m target` selects them. |
| `prepare.sh [--dry-run] [--override FILE]` | Host, in the deploy bundle: makes the host folders, copies `compose.yaml` into the deploy folder and writes `.env` beside it (section 9.1). |

- `--config` selects the configuration file (section 8.2).
- `download` writes the name of the configuration file and of the models folder to the error output. Then it writes one line for each model: `<name>: downloaded` or `<name>: present`.
- A configuration that is not valid or a failed download stops the command with exit code 1. The error output then has a line that starts with `error:`.

`serve` does these steps:

1. It loads the voice activity detector, then starts the worker pool. A failed load stops `serve` with exit code 1 and an `error:` line. After a SIGTERM or SIGINT during the load, it stops the worker pool and ends with exit code 0.
2. It opens the HTTP server. A port that is in use stops `serve` with exit code 1.
3. At SIGTERM or SIGINT, it closes the listening socket. Each new request on an open connection gets `503` `service_stopping`.
4. It cancels each request and removes each job. A synchronous request that waits gets `503`.
5. It waits SHUTDOWN_TIMEOUT (10 s) at most for the handlers. Then it stops the worker pool and ends with exit code 0.

The container gives the stop CONTAINER_STOP_GRACE (30 s) before Docker kills the process.

### 6.2 Component interfaces

| Component | Interface | Used by |
| --- | --- | --- |
| api | The operations of section 6.1.1 (`main/api.py`, `main/forms.py`, `main/responses.py`) | clients |
| transcription | Submit a request, its state and progress, its result, cancel (section 6.2.6) | api |
| selection | The configuration, the workers and the class of a request (sections 6.1.2, 6.2.6) | transcription, api |
| decoder | Audio in, a temporary file of decoded audio out (section 6.2.5) | transcription |
| splitter | Decoded audio in, chunks out (sections 6.1.4, 6.2.5) | transcription |
| voice activity detector | Audio in, speech probabilities out (section 6.2.5) | splitter, transcription |
| preprocessing | The speech parts of a chunk, the joined audio and the time map (section 6.1.4, `main/preprocess.py`) | transcription |
| chunk results | The repetition check and the merge of a combined configuration (section 6.1.4, `main/chunk_results.py`) | transcription |
| request list | Add a request, the limits, the state of each request (section 6.2.6) | transcription, chunk scheduler |
| chunk scheduler | The request of the next chunk on a free slot (sections 6.1.3, 6.2.6) | transcription |
| worker pool | Start the workers, the capabilities and languages, run a chunk on a worker, restart a worker, stop (section 6.2.3) | transcription, api |
| worker | The messages on the pipe (section 6.2.4) | worker pool |
| merger | Chunk results in, the result of the request out (sections 6.1.4, 6.2.5) | transcription |
| speakers | The speakers of a request (section 6.1.5) | api |
| persona client | The calls to Persona DB (section 6.1.5) | speakers |
| job store | Store, read and delete a job and its result (`main/jobs.py`) | api |
| engine provider | Load a model, transcribe a chunk (section 6.2.2) | worker |

The value types and the errors of sections 6.2.2 and 6.2.3 are in the module `shared.py`. It imports no other module of the service.

#### 6.2.1 Speaker provider

The configuration value SPEAKER_PROVIDER (`none`) selects it. The interface has two functions:

| Function | In | Out |
| --- | --- | --- |
| fingerprint | Audio | One fingerprint and the ID of its model |
| diarize | Audio | A list of turns (start, end, speaker label) and one fingerprint for each speaker |

The provider `none` answers `not_possible` to both. The real provider is open (section 11).

#### 6.2.2 Engine provider

The interface to one speech engine on one backend. The configuration gives the provider and the backend of each worker.

| Function or property | In | Out |
| --- | --- | --- |
| backends | — | The backends that the engine can run on: items of BACKENDS |
| chunk limit | — | The maximum chunk length in seconds that the engine accepts, or none for no limit |
| capabilities | — | `language_detection`, `prompt`, `word_times` |
| languages | The model folder | The language codes that the model accepts, or none for no limit |
| load | The model folder, the backend, and the folder of the OpenVINO model cache or none | — |
| transcribe | Audio (float32 PCM, 16 kHz, mono), the language or none, the prompt or none | A chunk result |

- The capabilities do not depend on the load.
- The backends and the chunk limit are facts of the provider class. The configuration reads them with no instance and no load (section 8.2).
- The whisper provider runs on the GPU and has no chunk limit. The parakeet provider runs on the GPU and the NPU, with the chunk limit PARAKEET_WINDOW (30 s).
- `languages` loads no model and imports no inference library. The whisper provider reads the keys of `lang_to_id` in `generation_config.json` of the model folder, e.g. `<|pl|>` for `pl`. Without this file or key, it gives the 100 language codes of Whisper large-v3.
- The parakeet provider gives the fixed list of the 25 languages of Parakeet TDT 0.6b v3: `bg`, `cs`, `da`, `de`, `el`, `en`, `es`, `et`, `fi`, `fr`, `hr`, `hu`, `it`, `lt`, `lv`, `mt`, `nl`, `pl`, `pt`, `ro`, `ru`, `sk`, `sl`, `sv`, `uk`. A request language only labels the result.
- An error of load is a failed load. An error of transcribe is a failed chunk.
- With a cache folder, the provider gives it to OpenVINO as the property `CACHE_DIR`. The whisper provider puts it into the options of `WhisperPipeline`. The parakeet provider puts it into the compile configuration of each model.
- With no cache folder, the provider gives no `CACHE_DIR` to OpenVINO. OpenVINO then compiles the model at each load.
- A provider without the capability `prompt` ignores the prompt.
- The section `engines` of the configuration file gives the provider of each engine name, as `<module>:<class>` (section 8.2). The registry imports the module and returns the class.

A chunk result has these fields. All times are in seconds from the start of the chunk.

| Field | Description |
| --- | --- |
| `text` | The text of the chunk. |
| `language` | The detected or forced language, or none. |
| `segments` | A list. Each segment has `start`, `end` and `text`. |
| `words` | A list, or none. Each word has `start`, `end` and `word`. |

#### 6.2.3 Worker pool

The worker pool has one worker for each worker configuration (section 6.1.1). A combined configuration has no worker. The functions are coroutines of the event loop of the main process. They do not block the loop: the calls on the pipes and the processes run in threads.

| Function | In | Out |
| --- | --- | --- |
| start | — | — when each worker is ready, else `WorkerLoadError` |
| capabilities | A configuration ID | The capabilities of section 6.2.2 |
| languages | A configuration ID | The languages of section 6.2.2. `start` reads them after the load of each worker. |
| run | A configuration ID, audio (float32 PCM, 16 kHz, mono), the language or none, the prompt or none | A chunk result (section 6.2.2), else `ChunkFailedError` |
| restart | A configuration ID | — when the new worker is ready, else `WorkerLoadError` |
| stop | — | — |

**Start.** The pool starts the workers one after the other. It waits for the load of each model, with no time limit. If a model does not load, the pool stops each worker and raises `WorkerLoadError`.

Each worker gets the value of RUNTIME_LAYER_CACHING (true) of its configuration (section 8.2). A restart of a worker uses the same value.

**Run.** A worker runs one chunk at a time. The calls for one worker wait in arrival order.

- A chunk fails when the engine provider gives an error, the process ends, or the worker gives no result in CHUNK_TIMEOUT (300 s).
- After a failure, the pool stops the worker. It starts a new worker and runs the chunk on it again, before each other chunk of that worker.
- If the chunk fails again, `run` raises `ChunkFailedError` with the reason of the second failure. The next chunk of that worker starts a new worker.
- If the new worker does not load its model, `run` raises `ChunkFailedError` with the reason `load_failed`. The transcription then fails each ready request of that worker. The next chunk of that worker starts a new worker.
- The one retry is in the pool. `ChunkFailedError` fails the request (section 6.1.1, "Failures"). The chunk scheduler does not run the chunk again.

**Stop of a worker.** The pool sends `Shutdown` and waits for WORKER_STOP_GRACE (5 s). Then it sends SIGTERM and waits for WORKER_STOP_GRACE again. Then it sends SIGKILL. After a failure, it starts with SIGTERM.

**Cancellation.** A cancelled call of `run` does not stop its chunk. The worker finishes the chunk, and the pool ignores the result. After a failure of that chunk, the pool does not run it again. A cancelled call of `start` or `restart` does not stop its load. Call `stop` to end it.

**Restart and stop.** `restart` waits for a chunk that runs, then replaces the worker. After a failed load of `restart`, the next chunk of that worker starts a new worker. `stop` kills the process of a worker with a running chunk; that call of `run` raises `WorkerPoolStoppedError`. `stop` also kills the process of a worker that loads its model; that call of `start`, `restart` or `run` raises the same error. A call of `run` that waits for a worker and each later call raise the same error. `stop` returns when each call of the pool has ended.

**Errors.**

| Error | Fields | Cause |
| --- | --- | --- |
| `ChunkFailedError` | Configuration ID, reason (`error`, `exit`, `timeout`, `load_failed`), detail, number of runs | The chunk failed two times, or the new worker did not load its model |
| `WorkerLoadError` | Configuration ID, detail | A model did not load at `start` or `restart` |
| `WorkerPoolStoppedError` | — | A call of `run` or `restart` during or after `stop` |
| `UnknownConfigurationError` | Configuration ID | A configuration ID with no worker |
| `ValueError` | — | Audio that is not one-dimensional float32 with samples |

#### 6.2.4 Worker

The worker process holds one engine provider. The messages on the pipe are dataclasses. The pipe pickles them.

| Message | Direction | Fields |
| --- | --- | --- |
| `TranscribeRequest` | main process to worker | Chunk ID, audio (a float32 numpy array), language or none, prompt or none |
| `Shutdown` | main process to worker | — |
| `Ready` | worker to main process | — |
| `LoadFailed` | worker to main process | Error |
| `ChunkDone` | worker to main process | Chunk ID, chunk result |
| `ChunkError` | worker to main process | Chunk ID, error |

1. The worker sets the compile caches of its configuration (section 9.1). It loads the model of its configuration. With the OpenVINO model cache off, the load gets no cache folder (section 6.2.2).
2. After the load, it sends `Ready`. After a failed load, it sends `LoadFailed` and ends with the exit code 1.
3. For each `TranscribeRequest`, it sends `ChunkDone`, or `ChunkError` after an error of the provider. Then it waits for the next message.
4. At `Shutdown` or a closed pipe, it ends with the exit code 0. Another object on the pipe ends it with the exit code 2.

The worker ignores SIGINT: the main process stops the workers.

#### 6.2.5 Decoder, splitter and merger

The interfaces are abstract classes in the modules `main/decoder.py`, `main/splitter.py`, `main/merger.py` and `main/vad.py`. The functions with `async` are coroutines of the event loop of the main process. They do not block the loop.

**Decoder.** `FfmpegDecoder` implements it.

| Function | In | Out |
| --- | --- | --- |
| `decode` (`async`) | The upload as bytes, the maximum number of samples or none | `DecodedAudio`, else `DecodeError`, else `AudioLimitError` for more samples than the maximum |

- The decoder writes the decoded audio into the temporary audio folder (section 9.1).
- A WAV with 16 kHz mono 16-bit PCM and no compression goes through the fast path in a thread. Each other upload goes through ffmpeg.
- A WAV with no samples in its data chunk also goes through ffmpeg. A recorder that writes a stream can give the data size 0, and ffmpeg then reads to the end of the file.
- For ffmpeg, the decoder first writes the upload into a temporary input file in the same folder. ffmpeg decodes the first audio stream. It mixes the channels to their mean. The decoder deletes the input file after ffmpeg.
- DECODE_CONCURRENCY (1) limits only the ffmpeg processes. The fast path does not wait for them.
- A cancelled call kills ffmpeg and deletes the files of the call.
- `DecodeError` has the field `detail`: the exit code and the last DECODE_ERROR_DETAIL (500 characters) of the error output of ffmpeg, or "no audio samples". The api answers `400` `decode_failed`.
- Other errors, e.g. no ffmpeg program, are not `DecodeError`.

`DecodedAudio` owns the temporary file of one request.

| Function or property | Out |
| --- | --- |
| `path`, `sample_count`, `duration_s` | The file, the number of samples, the length in seconds |
| `samples()` | All samples as a read-only array that maps the file |
| `read(chunk)` | A copy of the samples of the chunk, for the worker pool |
| `close()` | Deletes the file. A second call has no effect. |

The owner of the request calls `close` when the request ends: after the merge, a failure or a cancellation. `DecodedAudio` is also a context manager that calls `close`. `samples` and `read` raise `ValueError` after `close`.

**Splitter.** `VadSplitter` implements it, with a voice activity detector, OVERLAP (4 s) and MIN_SILENCE (0.3 s).

| Function | In | Out |
| --- | --- | --- |
| `split` (`async`) | `DecodedAudio`, `max_chunk_s` of the configuration | `Split`: the chunks in the order of the audio, and the speech probabilities of the full audio, or none if the splitter did not run the detector |

- The caller does not close the audio before `split` returns.
- Audio longer than the maximum goes through the voice activity detector one time, in a thread. Then the splitter finds the silences and plans the cuts (section 6.1.4).
- The overlap must be shorter than half of the maximum chunk length. Else `split` raises `ValueError`, also for audio that is not longer than the maximum.

A `Chunk` has these fields. The positions are sample indices from the start of the audio.

| Field | Description |
| --- | --- |
| `index` | The position of the chunk in the audio, from 0 |
| `start`, `end` | The first sample, and the sample after the last one |
| `overlap` | The number of samples at the start that the chunk before also has. It is 0, except after a cut of the kind `overlap`. |
| `cut_before` | `none` (the first chunk), `silence` or `overlap` |

The properties `start_s`, `end_s`, `overlap_s` and `duration_s` give the same values in seconds.

**Voice activity detector.** The interface has one function. `OpenVinoVad` implements it with the model VAD_MODEL (`silero-vad`) of the configuration: the file `silero_vad_op18_ifless.onnx` of Silero VAD v6.2. The tests use a fake.

| Function | In | Out |
| --- | --- | --- |
| `speech_probabilities` | Audio (float32 PCM, 16 kHz, mono) | One speech probability for each frame of VAD_FRAME (512 samples) |

- The call blocks. Two calls can run at the same time: each call has its own infer request and its own state.
- The frame handling follows `OnnxWrapper` of silero-vad v6.2.3. Each input has VAD_CONTEXT (64 samples) of the frame before, then VAD_FRAME new samples. The first frame has zeros before it.
- The state goes from each frame to the next. The last frame is padded with zeros.
- The ports of the model are `input` ([1, 576] float32), `state` ([2, 1, 128] float32) and `sr` (int64, 16000). The outputs are `output` (the probability) and `stateN` (the new state). The model has dynamic shapes, and the detector uses no reshape.
- `load` compiles the model on VAD_DEVICE (`CPU`). The first call loads it if `load` did not run. The module imports `openvino` only in `load`.
- Before each import of `openvino` or `openvino_genai`, the service blocks the import of `openvino.tools.ovc`. That module sends telemetry from a child process that `multiprocessing` makes with `fork`. The service does not convert models.

The splitter finds the silences with a hysteresis of the defaults of `get_speech_timestamps` of silero-vad v6.2.3:

- A frame with VAD_SPEECH_THRESHOLD (0.5) or more starts speech. A frame below VAD_SILENCE_THRESHOLD (0.35) ends it. A frame between the two values keeps the state of the frame before.
- Each frame that is not speech is a pause, also the frames before the first speech.
- A pause of MIN_SILENCE (0.3 s) or longer is a silence. The last silence ends at the last sample.

**Merger.** `OverlapMerger` implements it, with MERGE_MIN_MATCH_WORDS (2).

| Function | In | Out |
| --- | --- | --- |
| `merge` | Each chunk of the request with its chunk result (section 6.2.2), in the order of the chunks | `Transcript`, else `ValueError` if the order is wrong or a chunk is missing |

- The merger joins at a time. Before the join, it keeps the words and the segments of the first chunk that start before the join. After the join, it keeps the words and the segments of the second chunk that start at the join or later.
- A segment across the join gets the end or the start of the join. Its text is the words that it keeps.
- A chunk result with a text and no segments gives one segment for the full chunk.

`Transcript` has these fields. All times are in seconds from the start of the audio.

| Field | Description |
| --- | --- |
| `text` | The texts of the segments, separated by one space |
| `language` | The language with the most audio, or none |
| `duration_s` | The end of the last chunk |
| `segments` | Each segment has `start`, `end`, `text` and `language` |
| `words` | Each word has `start`, `end` and `word`; none if a chunk has no word times. Only for the service. |
| `warnings` | Each warning has `code` and `message`. The code `overlap_text_kept`: the text of an overlap can be in the result two times. |

**Use by the request owner.** The transcription (section 6.2.6) does these steps for each request:

1. `decode` the upload with the maximum number of samples of the request. `DecodeError` gives `400` `decode_failed`. `AudioLimitError` gives `413` `request_memory_exceeded`.
2. `split` the audio with `max_chunk_s` of the configuration. With `audio_preprocessing`, find the speech parts of each chunk (sections 6.1.4 and 7.3).
3. For each chunk in the order of the audio, `read` its audio and give it to `run` of the worker pool (section 6.2.3).
4. `merge` the chunk results in the order of the chunks.
5. `close` the audio in each case.

#### 6.2.6 Transcription, selection, request list and chunk scheduler

The interface is the abstract classes of `main/transcription.py`. `ScheduledTranscriptionService` of `main/service.py` implements it. The functions with `async` are coroutines of the event loop of the main process. Each step runs in that loop. The only threads are the threads of the decoder, the splitter, the voice activity detector of the preprocessing and the worker pool.

**Transcription service.**

| Function | In | Out |
| --- | --- | --- |
| `submit` (`async`) | The upload as bytes, `TranscriptionForm` | `RequestHandle` at once, before the decode. Else `InvalidValueError`, `ModelNotFoundError` or `RequestListFullError` |
| `close` | — | — Cancels each request in the request list. A later `submit` raises `RuntimeError`. |

`TranscriptionForm` has the fields `model`, `language` and `prompt` (each one or none), `priority` and `audio_preprocessing` (booleans). The api validates the other fields.

`ScheduledTranscriptionService.from_config` makes the service from the configuration (section 8.2), the decoder, the splitter, the merger, the worker pool, the voice activity detector and a clock. Each worker configuration must have a worker in the pool, else `ValueError`.

**Request handle.**

| Function or property | Out |
| --- | --- |
| `selection` | The `Selection` of the request |
| `status` | `RequestState`: `queued`, `running`, `done` or `failed` (section 6.1.1, "Jobs"). A cancelled request keeps its state. |
| `cancelled` | True after `cancel` of a request that was not done or failed |
| `chunks_done`, `chunks_total` | The number of chunk results, and the number of chunks or none before the split |
| `configurations` | The configuration IDs of the workers of the request: one item, or the primary and the guard. The api writes them into `model` of the result. |
| `error` | The error of a failed request, or none |
| `transcript` | The `Transcript` of a done request, or none |
| `result()` (`async`) | The `Transcript` (section 6.2.5). Else the error of the request, or `RequestCancelledError` after `cancel`. |
| `cancel()` | — |

- A cancellation of a call of `result` does not cancel the request. The api calls `cancel` when a client closes the connection or deletes a job.
- `cancel` removes the request from the request list at once. A decode stops. During the split, the audio closes after the split returns. Else the audio closes at once.
- Each path closes the decoded audio: done, failed and cancelled.

**Errors.** The errors of `main/errors.py` are `ServiceError` with the fields `status`, `error_type`, `code`, `message` and `param`. The api maps each one 1:1 to the error form of section 6.1.1.

| Error | Status, `code` | Cause |
| --- | --- | --- |
| `InvalidValueError` | `400`, `invalid_value` | An empty `model`, a language that a worker of the configuration does not know, a value of `priority` or `audio_preprocessing` that is not `true` or `false` |
| `ModelNotFoundError` | `404`, `model_not_found` | A `model` that is not a configuration and not an alias |
| `RequestListFullError` | `429`, `request_list_full` | A limit of the request list. The field `retry_after_s` is RETRY_AFTER (5 s). |
| `DecodeFailedError` | `400`, `decode_failed` | `DecodeError` of the decoder |
| `RequestChunkFailedError` | `500`, `chunk_failed` | `ChunkFailedError` of the worker pool, in the field `cause` |

`RequestCancelledError` is not a `ServiceError`. Another error of a request, e.g. `WorkerPoolStoppedError`, is not a `ServiceError` either. The api answers it with `InternalServerError` (`500`, `internal_error`). The api adds `UploadTooLargeError` (`413`), `JobNotFoundError` (`404`) and `ServiceStoppingError` (`503`).

**Selection.** The module `main/selection.py` (section 6.1.2).

| Function | In | Out |
| --- | --- | --- |
| `Catalog.build` | The configurations, the models, the aliases, the worker pool | `Catalog`: the worker configurations, the combined configurations and the aliases. Else `ValueError` for a worker configuration with no worker in the pool, a model of a configuration with no `max_chunk_s`, a combined configuration that does not have exactly one worker with the trait `no_hallucination`, or an alias of an unknown configuration. |
| `Catalog.configuration` | The value of `model` | The configuration, else `InvalidValueError` (empty) or `ModelNotFoundError` |
| `select` | `Catalog`, the value of `model`, the language or none, `priority` | `Selection`, else `InvalidValueError` or `ModelNotFoundError` in the order of section 6.1.2 |

A `Worker` has the configuration ID, the engine, the model, the backend, the traits and `max_chunk_s` of the model, and the capabilities and the languages of the worker pool. `Selection` has the fields `model_id` (the value of `model`), `configuration_id`, `primary` (a `Worker`), `guard` (a `Worker`, or none for a worker configuration), `request_class` (`priority` or `normal`) and `max_chunk_s`.

**Request list.** `RequestList` of `main/requests.py` holds the requests in the order of acceptance. `add` raises `RequestListFullError` over REQUEST_LIMIT (8) or NON_PRIORITY_REQUEST_LIMIT (4). A request leaves the list when it is done, fails or is cancelled.

**Chunk scheduler.** `ChunkScheduler` of `main/scheduler.py` applies the rules of section 6.1.3.

| Function | In | Out |
| --- | --- | --- |
| `next_request` | A backend | The request that gets the next chunk on the free slot, or none |
| `start`, `end` | A request | — Notes the start and the end of a chunk on each slot of the request |
| `request_ended` | A request | — Releases the slots that it keeps, and starts the grace time for a priority request with a chunk that started and with no running chunk |
| `grace_remaining` | — | The seconds to the end of the grace time, or 0 |

The transcription asks the scheduler after each change: a request is ready, a chunk ends, a request ends, the grace time ends. A chunk end changes all states first, then the transcription asks the scheduler. The grace time uses a `Clock` of `main/clock.py`. The service uses the clock of the event loop. The tests use a fake clock.

**Chunks.** The transcription reads the audio of a chunk, applies the preprocessing of section 6.1.4 if the request asks for it, and calls `run` of the worker pool with the worker of the request, the request language and the prompt. For a combined request, it calls `run` for the primary and for the guard at the same time. Then it applies the time map, the repetition check and the merge of a combined configuration (section 6.1.4). Each chunk detects its own language if the request has no language.

- A chunk result of an ended request is ignored. The chunk keeps its slot until it ends.
- After the last chunk result, the merger gives the transcript. With a prompt and a worker or a primary with no `prompt` capability, the transcript gets the warning `prompt_ignored`.
- `ChunkFailedError` fails the request with `RequestChunkFailedError`. With the reason `load_failed`, each ready request of that worker fails too, with zero runs.

## 7. Key flows

### 7.1 Voice command

```mermaid
sequenceDiagram
    participant C as Voice client
    participant M as Main process
    participant W as Worker (GPU)
    C->>M: POST /v1/audio/transcriptions (WAV, model)
    M->>M: selection: priority (default), one chunk
    M->>W: chunk (after a chunk that runs, if any)
    W-->>M: text, language, times
    M-->>C: result
    M->>M: start PRIORITY_GRACE
```

### 7.2 Long recording as a job

```mermaid
sequenceDiagram
    participant C as RAG client
    participant M as Main process
    participant F as ffmpeg
    participant W as Worker
    C->>M: POST /v1/audio/jobs (file, model, priority=false)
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

### 7.3 Preprocessing of a chunk

The flow for a request with `audio_preprocessing` `true` (section 6.1.4, "Preprocessing").

```mermaid
sequenceDiagram
    participant T as Transcription
    participant S as Splitter
    participant V as Voice activity detector
    participant P as Preprocessing
    participant W as Worker pool
    participant R as Chunk results
    T->>S: split(audio, max_chunk_s)
    opt audio longer than max_chunk_s
        S->>V: speech probabilities of the full audio (thread)
    end
    S-->>T: chunks, speech probabilities or none
    loop each chunk
        opt the splitter gave no speech probabilities
            T->>V: speech probabilities of the chunk (thread)
        end
        T->>P: speech parts in the chunk, with PREPROCESS_MARGIN
        P-->>T: speech parts of the chunk
    end
    Note over T: The request is ready.
    loop each chunk, in the order of the audio
        alt no speech part
            T->>T: empty chunk result; no worker, no slot
        else speech parts
            T->>P: join the speech parts
            P-->>T: joined audio, time map
            T->>W: run(joined audio) on each worker of the request
            W-->>T: chunk results, times of the joined audio
            T->>P: apply the time map
            P-->>T: chunk results, times of the chunk
            T->>R: repetition check, merge of a combined configuration
            R-->>T: one chunk result
        end
    end
    T->>T: merger: the transcript
```

## 8. Data model

### 8.1 State

- No state on disk except the models folder.
- In memory: the request list, the chunks that wait, the job store, the time of the last priority request.
- Temporary: one audio file for each request.

### 8.2 Configuration

`config/config.yaml` of the project holds the default values. It holds no secrets. The service needs no vault.

The service uses the first file of this list. The selected file replaces the default file: the service does not merge the files.

1. The file of the option `--config`.
2. `gustaw_audio_service/config.yaml` in the configuration folder of the user, if it exists. The configuration folder is `XDG_CONFIG_HOME`, else `HOME/.config`. The service ignores a value that is not an absolute path.
3. `config/config.yaml` of the project.

A key that is not known, a missing key or a value of the wrong type stops the service. These also stop the service:

- an engine whose `provider` does not give a subclass of the engine provider interface that is not abstract;
- a worker configuration with no `engine`, no `model` or no `backend`;
- a worker configuration with an `engine` that is not a key of `engines`, or a `backend` that its engine provider does not support;
- a combined configuration that does not name two worker configurations on different backends;
- a combined configuration whose workers do not have exactly one model with the trait `no_hallucination`;
- a model of a configuration with no `max_chunk_s`;
- a model of a worker configuration with a `max_chunk_s` above the chunk limit of its engine provider;
- the key `runtime_layer_caching` on a combined configuration;
- a configuration file with no worker configuration;
- a VAD_MODEL that is not a key of `models`;
- an alias with the ID of a configuration, an alias of an unknown configuration, or no alias `default`.

| Key | Content |
| --- | --- |
| `server.host`, `server.port` | SERVICE_HOST, SERVICE_PORT |
| `engines.<name>` | `provider`: the engine provider of the engine, as `<module>:<class>` (section 6.2.2). |
| `configurations.<id>` | A worker configuration: `engine` (a key of `engines`), `model` and `backend` (section 6.1.1), and `runtime_layer_caching` (optional): `true` or `false`, which replaces RUNTIME_LAYER_CACHING for this worker. A combined configuration: `combine`, a list of two IDs of worker configurations. |
| `aliases.<alias>` | The ID of a configuration. `default` is required. |
| `models.<name>` | `repo`: the Hugging Face repository. `revision`: a full commit ID of 40 hex digits. `files` (optional): the list of files to download; without it, the download gets the full repository. `traits` (optional): a list of words; the code reads `no_hallucination`. `max_chunk_s`: the maximum chunk length. A model that no configuration uses needs no `traits` and no `max_chunk_s`. |
| `workers.chunk_timeout_s` | CHUNK_TIMEOUT |
| `workers.runtime_layer_caching` | RUNTIME_LAYER_CACHING: the OpenVINO model cache of each worker that does not set its own value (section 9.1) |
| `requests.limit`, `requests.non_priority_limit`, `requests.retry_after_s` | REQUEST_LIMIT, NON_PRIORITY_REQUEST_LIMIT, RETRY_AFTER |
| `requests.max_memory_mb`, `requests.priority_memory_reserve_mb` | MAX_REQUEST_MEMORY, PRIORITY_MEMORY_RESERVE. PRIORITY_MEMORY_RESERVE must be less than MAX_REQUEST_MEMORY. |
| `scheduler.priority_grace_s` | PRIORITY_GRACE |
| `decode.concurrency`, `decode.max_upload_mb` | DECODE_CONCURRENCY, MAX_UPLOAD |
| `split.overlap_s`, `split.min_silence_s`, `split.vad_device`, `split.vad_model` | OVERLAP, MIN_SILENCE, VAD_DEVICE, VAD_MODEL |
| `merge.min_match_words` | MERGE_MIN_MATCH_WORDS |
| `preprocess.margin_s` | PREPROCESS_MARGIN |
| `repetition.words`, `repetition.max` | REPEAT_WORDS, REPEAT_MAX |
| `combine.guard_gap_s` | GUARD_GAP |
| `jobs.result_ttl_s` | JOB_RESULT_TTL |
| `speakers.provider`, `speakers.min_sample_s` | SPEAKER_PROVIDER, MIN_SAMPLE_SECONDS |
| `persona_db.url` | PERSONA_DB_URL |

## 9. Deployment

### 9.1 Container

- One Docker container `gustaw_audio_service` on the target host, with the host network. The service listens on SERVICE_HOST (`127.0.0.1`), port SERVICE_PORT (38445).
- The base image is `ubuntu:26.04`, by tag. The release workflow pulls the tag and builds from its digest; the label `gustaw.base.image` holds the tag with the digest. Each build upgrades the apt packages from the live Ubuntu archive. Python 3.14, ffmpeg and the Level Zero runtime of the GPU come from the distribution.
- The OpenCL runtime of the GPU is `intel-opencl-icd` of the release `26.05.37020.3-ulls-residency-fix-1` of `npstash/compute-runtime-ulls-residency-fix`. The build checks its SHA-256 and holds the package.
  - It is the package of the distribution with one patch. The patch prevents a GPU hang after i915 releases idle GPU buffers.
  - i915 releases idle buffers during memory reclaim, only when the host has free swap. Reclaim also runs when the page cache fills the RAM.
  - Without the patch, the runtime lists its resident buffers at a ring start only after a new resource. The next request then hangs the GPU.
  - The patch lists all resident buffers at each ring start. A similar upstream report: [intel/compute-runtime#1058](https://github.com/intel/compute-runtime/issues/1058).
  - Tested on the target host: no hang after a forced release of the buffers and under real memory pressure. The texts and the speed did not change.
  - The package needs `libigc2` 2.28.4. A newer upstream version of `libigc2` in the Ubuntu archive stops the build.
  - The workers use OpenCL on the GPU. They do not load the Level Zero runtime of the GPU (`libze-intel-gpu1`).
- The Level Zero loader is `libze1` of the distribution.
- The image holds the user-space NPU driver from a pinned release of `intel/linux-npu-driver`. The build checks the SHA-256 of the archive.
- The code is in `/opt/gustaw_audio_service` of the image. The Python packages are in a venv in `/opt/venv`, with the pins of `requirements.txt`.
- Devices: `/dev/dri` (GPU) and `/dev/accel/accel0` (NPU).
- The container has a memory limit of 20 GiB and no swap (section 9.2). The kernel does not move the memory of the service to swap.
- The process runs as `HOST_UID:HOST_GID` of `.env`. `prepare.sh` writes these values: the service user of the host, if the host sets one, else the user that runs `prepare.sh`. The process also gets the group `render` of the host (`RENDER_GID`). It never runs as root.
- The rootfs is read-only. The container has `no-new-privileges`. Python writes no bytecode.
- `HOME` is a `tmpfs` at `/home/gustaw_audio_service`. `/tmp` is a `tmpfs`. The temporary audio files are in a `tmpfs` at `/tmp/audio`.
- `HOME/.cache` is a `tmpfs` too, with the process user as owner. It holds the caches of the libraries that use only `HOME`, e.g. `ze_intel_npu_cache` of the NPU driver. A restart of the container loses them.
- The cache folder is the parent folder of the models folder. It holds two compile caches.
- The OpenVINO model cache: a worker with RUNTIME_LAYER_CACHING (true) sets the OpenVINO property `CACHE_DIR` to `openvino_cache/` of the cache folder. A worker with the value `false` gives no `CACHE_DIR` and makes no `openvino_cache/` (section 6.2.2).
- The compiler cache of the GPU driver: each worker sets `NEO_CACHE_DIR` to `neo_compiler_cache/` of the cache folder, if the variable is not set. RUNTIME_LAYER_CACHING has no effect on it.
- In the default configuration file, `parakeet-gpu` has the OpenVINO model cache off (section 11).
- The compile cache of a Whisper model on the GPU is about the size of its weights. Thus the cache folder needs about two times the size of the models.
- The main process writes one log line for each request to the standard output: the method, the path, the status (or `cancelled`) and the time. The line has no audio and no transcript text. The level is INFO.
- The image holds only the files of the repository at the release tag. A restart of the container does not update the code. A new release and `deploy.sh` of the deployment project do.
- `compose.yaml` of this project defines the container, with the restart policy `unless-stopped`. It names the image `ghcr.io/npstash/gustaw_audio_service:<version>`. The deployment project of the host can add a `compose.override.yaml`.
- The service downloads its models at the start, if they are not in the models folder. `run.sh download` does the same download. A failed download stops the service with an exit code that is not zero.

**Host folders.** The process user owns them. `prepare.sh` makes them. It changes no folder that exists.

| Host folder | Container folder | Content |
| --- | --- | --- |
| `${HOST_CONFIG_HOME}/gustaw_audio_service` (read-only) | `/home/gustaw_audio_service/.config/gustaw_audio_service` | The configuration folder: the optional `config.yaml` (section 8.2) |
| `${HOST_CACHE_HOME}/gustaw_audio_service` | `/home/gustaw_audio_service/.cache/gustaw_audio_service` | The cache folder: the models folder, the files of the Hugging Face client and the compile caches of OpenVINO |

The cache folder holds no data for a backup. The service downloads the models again into an empty cache folder.

**Temporary audio folder.** The environment variable `GUSTAW_AUDIO_SERVICE_AUDIO_DIR` sets the folder of the temporary audio files.

- In the image, it is `/tmp/audio`, a `tmpfs`.
- On a development host, the default is `.local_assets/audio/` of the project.
- The decoder makes the folder if it does not exist.

**Models folder.** The environment variable `GUSTAW_AUDIO_SERVICE_MODELS_DIR` sets the models folder.

- In the image, it is `models/` of the cache folder. `HF_HOME` is `huggingface/` of the cache folder.
- On a development host, the default is `.local_assets/models/` of the project.
- Each model goes into a folder with the name of its key in `models`.
- After a complete download, the file `.revision` in the folder of the model holds the revision. The download skips a model with the same revision in this file. A new download first removes the file.

**Prepare.** `prepare.sh` runs as the user that deploys, not as root. This user must be in the group `docker`.

1. It reads `SERVICE_USER` of `config/service.env` beside the `--override` file. With a service user, the process user and the host folders are the ones of the service user. `sudo -u` makes its folders.
2. It finds the GID of the group `render`.
3. It makes the configuration folder and the cache folder.
4. It copies `compose.yaml` of the bundle and the `--override` file into the deploy folder `${HOST_HOME}/containers/gustaw_audio_service/`. `HOST_HOME` is the home of the user that deploys. It writes `.env` with `HOST_UID`, `HOST_GID`, `HOST_CONFIG_HOME`, `HOST_CACHE_HOME` and `RENDER_GID`.

**Release.** The tag `gustaw_audio_service-vX.Y.Z` runs the image release workflow.

1. It runs `run.sh test`.
2. It checks that the tag version is the version of `pyproject.toml`.
3. It pulls the tag of the base image and builds the image from its digest, with the files of the tag.
4. It pushes the image `ghcr.io/npstash/gustaw_audio_service:X.Y.Z` and `:latest`. The package is public.
5. It publishes a release with the deploy bundle `gustaw_audio_service-deploy-X.Y.Z.tar.gz` and `SHA256SUMS`.

- The bundle holds `compose.yaml` with the image of its version, and `prepare.sh`. The project has no grants file.
- `deploy.sh` of the deployment project of the host downloads the bundle, checks `SHA256SUMS` and runs `prepare.sh`. Then it runs `docker compose up -d`.

| Dependency | Container | Use |
| --- | --- | --- |
| Python 3.14, aiohttp | Main process | HTTP server |
| OpenVINO, OpenVINO GenAI | Workers | Inference on the GPU and the NPU |
| ffmpeg | Main process | Decode |
| Silero VAD v6.2 (if-less ONNX), OpenVINO | Main process | Split at a silence |
| Intel NPU driver (user space) | Workers | NPU |

### 9.2 Memory

Measured on the target host (section 2) with the default set, one process for each configuration, idle after the load:

| Part | Memory |
| --- | --- |
| Processes | 2.7 GB |
| GPU (from system RAM) | 6.3 GB |
| NPU (from system RAM) | 1.7 GB |
| Total | 10.7 GB |

The first compile for the NPU after a model or driver change needs about 6 GB more for about 35 s.

The container has a memory limit of 20 GiB and no swap. Without swap, the kernel cannot reclaim the anonymous and the shared memory. At the limit, the kernel stops a process of the container.

The limit comes from these parts:

| Part | Memory |
| --- | --- |
| Anonymous and shared memory after a load of all models, with no request (measured maximum) | 14.4 GiB |
| The uploads and the decoded audio of the request list: MAX_REQUEST_MEMORY | 4.0 GiB |
| The temporary input file of DECODE_CONCURRENCY decodes, each up to MAX_UPLOAD | 0.3 GiB |
| Margin | 1.0 GiB |
| Total, under the limit | 19.7 GiB |

- The shared memory holds the tmpfs folders and the GPU buffers.
- A start with cold caches needs 14.6 GiB, before the service accepts a request.
- A stress test with 8 requests of 1.9 h each gave a maximum of 17.9 GiB, with no out-of-memory event at limits of 20, 22 and 24 GiB. The decoded audio used about 220 MiB for each hour.
- The kernel can reclaim the file cache. It uses the rest of the limit.

## 10. Architecture decisions

The decisions are in [ADL.md](ADL.md). The ADRs are in [adr/](adr/).

## 11. Open issues

- **MISSING:** the real speaker provider, and how the scheduler plans its work on the GPU or the NPU ([#3](https://github.com/npstash/gustaw_audio_service/issues/3)).
- Not measured: the hysteresis of the voice activity detector with noise ([#4](https://github.com/npstash/gustaw_audio_service/issues/4)).
- The decoder holds the upload and, on the WAV fast path, its samples in memory during the decode.
- A cancelled `split` does not stop the voice activity detector. Its thread runs to the end of the audio ([#5](https://github.com/npstash/gustaw_audio_service/issues/5)).
- Whisper large-v3 returned Croatian and wrong text for one 5.6 s Polish clip. Whisper turbo was correct.
- Not measured: the error rate of Parakeet for Polish on a large set ([#8](https://github.com/npstash/gustaw_audio_service/issues/8)).
- Not measured: Whisper and Parakeet with noise or silence ([#9](https://github.com/npstash/gustaw_audio_service/issues/9)).
- Not measured: the merge after a cut with an overlap ([#10](https://github.com/npstash/gustaw_audio_service/issues/10)).
- Not measured: the power use of the NPU against the GPU ([#11](https://github.com/npstash/gustaw_audio_service/issues/11)).
- Not measured: the accuracy of the fp32 Parakeet model on the NPU against the GPU on a large set. Two clips gave the same text and the same word times ([#12](https://github.com/npstash/gustaw_audio_service/issues/12)).
- Not verified: `WhisperPipeline` with `word_timestamps` and `CACHE_DIR` in one construction on the target host. The test with the mark `target` checks it ([#13](https://github.com/npstash/gustaw_audio_service/issues/13)).
- Not verified: the `tmpfs` at `HOME/.cache` with the bind mount of the cache folder below it ([#14](https://github.com/npstash/gustaw_audio_service/issues/14)).
- A load has no time limit. A worker that does not end its load stops the start of the service ([#7](https://github.com/npstash/gustaw_audio_service/issues/7)).
- Not verified: the key `lang_to_id` in `generation_config.json` of the OpenVINO Whisper models of the configuration. Without it, the service uses the fixed list of Whisper large-v3 ([#15](https://github.com/npstash/gustaw_audio_service/issues/15)).
- The api holds each upload in memory until the decode. MAX_REQUEST_MEMORY counts only the uploads of the request list. Not counted: the uploads that the api reads, before the request list accepts them, each up to MAX_UPLOAD.
- Not measured: the memory of the container with MAX_REQUEST_MEMORY full ([#23](https://github.com/npstash/gustaw_audio_service/issues/23)).
- A cancellation of the event loop during a split does not close the decoded audio of that request ([#6](https://github.com/npstash/gustaw_audio_service/issues/6)).
- The patched OpenCL runtime of the GPU (section 9.1) gets no updates of the distribution ([#18](https://github.com/npstash/gustaw_audio_service/issues/18)).
- The Level Zero runtime of the GPU in the image has no patch. The workers do not load it.
- Not tested: the patched OpenCL runtime with more than one GPU context in one process ([#24](https://github.com/npstash/gustaw_audio_service/issues/24)).
- OpenVINO 2026.4.1 on the GPU of the target host gives wrong outputs for the Parakeet encoder from the OpenVINO model cache ([#16](https://github.com/npstash/gustaw_audio_service/issues/16)).
  - The fault occurs in a new process that imports the blob from `CACHE_DIR`. The process that compiles and writes the blob is correct.
  - The maximum difference of the outputs is 0.27, and the text is empty. OpenVINO raises no error.
  - `CACHE_MODE` `OPTIMIZE_SIZE` has the same fault.
  - The decoder with the joint network on the GPU, Parakeet on the NPU and Whisper on the GPU import correctly.
  - Thus `parakeet-gpu` of the default configuration file has `runtime_layer_caching: false`. Without the OpenVINO model cache, the encoder compiles in about 4 s, with a warm compiler cache of the GPU driver.
  - Compile times with no OpenVINO model cache: Whisper turbo 4.9 s, Whisper large-v3 10.0 s, Parakeet on the GPU 3.9 s, Parakeet on the NPU 23.3 s.
  - After each update of OpenVINO, run the target test of the OpenVINO model cache with the cache of `parakeet-gpu` on. Turn the cache on again if the test passes.

## 12. Default values

| Name | Default | Unit | Configuration key | Meaning |
| --- | --- | --- | --- | --- |
| SERVICE_HOST | `127.0.0.1` | — | `server.host` | Address that the service listens on |
| SERVICE_PORT | 38445 | — | `server.port` | Port of the service |
| REQUEST_LIMIT | 8 | requests | `requests.limit` | Maximum number of requests in the request list |
| NON_PRIORITY_REQUEST_LIMIT | 4 | requests | `requests.non_priority_limit` | Maximum number of requests that are not priority requests |
| RETRY_AFTER | 5 | s | `requests.retry_after_s` | Value of the header `Retry-After` |
| MAX_REQUEST_MEMORY | 4096 | MB | `requests.max_memory_mb` | Maximum memory of the uploads and the decoded audio of all requests in the request list |
| PRIORITY_MEMORY_RESERVE | 100 | MB | `requests.priority_memory_reserve_mb` | Part of MAX_REQUEST_MEMORY that only priority requests can use |
| PRIORITY_GRACE | 60 | s | `scheduler.priority_grace_s` | Time after a priority request in which the GPU takes no chunk of a normal request |
| DECODE_CONCURRENCY | 1 | processes | `decode.concurrency` | Maximum number of ffmpeg processes |
| MAX_UPLOAD | 300 | MB | `decode.max_upload_mb` | Maximum size of an upload |
| MAX_FIELD | 64 | KiB | — | Maximum size of a text field of the form |
| FORM_OVERHEAD | 1 | MiB | — | Size of the body above MAX_UPLOAD for the other fields of the form |
| FORM_READ_CHUNK | 64 | KiB | — | Size of one read of a part of the form |
| SHUTDOWN_TIMEOUT | 10 | s | — | Maximum wait for the handlers after SIGTERM |
| CONTAINER_STOP_GRACE | 30 | s | — | Time between SIGTERM and SIGKILL of the container (`stop_grace_period` of `compose.yaml`) |
| OVERLAP | 4 | s | `split.overlap_s` | Overlap of two chunks after a cut with no silence |
| MIN_SILENCE | 0.3 | s | `split.min_silence_s` | Minimum length of a pause that the splitter can cut at |
| VAD_DEVICE | `CPU` | — | `split.vad_device` | OpenVINO device of the voice activity detector |
| VAD_MODEL | `silero-vad` | — | `split.vad_model` | Key in `models` of the model of the voice activity detector |
| VAD_FRAME | 512 | samples | — | New samples in each frame of the voice activity detector |
| VAD_CONTEXT | 64 | samples | — | Samples of the frame before in front of each frame of the voice activity detector |
| VAD_SPEECH_THRESHOLD | 0.5 | — | — | Speech probability that starts speech |
| VAD_SILENCE_THRESHOLD | 0.35 | — | — | Speech probability below which speech ends |
| SAMPLE_RATE | 16000 | Hz | — | Sample rate of the decoded audio and of each chunk (mono float32) |
| DECODE_LIMIT_MARGIN | 160 | samples | — | Samples above the maximum number of samples in the time limit of ffmpeg |
| DECODE_ERROR_DETAIL | 500 | characters | — | Maximum length of the end of the error output of ffmpeg in `DecodeError` |
| TIME_DECIMALS | 3 | decimals | — | Decimals of each time of a result |
| DEFAULT_ALIAS | `default` | — | — | Name of the alias that the configuration file must have |
| NO_HALLUCINATION | `no_hallucination` | — | — | Trait of a model that writes no text in silence and no repetitions: the guard of a combined configuration, and no repetition check |
| MERGE_MIN_MATCH_WORDS | 2 | words | `merge.min_match_words` | Minimum number of matching words for a join after an overlap |
| PREPROCESS_MARGIN | 0.2 | s | `preprocess.margin_s` | Audio before and after each speech part in the preprocessing |
| REPEAT_WORDS | 6 | words | `repetition.words` | Length of a phrase for the repetition check |
| REPEAT_MAX | 3 | — | `repetition.max` | Number of occurrences of a phrase above which it is a repetition |
| GUARD_GAP | 1 | s | `combine.guard_gap_s` | Minimum time with no guard word in which a combined configuration removes the primary words |
| CHUNK_TIMEOUT | 300 | s | `workers.chunk_timeout_s` | Maximum time of a worker for one chunk |
| RUNTIME_LAYER_CACHING | true | — | `workers.runtime_layer_caching` | Use of the OpenVINO model cache (`CACHE_DIR`) by a worker. A worker configuration can replace it. |
| BACKENDS | `GPU`, `NPU` | — | — | Backends of the workers: the slots of the chunk scheduler, in the order that it fills them |
| PARAKEET_WINDOW | 30 | s | — | Static input length of the Parakeet encoder on each backend, and the chunk limit of the parakeet provider |
| PARAKEET_FRAME | 80 | ms | — | Audio of one encoder frame of Parakeet |
| PARAKEET_MAX_SYMBOLS | 10 | tokens | — | Maximum number of tokens with no duration after each other in the Parakeet decode |
| WORKER_STOP_GRACE | 5 | s | — | Time for a worker to end after `Shutdown`, and again after SIGTERM |
| CHUNK_ATTEMPTS | 2 | runs | — | Maximum number of runs of one chunk: the first run and one retry on a new worker |
| JOB_RESULT_TTL | 3600 | s | `jobs.result_ttl_s` | Time that the result of a job stays |
| SPEAKER_PROVIDER | `none` | — | `speakers.provider` | Speaker provider |
| MIN_SAMPLE_SECONDS | 3 | s | `speakers.min_sample_s` | Minimum audio length for a submission to Persona DB |
| PERSONA_DB_URL | `http://127.0.0.1:38446` | — | `persona_db.url` | Address of Persona DB |
