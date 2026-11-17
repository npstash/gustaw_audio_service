# Architecture Decision Log (ADL)

The log of the decisions that change the design. Write one line for each decision. The format is in the rule architecture-decision-log of maya-agent-kit.

The commit ID of each entry below is the last commit of voice_code at the time of the decision. This repository did not exist then.

- 20261114-01 Nestor 40d86ef1d4e4 Speech to text is a separate service in a Docker container, with its own project and repository; the voice client and the RAG client use it
- 20261114-02 Nestor 40d86ef1d4e4 The speech engine is a provider; Whisper and Parakeet are the engines
- 20261114-03 Nestor 40d86ef1d4e4 Word times are a capability of an engine; no separate timestamp component exists
- 20261114-04 Nestor 40d86ef1d4e4 Diarization is a part of the service, with a provider; the client asks for it in the request
- 20261114-05 Nestor 40d86ef1d4e4 The result always has the normal transcript; the speaker part is optional and can say that it was not possible
- 20261114-06 Nestor 40d86ef1d4e4 The service resolves fingerprints with Persona DB and submits fingerprints and voice samples to it automatically
- 20261115-01 Nestor 40d86ef1d4e4 The API is the OpenAI transcription API with added fields
- 20261115-02 Nestor 40d86ef1d4e4 The service has synchronous calls and jobs; both follow one selection and scheduling policy
- 20261115-03 Nestor 40d86ef1d4e4 The service decodes common audio formats with ffmpeg in a separate process, one decode at a time by default
- 20261115-04 Nestor 40d86ef1d4e4 A client uploads its audio; the service uses no mounted media folder
- 20261115-05 Nestor 40d86ef1d4e4 The result has no word list
- 20261115-06 Nestor 40d86ef1d4e4 The service gives the list of allowed configurations, each with an ID; a configuration is one engine with one model on one backend
- 20261115-07 Nestor 40d86ef1d4e4 A request names a configuration ID, or uses model auto with the ordered preference labels performance, quality and background
- 20261115-08 Nestor 40d86ef1d4e4 With model auto the service uses a configured default engine; it never selects between Whisper and Parakeet itself
- 20261115-09 Nestor 40d86ef1d4e4 The default engine is Whisper
- 20261115-10 Nestor 40d86ef1d4e4 A request with a configuration ID uses only that configuration; the speed labels are allowed with it
- 20261115-11 Nestor 40d86ef1d4e4 A request with the label performance at any place is a performance request; the first of quality and performance selects the model
- 20261115-12 Nestor 40d86ef1d4e4 A background request uses the GPU only if its model has no other backend
- 20261115-13 Nestor 40d86ef1d4e4 All allowed configurations load at the start of the service
- 20261115-14 Nestor 40d86ef1d4e4 No engine runs on the CPU; Whisper runs only on the GPU; Parakeet runs on the GPU and the NPU
- 20261115-15 Nestor 40d86ef1d4e4 The maximum chunk length is 30 s for Whisper and 32 s for Parakeet
- 20261115-16 Nestor 40d86ef1d4e4 Parakeet on the NPU uses one fixed window of 32 s
- 20261115-17 Nestor 40d86ef1d4e4 A synchronous call accepts audio of any length and splits it like a job
- 20261115-18 Nestor 40d86ef1d4e4 The splitter cuts at a silence after the middle of the maximum chunk length; with no silence it cuts with 4 s overlap
- 20261115-19 Nestor 40d86ef1d4e4 The merge after an overlap matches the text from the start of the overlap, then uses word times, then keeps both texts with a warning
- 20261115-20 Nestor 40d86ef1d4e4 Each chunk detects its own language; the result gives the language with the most audio
- 20261115-21 Nestor 40d86ef1d4e4 The service has one request list and a chunk scheduler; chunk queues do not exist
- 20261115-22 Nestor 40d86ef1d4e4 The request list holds 8 requests, of which at most 4 are not performance requests; no memory limit exists
- 20261115-23 Nestor 40d86ef1d4e4 The GPU runs one chunk at a time and the NPU runs one chunk at a time; two chunks never run on the GPU together
- 20261115-24 Nestor 40d86ef1d4e4 A performance request excludes each other request until it is complete; performance requests run in arrival order
- 20261115-25 Nestor 40d86ef1d4e4 Normal requests run in arrival order, each until it is complete; a background request runs one chunk at a time
- 20261115-26 Nestor 40d86ef1d4e4 A chunk that runs is not interrupted; after a performance request the GPU takes no other class for a grace time, and the NPU stays in use
- 20261115-27 Nestor 40d86ef1d4e4 Each configuration runs in its own worker process inside one container
- 20261115-28 Nestor 40d86ef1d4e4 Jobs and their results are in memory and are lost at a restart
- 20261115-29 Nestor 40d86ef1d4e4 The response formats are json and verbose_json only
- 20261115-30 Nestor 40d86ef1d4e4 The request field speakers has the values none, identify and diarize
- 20261115-31 Nestor 40d86ef1d4e4 This design defines the speaker provider interface and a default provider that answers not possible
- 20261115-32 Nestor 40d86ef1d4e4 An unknown voice becomes a new identity; a known voice adds its sample; short audio is not submitted
- 20261115-33 Nestor 40d86ef1d4e4 If Persona DB is not reachable the service returns the transcript with speakers that have no identity
- 20261115-34 Nestor 40d86ef1d4e4 The service listens on 127.0.0.1 with no TLS and no authentication, and its container uses the host network
- 20261115-35 Nestor 40d86ef1d4e4 The service downloads its models itself
- 20261115-36 Nestor 40d86ef1d4e4 A configuration can have no backend; the scheduler then runs its chunks on each backend that has the model, e.g. model parakeet
- 20261117-01 Opus-5.5 45c65a0b2b67 A chunk that fails runs again one time on a new worker; a second failure gives 500 to a synchronous request and the state failed to a job
