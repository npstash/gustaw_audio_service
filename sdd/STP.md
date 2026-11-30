# Software Test Plan (STP) — audio service

The tests of audio service. The service is partly implemented. The tests of the worker and the worker pool use the fake engine provider of `tests/fake_engine.py` in real worker processes. This project has no SRS: it has no functional test and no integration test.

## 1. Unit tests

Each test of `tests/test_download.py` sets `XDG_CONFIG_HOME` to a folder without `gustaw_audio_service/config.yaml`. The command line then uses `config/config.yaml` of the project, unless the test writes a user file.

| Test | Description | API |
| --- | --- | --- |
| `tests/test_config.py::test_default_config_has_the_design_defaults` | Loads `config/config.yaml`. Checks each value of the sections `server`, `workers`, `selection`, `requests`, `scheduler`, `decode`, `split`, `merge`, `jobs`, `speakers` and `persona_db`. Expected: each value is the default of DESIGN, section 12. | Configuration (DESIGN, section 8.2) |
| `tests/test_config.py::test_default_config_has_the_whisper_configurations` | Loads `config/config.yaml`. Expected: only the configurations `whisper-turbo-gpu` (whisper, GPU, fast, 30 s) and `whisper-large-v3-gpu` (whisper, GPU, accurate, 30 s). The model of each configuration is a key of `models`. | Configuration (DESIGN, section 8.2) |
| `tests/test_config.py::test_default_config_pins_each_model_to_a_commit` | Loads `config/config.yaml`. Expected: the voice activity detector model is present, comes from `istupakov/silero-vad-onnx` and limits the download to `silero_vad_op18_ifless.onnx`. The revision of each model is a commit ID of 40 hex digits. | Configuration (DESIGN, section 8.2) |
| `tests/test_config.py::test_config_is_frozen` | Loads the configuration and sets a field of it. Expected: the change raises `AttributeError`. | Configuration (DESIGN, section 8.2) |
| `tests/test_config.py::test_invalid_config_raises_config_error` | Changes one value of the default configuration for each case, then validates it. Cases of the structure: an unknown key at the top or in a section, a missing key, an empty mapping. Cases of the types: a port as a string, a boolean as an integer, `files` that is not a list. Cases of the ranges: a port out of range, a negative number, a zero time, NON_PERFORMANCE_REQUEST_LIMIT over REQUEST_LIMIT. Cases of the values: an unknown engine, backend, quality or preference label, and Whisper on the NPU. Cases of the references: a model that is not in `models`, the ID `auto`, no configuration. Cases of the models: a revision that is not a commit ID, no voice activity detector model. The last case is a default engine with no configuration. Expected: each case raises `ConfigError`. | Configuration (DESIGN, section 8.2) |
| `tests/test_config.py::test_zero_grace_is_valid` | Sets the grace time to 0 and validates the configuration. Expected: no error, and the grace time is 0. | Configuration (DESIGN, section 8.2) |
| `tests/test_config.py::test_configuration_without_backend_is_valid` | Removes the backend of one configuration and validates the configuration. Expected: no error, and the backend of that configuration is none. | Configuration (DESIGN, section 8.2) |
| `tests/test_config.py::test_missing_file_raises_config_error` | Loads a file that does not exist. Expected: `ConfigError` that says that the file cannot be read. | Configuration (DESIGN, section 8.2) |
| `tests/test_config.py::test_bad_yaml_raises_config_error` | Loads a file with YAML that is not valid. Expected: `ConfigError` that names YAML. | Configuration (DESIGN, section 8.2) |
| `tests/test_config.py::test_user_config_path_uses_xdg_config_home` | Gets the path of the user file with `XDG_CONFIG_HOME` and `HOME` set. Expected: `gustaw_audio_service/config.yaml` below `XDG_CONFIG_HOME`. | Configuration (DESIGN, section 8.2) |
| `tests/test_config.py::test_user_config_path_falls_back_to_home` | Gets the path of the user file with `XDG_CONFIG_HOME` not set, empty and relative. Expected: each time `.config/gustaw_audio_service/config.yaml` below `HOME`. | Configuration (DESIGN, section 8.2) |
| `tests/test_config.py::test_user_config_path_without_an_absolute_folder_is_none` | Gets the path of the user file with no variable set, and with relative values only. Expected: no path. | Configuration (DESIGN, section 8.2) |
| `tests/test_config.py::test_select_config_path_uses_the_user_file_if_it_exists` | Selects the file with no `--config`: with no configuration folder, with a folder that has no `config.yaml`, with a folder that has it. Expected: the default file in the first two cases, the user file in the last case. | Configuration (DESIGN, section 8.2) |
| `tests/test_config.py::test_select_config_path_prefers_the_explicit_file` | Selects the file with `--config` and a user file that exists. Expected: the file of `--config`. | Configuration (DESIGN, section 8.2) |
| `tests/test_config.py::test_select_config_path_without_a_folder_uses_the_default` | Selects the file with no `--config` and no `XDG_CONFIG_HOME` or `HOME`. Expected: `config/config.yaml` of the project. | Configuration (DESIGN, section 8.2) |
| `tests/test_download.py::test_download_writes_into_model_folder_and_marks_the_revision` | Downloads one model with a fake snapshot function. Expected: one call with the repository, the revision, the folder of the model and the file list. The file of the fake is in the folder of the model, and `.revision` holds the revision. | `run.sh download` (section 6.1.6) |
| `tests/test_download.py::test_download_skips_a_present_model` | Downloads one model two times. Expected: the second download makes no call and returns no model. | `run.sh download` (section 6.1.6) |
| `tests/test_download.py::test_download_repeats_after_a_revision_change` | Downloads one model, then the same model with a different revision. Expected: the second download makes one call, and `.revision` holds the new revision. | `run.sh download` (section 6.1.6) |
| `tests/test_download.py::test_failed_download_raises_and_leaves_no_marker` | Downloads one model, then a new revision with a fake that raises an error, then the new revision again. Expected: the failure raises `DownloadError` with the cause and removes `.revision`. The next download makes the call again. | `run.sh download` (section 6.1.6) |
| `tests/test_download.py::test_first_failure_stops_the_download` | Downloads two models with a fake that raises an error. Expected: `DownloadError`, and no call for the second model. | `run.sh download` (section 6.1.6) |
| `tests/test_download.py::test_models_dir_comes_from_the_environment` | Gets the models folder with `GUSTAW_AUDIO_SERVICE_MODELS_DIR` set, not set and empty. Expected: the value of the variable if it is set and not empty, else `.local_assets/models/` of the project. | `run.sh download` (section 6.1.6) |
| `tests/test_download.py::test_cli_download_gets_each_configured_model` | Runs `python -m gustaw_audio_service download` with a fake snapshot function and no configuration file of the user, two times. Expected: exit code 0 both times. The first run makes one call for each model of `config/config.yaml`, with its repository and revision. The second run makes no call. | `run.sh download` (section 6.1.6) |
| `tests/test_download.py::test_cli_download_failure_exits_non_zero` | Runs `download` with a fake that raises an error. Expected: exit code 1, and the error output has the cause. | `run.sh download` (section 6.1.6) |
| `tests/test_download.py::test_cli_bad_config_exits_non_zero` | Runs `download` with a configuration file that is not valid. Expected: exit code 1, and the error output starts with `error:`. | `run.sh download` (section 6.1.6) |
| `tests/test_download.py::test_cli_uses_the_config_file_of_the_config_folder` | Writes a copy of `config/config.yaml` with a changed revision into the configuration folder of the user. Runs `download`, then `download` with `--config config/config.yaml`. Expected: exit code 0 both times. The first run uses the changed revision and names the user file in the error output. The second run does not use the changed revision. | `python -m gustaw_audio_service download` (section 6.1.6), configuration (section 8.2) |
| `tests/test_download.py::test_cli_serve_downloads_then_reports_not_implemented` | Runs `serve` with a fake snapshot function. Expected: the models are downloaded, then exit code 1 with the message `not implemented`. | `serve` (section 9.1) |
| `tests/test_shared.py::test_capability_names_follow_the_design_order` | Gets the names of capabilities with all flags on and with only word times. Expected: `language_detection`, `prompt`, `word_times` in this order, and only `word_times`. | Engine provider (section 6.2.2) |
| `tests/test_shared.py::test_check_audio_accepts_only_float32_mono_with_samples` | Checks float32 mono audio, float64 audio, two-dimensional audio and empty audio. Gets the length of 32000 samples. Expected: no error for the first, `ValueError` for the others, and 2 s. | Worker pool (section 6.2.3) |
| `tests/test_shared.py::test_chunk_failed_error_has_its_fields` | Makes a `ChunkFailedError` with a timeout. Expected: the configuration ID, the reason, the detail and the number of runs, and the text names the reason. | Worker pool (section 6.2.3) |
| `tests/test_shared.py::test_messages_survive_pickle` | Pickles and loads each message. Expected: the same fields; the audio stays a float32 array with the same samples. | Worker messages (section 6.2.4) |
| `tests/test_shared.py::test_a_message_of_the_wrong_direction_raises_message_error` | Gives `Ready` as a message to a worker, and `Shutdown` and a string as messages from a worker. Expected: `MessageError` each time. | Worker messages (section 6.2.4) |
| `tests/test_shared.py::test_describe_error_names_the_type` | Describes an error with a text and one without. Expected: `RuntimeError: bad` and `MemoryError`. | Worker messages (section 6.2.4) |
| `tests/test_worker_process.py::test_worker_loads_then_reports_ready` | Starts a worker process with the fake engine provider, the spawn mode and a pipe. Expected: `Ready`; one load with the model folder, the backend, `openvino_cache/` and `neo_compiler_cache/` of the cache folder as `NEO_CACHE_DIR`; both folders exist. | Worker (section 6.2.4) |
| `tests/test_worker_process.py::test_worker_transcribes_each_chunk` | Sends two chunks to a ready worker. Expected: `ChunkDone` with the chunk ID and the result of the fake for each one. | Worker (section 6.2.4) |
| `tests/test_worker_process.py::test_worker_reports_an_error_and_continues` | Sends a chunk that makes the fake raise an error, then a good chunk. Expected: `ChunkError` with the type and the text of the error, then `ChunkDone`. | Worker (section 6.2.4) |
| `tests/test_worker_process.py::test_worker_that_ends_closes_the_pipe` | Sends a chunk that ends the process of the fake. Expected: `EOFError` on the pipe, and the exit code of the fake. | Worker (section 6.2.4) |
| `tests/test_worker_process.py::test_worker_ends_at_shutdown` | Sends `Shutdown` to a ready worker. Expected: exit code 0. | Worker (section 6.2.4) |
| `tests/test_worker_process.py::test_worker_ends_when_the_pipe_closes` | Closes the pipe of a ready worker. Expected: exit code 0. | Worker (section 6.2.4) |
| `tests/test_worker_process.py::test_failed_load_reports_and_ends` | Starts a worker whose fake fails the first load. Expected: `LoadFailed` with the error, and exit code 1. | Worker (section 6.2.4) |
| `tests/test_worker_process.py::test_prepare_caches_keeps_a_set_neo_cache_dir` | Prepares the caches with `NEO_CACHE_DIR` set, then with an empty environment. Expected: the OpenVINO cache folder; the set value stays and no GPU cache folder is made; then the variable is `neo_compiler_cache/` of the cache folder. | Compile caches (section 9.1) |
| `tests/test_process_pool.py::test_start_waits_until_each_worker_is_ready` | Starts a pool with two workers of the fake. Expected: the configuration IDs in order, the capabilities of the fake, each worker runs after `start` with one load, and no worker runs after `stop`. | Worker pool (section 6.2.3) |
| `tests/test_process_pool.py::test_failed_load_at_start_raises_and_stops_each_worker` | Starts a pool whose second worker fails its load. Expected: `WorkerLoadError` with that configuration ID and the error, no worker runs, and `run` then raises `WorkerPoolStoppedError`. | Worker pool (section 6.2.3) |
| `tests/test_process_pool.py::test_run_returns_the_chunk_result` | Runs a chunk of 0.1 s with a language and a prompt. Expected: the result of the fake with the language and the end time 0.1 s. | Worker pool (section 6.2.3) |
| `tests/test_process_pool.py::test_run_keeps_the_event_loop_free` | Runs a chunk that takes 1 s, while a task of the same event loop counts steps of 0.05 s. Expected: at least 10 steps. | Worker pool (section 6.2.3) |
| `tests/test_process_pool.py::test_a_failed_chunk_runs_again_on_a_new_worker` | Cases: a chunk that ends the process one time, and a chunk that gives no result in the chunk timeout one time. Expected: the result of the second run, two loads, and a running worker. | Worker pool (section 6.2.3) |
| `tests/test_process_pool.py::test_a_second_failure_raises_chunk_failed` | Cases: a chunk that always gives an error, ends the process, or gives no result. Expected: `ChunkFailedError` with the reason `error`, `exit` or `timeout` and two runs; the timeout case takes two chunk timeouts; the exit case names the exit code. No worker runs after it. The next chunk starts a new worker and succeeds, with three loads in total. | Worker pool (section 6.2.3) |
| `tests/test_process_pool.py::test_a_failed_load_at_a_restart_fails_the_chunk_and_the_next_chunk_tries_again` | Uses a fake that fails each load after the first. Runs a chunk that ends the process, then a good chunk. Expected: `ChunkFailedError` with `load_failed` and one run, then `ChunkFailedError` with `load_failed` and no run, and three loads. | Worker pool (section 6.2.3) |
| `tests/test_process_pool.py::test_restart_starts_a_new_worker` | Restarts a worker, then runs a chunk. Expected: two loads, and the result of the fake. | Worker pool (section 6.2.3) |
| `tests/test_process_pool.py::test_restart_with_a_failed_load_raises` | Restarts a worker whose second load fails. Expected: `WorkerLoadError`, and the worker does not run. | Worker pool (section 6.2.3) |
| `tests/test_process_pool.py::test_a_cancelled_call_lets_the_chunk_finish` | Cancels a call with a chunk of 1 s after 0.3 s, then runs a good chunk. Expected: the cancelled call raises `CancelledError`; the good chunk waits at least 0.4 s for the first chunk; one load only. | Worker pool (section 6.2.3) |
| `tests/test_process_pool.py::test_a_cancelled_call_does_not_run_again` | Cancels a call with a chunk that gives no result, then runs a good chunk. Expected: two loads: one at the start and one after the timeout, and no run again of the cancelled chunk. | Worker pool (section 6.2.3) |
| `tests/test_process_pool.py::test_stop_ends_a_running_chunk` | Stops the pool during a chunk with no result, with a chunk timeout of 30 s. Expected: the call raises `WorkerPoolStoppedError` before 2 s, and the worker does not run. | Worker pool (section 6.2.3) |
| `tests/test_process_pool.py::test_stop_fails_a_running_call_and_a_waiting_call` | Runs a chunk with no result and a second chunk for the same worker, with a chunk timeout of 30 s. Stops the pool after 0.3 s. Expected: both calls raise `WorkerPoolStoppedError` before 2 s, and only one load. | Worker pool (section 6.2.3) |
| `tests/test_process_pool.py::test_stop_during_a_load_raises_pool_stopped` | Starts a pool whose load takes 60 s, and stops it after 0.5 s. Expected: `start` raises `WorkerPoolStoppedError` before 2 s, and the worker does not run. | Worker pool (section 6.2.3) |
| `tests/test_process_pool.py::test_a_cancelled_restart_still_replaces_the_worker` | Restarts a worker whose second load takes 1 s, and cancels the call after 0.3 s. Then runs a good chunk. Expected: `CancelledError`, then the result of the fake, and two loads. | Worker pool (section 6.2.3) |
| `tests/test_process_pool.py::test_run_rejects_an_unknown_configuration_and_bad_audio` | Runs a chunk for an unknown ID and a float64 chunk; gets the capabilities of an unknown ID. Expected: `UnknownConfigurationError`, `ValueError`, `UnknownConfigurationError`. | Worker pool (section 6.2.3) |
| `tests/test_process_pool.py::test_two_workers_for_one_configuration_are_rejected` | Makes a pool with two workers for one configuration ID. Expected: `ValueError`. | Worker pool (section 6.2.3) |
| `tests/test_process_pool.py::test_worker_specs_have_one_worker_for_each_configuration_with_a_backend` | Makes the workers of `config/config.yaml`. Expected: one worker for each configuration in order; the first has the engine whisper, the GPU, the whisper provider, the folder of its model, and the parent of the models folder as cache folder. | Worker pool (section 6.2.3) |
| `tests/test_process_pool.py::test_worker_specs_skip_a_configuration_without_backend_and_reject_an_unknown_engine` | Removes the backend of one configuration, then uses an empty registry. Expected: no worker for that configuration, then `UnknownEngineError`. | Engine provider (section 6.2.2) |
| `tests/test_whisper.py::test_convert_result_strips_the_texts_and_clamps_the_times` | Converts a fake result of 2 s with white space, a segment with an open end and a word after the end. Expected: the texts with no white space at the ends, the language `pl` from `<\|pl\|>`, the last segment and the last word end at 2 s. | Engine provider whisper (section 5.2) |
| `tests/test_whisper.py::test_convert_result_without_times_has_one_segment_and_no_words` | Cases: no segment list, and an empty segment list. Converts a fake result with these segments, no words and no language, with the request language `pl`. Expected: one segment for the full chunk, no words, the language `pl`. | Engine provider whisper (section 5.2) |
| `tests/test_whisper.py::test_convert_result_of_no_text_is_empty` | Converts a fake result with no text and an empty word list. Expected: an empty text, no language, no segment and an empty word list. | Engine provider whisper (section 5.2) |
| `tests/test_whisper.py::test_language_token_and_code` | Makes the token of `pl` and gets the code of `<\|en\|>`, `de` and a space. Expected: `<\|pl\|>`, `en`, `de` and none. | Engine provider whisper (section 5.2) |
| `tests/test_whisper.py::test_generate_options_ask_for_times_and_pass_language_and_prompt` | Gets the options of a call without and with a language and a prompt. Expected: always `return_timestamps`, `word_timestamps` and the task `transcribe`; with them also the language token and `hotwords`. | Engine provider whisper (section 5.2) |
| `tests/test_whisper.py::test_transcribe_calls_generate_with_the_samples` | Transcribes 2 s with a fake pipeline. Expected: one call with 32000 samples and the options of the language and the prompt, the converted text, and the three capabilities. | Engine provider whisper (section 5.2) |
| `tests/test_whisper.py::test_transcribe_before_load_raises` | Transcribes with no loaded pipeline. Expected: `RuntimeError` that says that the model is not loaded. | Engine provider whisper (section 5.2) |
| `tests/test_whisper.py::test_registry_has_whisper` | Gets the provider of `whisper` and the names of the registry. Expected: the whisper provider, and only `whisper`. | Registry (section 5.2) |
| `tests/test_whisper.py::test_the_main_process_modules_do_not_import_openvino` | Imports the worker pool and the registry in a new Python process. Expected: no module of `openvino` is loaded. | Worker pool (section 6.2.3) |

## 2. Component tests

| Test | Description | API |
| --- | --- | --- |
| **MISSING:** a component test of `POST /v1/audio/transcriptions` | Calls `POST /v1/audio/transcriptions` with valid input and with each error case of section 6.1.1. Expected: the answer of each case as section 6.1.1 gives it. | `POST /v1/audio/transcriptions` |
| **MISSING:** a component test of `POST /v1/audio/jobs` | Calls `POST /v1/audio/jobs` with valid input and with each error case of section 6.1.1. Expected: the answer of each case as section 6.1.1 gives it. | `POST /v1/audio/jobs` |
| **MISSING:** a component test of `GET /v1/audio/jobs/{id}` | Calls `GET /v1/audio/jobs/{id}` with valid input and with each error case of section 6.1.1. Expected: the answer of each case as section 6.1.1 gives it. | `GET /v1/audio/jobs/{id}` |
| **MISSING:** a component test of `DELETE /v1/audio/jobs/{id}` | Calls `DELETE /v1/audio/jobs/{id}` with valid input and with each error case of section 6.1.1. Expected: the answer of each case as section 6.1.1 gives it. | `DELETE /v1/audio/jobs/{id}` |
| **MISSING:** a component test of `GET /v1/models` | Calls `GET /v1/models` with valid input and with each error case of section 6.1.1. Expected: the answer of each case as section 6.1.1 gives it. | `GET /v1/models` |

## 3. Functional tests

None.

## 4. Integration tests

None.

## 5. QAS tests

None.

## 6. Manual tests

None.

## 7. Other tests

| Test | Description |
| --- | --- |
| `tests/test_types.py::test_mypy_strict` | Runs mypy in strict mode with `mypy.ini` on `src/`, `tests/` and `conftest.py`. Expected: no error. |
| `tests/test_types.py::test_no_explicit_any` | Searches each Python file of `src/`, `tests/` and `conftest.py` for an import of `Any` or `Any` as a type. It does not search its own file. Expected: no line is found. |
| `tests/test_whisper_target.py::test_whisper_loads_on_the_gpu_and_transcribes` | Target environment: the marks `target` and the mark of the target host. Loads `whisper-turbo-gpu` from the models folder on the GPU, with the compile caches of the cache folder. The test restores `NEO_CACHE_DIR` after it. Transcribes 2 s of a quiet tone with the language `en`. Expected: the model is in the models folder, the language is `en`, the result has words, and each segment and word lies between 0 s and 2 s. |
