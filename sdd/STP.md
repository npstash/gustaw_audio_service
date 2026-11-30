# Software Test Plan (STP) — audio service

The tests of audio service. The service is partly implemented. This project has no SRS: it has no functional test and no integration test.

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
