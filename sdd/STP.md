# Software Test Plan (STP) — audio service

The planned tests of audio service. The service is not implemented. This project has no SRS: it has no functional test and no integration test.

## 1. Unit tests

None.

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
