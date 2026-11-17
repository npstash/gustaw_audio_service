# TODO — Audio service

Open work and open issues. Check an item when its work is committed. The steps are the steps of [ADR-20261115-service_split](https://github.com/npstash/voice_code/blob/main/sdd/adr/ADR-20261115-service_split.md) of voice_code.

## Step 5: service with Whisper

- [ ] 4a. Project files, image with the GPU and NPU drivers, model download (DESIGN, sections 6.1.6, 9.1).
- [ ] 4b. Worker process and the engine provider `whisper` (DESIGN, sections 4, 5.2).
- [ ] 4c. Decode, split and merge (DESIGN, section 6.1.4).
- [ ] 4d. Selection, request list and chunk scheduler (DESIGN, sections 6.1.2, 6.1.3).
- [ ] 4e. HTTP API: transcriptions, jobs, models (DESIGN, section 6.1.1).
- [ ] 4f. `compose.yaml` and `update.sh`; test on nuc15 against the measurements of DESIGN, section 9.3.

## Step 8: Parakeet

- [ ] 7a. Engine provider `parakeet` on the GPU and the NPU, with word times (DESIGN, section 5.2).
- [ ] 7b. Configuration with no backend: chunks of one request on both backends (DESIGN, sections 6.1.1, 6.1.3).

## Step 9: speakers

- [ ] 8a. Speaker provider interface, provider `none`, the request field `speakers` and the result fields (DESIGN, sections 6.1.1, 6.1.5).
- [ ] 8b. Persona client (DESIGN, section 6.1.5).
- [ ] 8c. A real speaker provider. This needs a decision first.

## Open issues

The open issues are in [DESIGN.md](DESIGN.md), section 11.

## Tests of dependencies that are not direct

- Find each test of this project that tests a dependency that is not direct. Remove it. A project tests only its own code and its direct dependencies.
