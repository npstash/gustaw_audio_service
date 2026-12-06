# ADR-20261206-combo_and_simplified_selection: Combined Whisper and Parakeet configuration, audio preprocessing, and a simpler selection

- ADL entry: `20261206-01` in [ADL.md](../ADL.md)
- Name: Nestor
- Commit: a783fb5184da
- Status: Accepted

## Context

A test with a reference transcript of 3 minutes of Polish speech gave these results. The reference is the output of Whisper medium with faster-whisper; it is not a corrected transcript.

| Input | Whisper turbo | Whisper large-v3 | Parakeet | Vote of the three |
| --- | --- | --- | --- | --- |
| WAV, 16 kHz | 18.4 % | 19.4 % | 21.6 % | 16.2 % |
| Original AAC, full recording | 17.4 % | 18.9 % | 22.8 % | 16.9 % |

The values are the word error rate after a normalization of numbers and units.

- Whisper writes text in silence and in noise, and repeats a phrase up to 24 times. Parakeet writes no repetitions, but it misreads more words.
- The service gives silence to Whisper. The voice activity detector only selects the cuts between chunks.
- Whisper large-v3 needs 8.5 s for 30 s of speech on the GPU of the target host. QAS-001 of the voice client allows 2 s for the full command. Thus large-v3 cannot serve voice commands.
- Whisper turbo on the GPU and Parakeet on the NPU run at the same time with no loss. For 10 s of speech: 0.86 s and 0.43 s. For 30 s of speech: 2.45 s and 1.15 s.
- Two models give no majority for each word. A vote of words needs three models.
- Beam search with 5 beams in Whisper turbo gave no constant gain on 24 chunks of 30 s: lectures, voice recordings and phone calls. In chunks with a signal-to-noise ratio below 10 dB, it made two new repetitions and removed one. On the CPU, it needed 1.3 times the time of greedy decoding.
- A repair of each 30 s chunk with GLM 4.7 flash on Cloudflare through the Agent Broker, with up to 10 earlier chunks as context, needed 41 s to 75 s for each chunk. 9 of 16 chunks gave no reply in 120 s. The replies were almost copies of the Whisper text.

The selection has more parts than its clients use:

- The configurations with open parts, e.g. `whisper` and `auto`, select a worker with filters.
- The field `preferences` holds labels: `priority`, `background`, `language_detection` and the traits of the models, e.g. `fast` and `accurate`.
- The class `background` has its own scheduler rule.

## Decision

### Combined configuration

- Add the configuration `whisper-turbo-parakeet-combo`. It names two worker configurations of the configuration file: a primary worker and a guard worker.
- Each chunk of a combined request runs on both workers at the same time: the primary on the GPU, the guard on the NPU.
- The merge of the two chunk results uses the word times of both results:
  - The text of the primary stays.
  - The primary words in a time range of at least GUARD_GAP (1 s) where the guard has no word are removed.
  - A chunk result of the primary with a repetition is replaced by the chunk result of the guard. A repetition is a phrase of REPEAT_WORDS (6) words that occurs more than REPEAT_MAX (3) times.
- The code selects the guard by the trait `no_hallucination` of its model, not by the model name.
- The service has no repair step with a language model.

### Audio preprocessing

- Add the request field `audio_preprocessing`, a boolean. The default is `true`.
- With `true`, the service gives each worker only the speech parts that the voice activity detector finds, with a margin of PREPROCESS_MARGIN (0.2 s) on each side. The word times stay times of the uploaded audio.
- The service applies no noise removal.

### Decoding

- Whisper uses greedy decoding. The service has no beam search.
- Each Whisper chunk result gets a repetition check. A repetition is a phrase of REPEAT_WORDS (6) words that occurs more than REPEAT_MAX (3) times.
- In a worker configuration, the first occurrence of a repeated phrase stays and the service removes the other occurrences. The service decodes no chunk again.
- In the combined configuration, the guard replaces a chunk result with a repetition (see "Combined configuration").

### Selection

- Remove the configurations with open parts and `auto`. Each configuration is one worker or one combined configuration.
- Add aliases in the configuration file: `whisper` for `whisper-turbo-gpu`, `parakeet` for `parakeet-gpu`, and `default`. The alias `default` replaces DEFAULT_CONFIG and `selection.default_config`.
- Remove the field `preferences`, the label filters and the tie rule. The client selects the configuration. The service has no code for the field `preferences`: as each field that is not in the form table, it has no effect.
- Remove the backend CPU from the order of the backends. No engine runs on the CPU.
- Remove the label `language_detection`. Without `language`, a worker with the capability `language_detection` detects the language. The result of another worker has no language.
- Keep the field `prompt`. A worker without the capability `prompt` ignores it and the result gets the warning `prompt_ignored`.
- Keep the traits of the models only as properties that the code reads, e.g. `no_hallucination`. The code uses no model name.
- The service never selects a model by the length of the audio.

### Request class

- Remove the class `background` and its scheduler rule.
- Add the request field `priority`, a boolean. The default is `true`.
- A priority request has these effects only: the memory reserve PRIORITY_MEMORY_RESERVE and the request slots of priority requests, the lock of all slots, and the grace time PRIORITY_GRACE.
- The scheduler has two rules: priority, then normal. It keeps no slot holder for each class.

## Consequences

- The voice client must send the ID of a configuration or an alias in `model`, and `priority`, in place of `model=auto` and `preferences` (REQ-022 and REQ-023 of the voice client). Until it changes, each of its requests gets `404` `model_not_found`: `auto` does not exist. Deploy this change only together with the change of the voice client.
- The RAG worker must select a configuration by its ID.
- A combined request uses both slots for each chunk. A priority combined request locks both slots, as each priority request does now.
- A combined request of 30 s of speech needs about 2.5 s. It does not meet QAS-001 of the voice client for 30 s. It meets QAS-001 for 10 s.
- Whisper large-v3 stays a configuration, but no alias and no rule selects it.
- The selection code, the label parser, the tie rule and the background rule of the scheduler are removed. The tests of the filters, of the tie and of the background class are removed.
