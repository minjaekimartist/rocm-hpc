# Test data

- `tiny-*`: models with random weights, made for these tests, with the scores that Hugging
  Face transformers computes for them.
- `smollm2-135m.json`, `chat-qwen2.5.json`, `chat-qwen3.json`: what transformers writes
  with [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M),
  [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and
  [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B). The models are not included.
- `chat.json`: chats in the formats of several templates, as transformers renders them, and
  answers of [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct).
  It contains the chat templates of that model and of
  [TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0),
  which are published under the Apache License 2.0. The one called `own` was written for
  these tests.
- `sampling.json`: made-up scores, and the probabilities that transformers gives the tokens
  for some settings.
