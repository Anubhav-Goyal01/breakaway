# Test data

- `eval_text.txt`, `eval_ids.json`: about 2,500 tokens of breakaway's own source, made by
  `tools/make_eval_text.py`. The quality tests run the model over it.
- `long_eval_text.txt`, `long_eval_ids.json`: breakaway's first commits with their diffs, about
  66,000 tokens, for the long-context tests. They can't be regenerated, so they are frozen, and the
  limits files record their hash.
- `noise_floor.json`, `noise_floor_short.json`, `noise_floor_long.json`: how far mlx-lm with its fast
  kernels off lands from mlx-lm with them on, and the limits the quality tests allow. These are for
  the uniform 4-bit file.
- `guess_check_margin.json`: the same for speculative decoding's verify pass against one-token steps.
- `floors/<hash of the quantization>/`: these files again, for a model file quantized another way.
- `part_limits.json`: how far each custom kernel may differ from the MLX operations it replaces,
  for `test_kernels.py`.
- `ngram_rows_original.json`: n-gram table rows computed with Qwen's original code, for
  `test_ngram.py`.
