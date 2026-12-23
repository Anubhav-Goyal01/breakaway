# Contributing

breakaway runs one model and holds its output to mlx-lm's. Changes that keep it that way, and make
it faster or easier to use, are welcome. For anything bigger than a small fix, open an issue first
so we can agree on the approach before you write it.

## Setup

```sh
git clone https://github.com/Anubhav-Goyal01/breakaway && cd breakaway
uv sync --group dev
```

The dev group adds pytest, the official `anthropic` client and mlx-lm, which the tests compare
against. How to run the tests, and what each file checks, is in
[docs/development.md](docs/development.md).

## What a change needs

- **The same output.** A speed change must give the same tokens as before. Run the same requests,
  greedy and sampled, with short and long prompts, on both versions, and compare the outputs. A
  kernel that replaces MLX operations gets a test in `tests/test_kernels.py` showing it matches them
  exactly.
- **Speed numbers, measured fairly.** Compare both versions on the same Mac in one sitting,
  alternating between them, and report the median of at least three runs with the commands you
  used.
- **Tests stay as strict as they are.** If a test fails, find out why. Don't widen a limit or skip a
  test to get a change through.
  Five quality tests and two tool-call tests are marked as expected failures, for the misses listed
  under Known issues in the README. The mark is strict: if one starts passing, the suite fails, so
  the change that fixes a miss also removes its mark.
- **Credit.** Code ported from another project names the file, its version and its license where
  it is used, and gets a line in `NOTICE`.

## Code style

- No comment by default. Write one only for a reason the code can't show, such as a constraint or
  an MLX behaviour being worked around, in one or two lines.
- No measurements, timings, history, dates or names of private files in code. Those go in the
  commit message or in `docs/`.
- Docstrings are one line. Module docstrings are five lines at most.
- No helper function unless it is used in two places or names a real idea. Prefer straight-line
  code.
- No dead or experimental code paths.
- Commit subjects are in the imperative and about 72 characters at most ("Fix ...", "Add ...").
  The body says why, in plain English.

## Using AI tools

You can use AI tools to write code. You are responsible for every line you send: you should be able
to explain any of it, and you must have run the tests. Write the pull request description, and
anything you say in issues and reviews, yourself. AI-written comments and pull requests opened by an
agent with no person behind them will be closed.

## License

By sending a change you agree to license it under the MIT License, like the rest of the project.
