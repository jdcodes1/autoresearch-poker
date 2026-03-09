# autoresearch-poker

This is an experiment to have the LLM do its own research on poker AI.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar8`). The branch `autoresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current master.
3. **Read the in-scope files**: The repo is small. Read these files for full context:
   - `README.md` — repository context.
   - `prepare.py` — fixed constants, environment setup, evaluation harness. Do not modify.
   - `train.py` — the file you modify. DQN config, network architecture, training loop.
4. **Initialize results.tsv**: Create `results.tsv` with just the header row. The baseline will be recorded after the first run.
5. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Experimentation

Each experiment trains for a **fixed time budget of 5 minutes** (wall clock training time, excluding startup/evaluation). You launch it simply as: `uv run train.py`.

**What you CAN do:**
- Modify `train.py` — this is the only file you edit. Everything is fair game: network architecture, learning rate, epsilon schedule, batch size, replay buffer, discount factor, or even swap DQN for NFSP/other algorithms available in rlcard.

**What you CANNOT do:**
- Modify `prepare.py`. It is read-only. It contains the fixed evaluation, environment setup, and constants.
- Install new packages or add dependencies. You can only use what's already in `pyproject.toml`.
- Modify the evaluation harness. The `evaluate_bb_per_hand` function in `prepare.py` is the ground truth metric.

**The goal is simple: get the highest bb_per_hand.** Since the time budget is fixed, you don't need to worry about training time — it's always 5 minutes. Everything is fair game: change the architecture, the optimizer, the hyperparameters, the batch size, the replay buffer. The only constraint is that the code runs without crashing and finishes within the time budget.

**Simplicity criterion**: All else being equal, simpler is better. A small improvement that adds ugly complexity is not worth it. Conversely, removing something and getting equal or better results is a great outcome — that's a simplification win. When evaluating whether to keep a change, weigh the complexity cost against the improvement magnitude.

**The first run**: Your very first run should always be to establish the baseline, so you will run the training script as is.

## Output format

Once the script finishes it prints a summary like this:

```
---
bb_per_hand:      0.123456
training_seconds: 300.1
total_seconds:    315.2
num_episodes:     12345
num_params:       49920
mlp_layers:       [128, 128]
```

You can extract the key metric from the log file:

```
grep "^bb_per_hand:" run.log
```

## Logging results

When an experiment is done, log it to `results.tsv` (tab-separated, NOT comma-separated — commas break in descriptions).

The TSV has a header row and 4 columns:

```
commit	bb_per_hand	status	description
```

1. git commit hash (short, 7 chars)
2. bb_per_hand achieved (e.g. 0.1234) — use 0.0000 for crashes
3. status: `keep`, `discard`, or `crash`
4. short text description of what this experiment tried

Example:

```
commit	bb_per_hand	status	description
a1b2c3d	0.1234	keep	baseline DQN [128,128]
b2c3d4e	0.1567	keep	wider network [256,256]
c3d4e5f	0.0000	crash	OOM with [2048,2048,2048]
d4e5f6g	0.1100	discard	smaller epsilon_end 0.01
```

## The experiment loop

The experiment runs on a dedicated branch (e.g. `autoresearch/mar8`).

LOOP FOREVER:

1. Look at the git state: the current branch/commit we're on
2. Tune `train.py` with an experimental idea by directly hacking the code.
3. git commit
4. Run the experiment: `uv run train.py > run.log 2>&1` (redirect everything — do NOT use tee or let output flood your context)
5. Read out the results: `grep "^bb_per_hand:" run.log`
6. If the grep output is empty, the run crashed. Run `tail -n 50 run.log` to read the Python stack trace and attempt a fix. If you can't get things to work after more than a few attempts, give up.
7. Record the results in the tsv
8. If bb_per_hand improved (higher), you "advance" the branch, keeping the git commit
9. If bb_per_hand is equal or worse, you git reset back to where you started

The idea is that you are a completely autonomous researcher trying things out. If they work, keep. If they don't, discard. And you're advancing the branch so that you can iterate. If you feel like you're getting stuck in some way, you can rewind but you should probably do this very very sparingly (if ever).

**Timeout**: Each experiment should take ~5 minutes total (+ a few seconds for startup and eval overhead). If a run exceeds 10 minutes, kill it and treat it as a failure (discard and revert).

**Crashes**: If a run crashes (OOM, or a bug, or etc.), use your judgment: If it's something dumb and easy to fix (e.g. a typo, a missing import), fix it and re-run. If the idea itself is fundamentally broken, just skip it, log "crash" as the status in the tsv, and move on.

**NEVER STOP**: Once the experiment loop has begun (after the initial setup), do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep, or gone from a computer and expects you to continue working *indefinitely* until you are manually stopped. You are autonomous. If you run out of ideas, think harder — try combining previous near-misses, try more radical architectural changes, try different algorithms (NFSP, CFR variants). The loop runs until the human interrupts you, period.
