# EduAgent Week 1 — Complete Setup Guide

**Machine:** the laptop with the 6GB RTX 3050
**Time needed:** about 90 minutes, most of it downloading
**Goal:** the model runs on your GPU, uses tools correctly, and you have a measured accuracy number

Work through this in order. Each step ends with a **checkpoint** — do not move on until it passes.

---

## Part 0 — Before you start

Close these programs. They hold GPU memory you need:

- Epic Games Launcher
- Steam
- Any game
- Extra browser windows (keep one, close the rest)

---

## Part 1 — Install Python

### 1.1 Check whether you already have it

Open Command Prompt (press `Win`, type `cmd`, press Enter) and run:

```
python --version
```

**Three possible outcomes:**

| What you see | What it means |
|---|---|
| `Python 3.10.x` to `3.12.x` | You're set. Skip to Part 2. |
| `Python 3.13` or higher | Usually fine, but if you hit install errors later, come back and install 3.11 alongside. |
| Error, or the Microsoft Store opens | Not installed. Continue below. |

### 1.2 Download Python

Go to **https://www.python.org/downloads/**

Click the yellow "Download Python 3.12.x" button. (Not 3.13+ — some AI libraries lag behind on the newest release.)

### 1.3 Install it — one critical checkbox

Run the downloaded `.exe`.

**On the very first screen, tick "Add python.exe to PATH" at the bottom.**

This is the single most common mistake. If you miss it, every command in this guide will fail with "python is not recognized", and the fix is reinstalling.

Then click **Install Now** and wait.

### 1.4 Verify

**Close Command Prompt entirely and open a new one.** PATH changes don't apply to already-open windows.

```
python --version
pip --version
```

**Checkpoint:** both print a version number.

> **If `python` still isn't recognised:** rerun the installer, choose "Modify", click through to the end, and make sure "Add Python to environment variables" is ticked.

---

## Part 2 — Install Ollama

### 2.1 Download

Go to **https://ollama.com/download** → Windows → download the installer.

### 2.2 Install

Run it. It installs quickly and starts a background service — you'll see a llama icon in your system tray. No configuration needed.

### 2.3 Verify

Open a **new** Command Prompt:

```
ollama --version
```

**Checkpoint:** prints a version number.

> **If not recognised:** close and reopen Command Prompt. If it still fails, restart the laptop — the service may not have started.

---

## Part 3 — Download the model

```
ollama pull qwen2.5:7b
```

This downloads about **4.7 GB**. On a normal connection expect 10–25 minutes. You'll see a progress bar.

**Checkpoint:**

```
ollama list
```

should show `qwen2.5:7b` with a size around 4.7 GB.

---

## Part 4 — The first real test (this is the important one)

### 4.1 Start the model

```
ollama run qwen2.5:7b
```

First launch takes 20–30 seconds while it loads into VRAM. Then you get a `>>>` prompt.

Type a question:

```
Explain what a course prerequisite is in two sentences.
```

### 4.2 Check the GPU while it's generating

**Leave that window open.** Open a **second** Command Prompt and run:

```
nvidia-smi
```

Look at the Memory-Usage column.

**Checkpoint — both of these must be true:**

| Check | What you want | What's wrong if not |
|---|---|---|
| VRAM used | roughly **4800–5600 MiB / 6144 MiB** | If only ~2000–3000 MiB, the model is offloading to CPU |
| Speed | text appears at reading speed or faster | If it's word-by-word slow, it's running on CPU |

**If VRAM is low and it's slow:** close more background apps and try again. Check Task Manager → Performance → GPU to see what else is using it.

Type `/bye` to exit.

---

## Part 5 — Set up your project folder

### 5.1 Create the folder

```
cd C:\Users\hp
mkdir eduagent
cd eduagent
```

(Replace `hp` with your actual Windows username if different — look at what your Command Prompt shows.)

### 5.2 Put the downloaded files here

Copy all of these into `C:\Users\hp\eduagent`:

```
Modelfile
requirements.txt
01_chat.py
02_one_tool.py
03_loop.py
04_two_tools.py
05_reliability.py
```

**Checkpoint:**

```
dir
```

should list all seven files.

> **Important — the `Modelfile` must have no file extension.** Windows sometimes saves it as `Modelfile.txt`. Check by turning on File Explorer → View → File name extensions. If it shows `.txt`, rename it to remove that.

---

## Part 6 — Create your configured model

The downloaded model uses a default context window that's too large for 6GB VRAM. The `Modelfile` fixes that.

```
ollama create qwen-agent -f Modelfile
```

Takes a few seconds — it isn't re-downloading anything, just applying settings.

**Checkpoint:**

```
ollama list
```

now shows **both** `qwen2.5:7b` and `qwen-agent`.

**From here on, always use `qwen-agent`.** All the scripts reference it.

What the Modelfile does:
- `num_ctx 8192` — caps context at 8k tokens so everything fits in VRAM
- `temperature 0.1` — keeps output consistent, which matters enormously for tool calls. At default temperature a 7B model produces malformed JSON often enough to break your loop.

---

## Part 7 — Python environment

### 7.1 Create a virtual environment

Still in `C:\Users\hp\eduagent`:

```
python -m venv venv
```

Creates a `venv` folder holding an isolated Python install, so this project's packages don't collide with anything else.

### 7.2 Activate it

```
venv\Scripts\activate
```

**Checkpoint:** your prompt now starts with `(venv)`:

```
(venv) C:\Users\hp\eduagent>
```

> **You must run this every time you open a new Command Prompt.** Forgetting is the cause of most "module not found" errors.

> **If you get a script-execution error in PowerShell:** use plain Command Prompt instead, or run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

### 7.3 Install the packages

```
pip install -r requirements.txt
```

Installs `ollama` (talks to the local model) and `ddgs` (DuckDuckGo search — no API key needed, which keeps the "nothing proprietary" claim clean).

**Checkpoint:**

```
pip list
```

shows both `ollama` and `ddgs`.

---

## Part 8 — Script 1: does Python reach the model?

```
python 01_chat.py
```

**Checkpoint:** a two-sentence explanation prints. First run may take 20–30 seconds while the model loads.

> **`ModuleNotFoundError: No module named 'ollama'`** → the venv isn't active. Look for `(venv)` in your prompt.

---

## Part 9 — Script 2: see a tool call

**This is the step that matters most for your understanding. Don't rush it.**

```
python 02_one_tool.py
```

You'll see printed JSON containing a `tool_calls` array.

**Read it properly.** Notice what did *not* happen: the model did not tell you the time. It produced a structured request saying *"call get_current_time"*. Nothing ran.

That is the fact your professor will probe:

> The model only ever produces text. Our code does the executing.

**Checkpoint:** the output contains `tool_calls`, not a plain text answer.

> **If you get a text answer instead of a tool call:** the tool description isn't specific enough. This happens occasionally at 7B — rerun it once. If it consistently doesn't call the tool, note that, it's a finding.

---

## Part 10 — Script 3: complete the loop

```
python 03_loop.py
```

You'll see all three stages labelled:

1. **DECIDE** — the model asks for the tool
2. **EXECUTE** — your code runs it and prints the real result
3. **EXPLAIN** — the model turns that into a sentence

**Checkpoint:** the final answer contains today's actual date.

This three-stage cycle is the agent loop. Everything else in your project is this with more tools and more turns.

---

## Part 11 — Script 4: web search and real tool choice

```
python 04_two_tools.py
```

Now the model has two tools and must pick. Three questions run:

| Question | Should use |
|---|---|
| "What day is it today?" | `get_current_time` |
| "Who is the current CEO of Infosys?" | `web_search` |
| "What is 15 plus 27?" | **no tool at all** |

The third one is the real test. A well-behaved agent answers arithmetic directly. If it reaches for web search, that's a tool-selection failure worth recording.

**Checkpoint:** you see `[turn 1] calling ...` lines showing which tool fired, and sensible final answers.

> **If search errors or hangs:** DuckDuckGo rate-limits rapid requests. Wait 30 seconds and rerun.

---

## Part 12 — Script 5: get your number

```
python 05_reliability.py
```

Runs 14 questions where the correct tool is already known, and counts matches. Takes a few minutes.

At the end you get:

```
TOOL SELECTION ACCURACY:  12/14  =  86%
```

**What it means:**

| Result | Verdict |
|---|---|
| 90%+ | 7B is fine. Build on it. |
| 70–90% | Workable. Improve tool descriptions before anything else. |
| Below 70% | Real problem. Consider `qwen2.5:14b` at lower context, or redesign so fewer decisions rest on the model. |

**If accuracy is poor, fix the descriptions first.** Vague descriptions are the usual cause, and rewriting them is free. Add the exact phrasing your failing questions use.

**Write this number down.** It's your week 1 deliverable.

---

## What to show your professor

1. Model running locally, with the `nvidia-smi` VRAM figure
2. The raw `tool_calls` output from Script 2 — concrete proof of how tool calling works
3. The loop from Script 4 with its iteration cap
4. **The accuracy number from Script 5, plus the cases it failed**

Lead with item 4. Anyone can install Ollama; measuring something is what makes it project work.

---

## Quick reference

Every new session:

```
cd C:\Users\hp\eduagent
venv\Scripts\activate
python 04_two_tools.py
```

Useful commands:

```
ollama list                    show installed models
ollama run qwen-agent          chat directly in terminal
ollama rm qwen2.5:7b           delete a model, free disk
nvidia-smi                     check GPU memory
deactivate                     leave the virtual environment
```

---

## Troubleshooting

**"python is not recognized"** — PATH checkbox was missed during install. Reinstall with "Modify" and tick it.

**"ollama is not recognized"** — open a new Command Prompt. If it persists, restart the laptop.

**"ModuleNotFoundError"** — venv not active. Run `venv\Scripts\activate`.

**Very slow generation** — model is on CPU. Close background apps, confirm you're running `qwen-agent` not `qwen2.5:7b`, check `nvidia-smi` during generation.

**"model 'qwen-agent' not found"** — Part 6 didn't complete. Check the Modelfile isn't named `Modelfile.txt`.

**Empty `tool_calls`** — tool description too vague, or temperature too high. Confirm the Modelfile has `temperature 0.1`.

**Search errors** — DuckDuckGo throttling. Wait and retry.

**Out of memory** — something else is using the GPU. Task Manager → Performance → GPU to find it.
