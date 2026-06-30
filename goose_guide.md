# 🦆 Goose AI Agent — Complete Guide
> Local AI computer control using **Ollama models** through Goose
> 100% offline · No API keys · Runs on your machine

---

## PART 1 — STARTING

### Step 1 — Open a terminal

Press `Ctrl + Alt + T` to open a terminal.

---

### Step 2 — Load environment (first time only per terminal)

```bash
source ~/.bashrc
```

---

### Step 3 — Check Ollama is running

```bash
systemctl --user status ollama-gemma4.service
```

If it shows **active (running)** — you are good. If not, start it:

```bash
systemctl --user start ollama-gemma4.service
```

---

### Step 4 — Choose your model

```bash
goose-switch gemma     # general tasks, research, writing
goose-switch qwen      # fastest coding/test model
goose-switch qwen14    # stronger Qwen coding model
goose-switch devstral  # best non-Qwen agent/coding test
goose-switch qwen3     # strongest local coding test, slow on CPU
goose-switch deepseek  # DeepSeek coding model test
```

Check which model is currently selected:

```bash
goose-switch
# Output: 🦆 Current model: gemma4:12b
```

> **Speed on your machine (CPU only):**
> - qwen2.5-coder:7b → fastest
> - qwen2.5-coder:14b / deepseek-coder-v2:16b → slower but stronger
> - devstral:24b / qwen3-coder:30b → strongest tests, expect long replies

---

### Step 5 — Start Goose

```bash
goose session
```

You will see:

```
    __( O)>  ● new session · ollama gemma4:12b
   \____)    20260625_1 · /home/shahi
     L L     goose is ready
```

✅ Goose is ready. Now type your task.

---

## PART 2 — USING

### How to give tasks

Just type in plain English and press **Enter**. Goose reads, thinks, then acts.

---

### Example tasks you can type inside a session

**Files & Folders:**
```
List all files in my Downloads folder sorted by size
Move all .jpg files from Downloads to a folder called Photos
Find all PDF files on my computer
Create a folder called Projects in my home directory
```

**Coding:**
```
Write a Python script that renames all files in a folder with today's date
Debug this error: [paste your error here]
Create a bash script to backup my Documents folder
```

**System Info:**
```
How much disk space do I have left?
Show me the top 5 processes using most memory
Check if any updates are available
```

**Text & Documents:**
```
Read ~/Documents/notes.txt and summarize it
Search all .txt files in my home for the word "deadline"
Create a markdown file listing my tasks for today
```

---

### One-shot task (no back-and-forth session)

If you just want to run one quick task without starting a session:

```bash
goose run --text "List all files in my home directory"
goose run --text "Create a file called hello.txt with Hello World inside"
```

---

### Switch model between sessions

```bash
goose-switch qwen     # switch to qwen2.5-coder:7b
goose-switch gemma    # switch to gemma4:12b
goose-switch qwen14   # switch to qwen2.5-coder:14b
goose-switch devstral # switch to devstral:24b
goose-switch qwen3    # switch to qwen3-coder:30b
goose-switch deepseek # switch to deepseek-coder-v2:16b
goose session         # start new session with new model
```

---

### Resume a previous session

```bash
goose session --list              # see all past sessions
goose session --resume 20260625_1 # resume by session ID
```

---

## PART 3 — STOPPING

### Stop a running session (normal exit)

Type inside the session:
```
exit
```
or press:
```
Ctrl + C
```

---

### Force kill if Goose is stuck

```bash
Ctrl + C
```

If still stuck:
```bash
Ctrl + Z
kill %1
```

---

### Stop Ollama (free up RAM completely)

```bash
systemctl --user stop ollama-gemma4.service
```

---

### Kill everything at once

```bash
pkill -f goose
systemctl --user stop ollama-gemma4.service
```

---

### Start Ollama again after stopping

```bash
systemctl --user start ollama-gemma4.service
```

---

## QUICK REFERENCE CARD

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

 START
 ─────
 source ~/.bashrc                        load env
 systemctl --user start ollama-gemma4    start ollama
 goose-switch gemma / qwen / qwen14      pick model
 goose-switch devstral / qwen3 / deepseek test model
 goose session                           start goose

 USE
 ───
 [type your task]  +  Enter              give a task
 goose run --text "task"                 one-shot task
 goose session --list                    past sessions
 goose session --resume <id>             resume session

 STOP
 ────
 exit  or  Ctrl+C                        stop session
 pkill -f goose                          force kill
 systemctl --user stop ollama-gemma4     stop ollama

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

---

## FILES & LOCATIONS

| What | Where |
|------|-------|
| Goose binary | `~/.local/bin/goose` |
| Goose config | `~/.config/goose/config.yaml` |
| Model switcher | `~/.local/bin/goose-switch` |
| This guide | `~/bin/goose_guide.md` |
| Ollama models | `~/.ollama/models/` |

---

## MODELS INSTALLED

| Model | Size | Use for |
|-------|------|---------|
| `gemma4:12b` | 7.6 GB | General tasks, research, writing, browsing |
| `qwen2.5-coder:7b` | 4.7 GB | Fastest coding, scripts, terminal, file editing |
| `qwen2.5-coder:14b` | 9.0 GB | Stronger coding while still practical on CPU |
| `devstral:24b` | 14 GB | Best non-Qwen agent/coding test |
| `qwen3-coder:30b` | 18 GB | Strongest local coding test; slow on CPU |
| `deepseek-coder-v2:16b` | 8.9 GB | DeepSeek coding comparison model |
