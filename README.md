<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.png">
    <img src="docs/assets/logo-light.png" alt="OpenBoostLLM" width="420">
  </picture>
</p>

<p align="center"><strong>Your local models, cut to fit your machine.</strong></p>

<p align="center">
OpenBoostLLM tunes <a href="https://ollama.com">Ollama</a> and every model you have installed for the computer it runs on and for what you use it for. It reads the hardware, proposes a plan, applies it only once you agree, measures the result, and can undo everything. One Python file, no dependencies, everything stays on your machine.
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-18181b?style=flat-square" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/python-3.8%2B-18181b?style=flat-square&logo=python&logoColor=white" alt="Python 3.8+">
  <img src="https://img.shields.io/badge/dependencies-none-18181b?style=flat-square" alt="No dependencies">
  <img src="https://img.shields.io/badge/macOS-supported-18181b?style=flat-square&logo=apple&logoColor=white" alt="macOS supported">
  <img src="https://img.shields.io/badge/Linux-supported-18181b?style=flat-square&logo=linux&logoColor=white" alt="Linux supported">
  <img src="https://img.shields.io/badge/Windows-experimental-e2001a?style=flat-square&logo=windows&logoColor=white" alt="Windows experimental">
</p>

<p align="center">
  <a href="#get-started">Get started</a> ·
  <a href="#read-the-machine">Features</a> ·
  <a href="#choose-and-compare">Tools</a> ·
  <a href="#terminal-mode">Terminal mode</a> ·
  <a href="#documentation">Documentation</a> ·
  <a href="#how-it-works">How it works</a>
</p>

<p align="center"><strong>English</strong> | <a href="README.fr.md">Français</a></p>

<p align="center">
  <img src="docs/assets/plan.png" alt="The OpenBoostLLM plan: server settings, GPU memory and models" width="100%">
</p>

<p align="center"><em>Nothing changes before you click Apply.</em></p>

---

## What is OpenBoostLLM?

Ollama runs fine out of the box, but its defaults are the same on a 16 GB laptop and on a 128 GB workstation. A model that spills from the GPU onto the CPU can be several times slower; a context window sized too small cuts long documents short; a cache left uncompressed wastes memory.

OpenBoostLLM closes that gap. It works out how much memory your GPU can really use, asks what you need Ollama for, and builds a plan: server settings, a tuned `-opt` variant of each model with the largest context that truly fits, and optional generation settings. Your original models are never modified, every change is backed up, and a single click restores the previous state.

It was designed first for Apple Silicon Macs and also runs on Linux. **Windows support is experimental**: it is provided as is, without having been tested on a real PC. Feedback is welcome in the issues. The interface and the terminal mode are available in English and French.

## Read the machine.

*Hardware, Ollama and dependencies, checked before anything else.*

<img src="docs/assets/machine.png" alt="Machine screen" width="100%">

- **Hardware probe →** chip, memory, GPU, and the memory macOS actually lets the GPU use.
- **Installation detection →** the Ollama app, Homebrew, `ollama serve`, systemd, Docker or Windows, each handled the right way.
- **Dependency check →** installs or starts Ollama if needed, and offers pywebview for a native window.
- **Version hints →** flags an Ollama too old for the MLX engine, or Docker on a Mac where the GPU is out of reach.

## Fit every model.

*A plan sized to your memory and your use, applied only with your consent.*

- **Uses, not knobs →** pick chat, code, long documents, API or a mix; OpenBoostLLM translates that into settings.
- **Server settings →** flash attention, compressed context cache, parallel requests, loaded models, keep-alive and default context.
- **`-opt` variants →** for each model, the largest context that stays entirely on the GPU. Variants share the original files and take almost no space.
- **Generation, if you want →** lower temperature for code and documents. Never applied to reasoning models or to models whose publisher set these values.
- **Measured, not assumed →** speed before and after, with the context lowered automatically if a model still spills onto the CPU.
- **GPU memory on a Mac →** an optional, explicitly confirmed and **permanent** raise of the GPU memory limit. See [below](#gpu-memory-on-a-mac-a-permanent-setting).

## Choose and compare.

*Find the right model and keep your disk tidy.*

<img src="docs/assets/models.png" alt="Recommended models" width="100%">

- **Recommended →** models suited to your memory and uses. Each version is checked online against the Ollama registry, with its exact size, and downloads in one click.
- **Compare →** several versions of one model (Q4, Q8, MLX...) are downloaded and measured: speed, memory, and a mini quality test of 10 questions with checkable answers. Versions downloaded for the occasion can be deleted afterwards.
- **Tidy up →** the space actually used, duplicates, the last use seen by OpenBoostLLM, and deletion after confirmation.

## Stay in the loop.

*Live figures, network exposure and portable settings.*

<img src="docs/assets/monitor.png" alt="Live monitor" width="100%">

- **Monitor →** memory, memory pressure, GPU, swap and loaded models, refreshed every 2 seconds, with an alert when a model spills onto the CPU.
- **Network →** shows whether Ollama can be reached from the local network (it has no password) or whether `OLLAMA_ORIGINS=*` lets any website call it, and offers a reversible fix.
- **Profiles →** export your settings to a JSON file and import them on another computer, either adapted to its memory or exactly as they are. The GPU memory limit is never imported.
- **Restore →** goes back to how things were before OpenBoostLLM's first run.

## Get started

No need for Terminal: double-click your system's launcher in the OpenBoostLLM folder.

| Platform | Status | Launcher | Note |
|---|---|---|---|
| macOS (Apple Silicon) | Supported | `OpenBoostLLM.command` | Blocked the first time by macOS: see [First launch on a Mac](#first-launch-on-a-mac). |
| Linux | Supported | `OpenBoostLLM.sh` | If your file manager opens it in an editor, allow running it as a program. |
| Windows | Experimental | `OpenBoostLLM.bat` | If Python is missing, it offers to install it (winget) or opens the download page. |

### Your first run in three steps

**1. Launch.** Double-click the launcher, or run `python3 openboostllm.py`.

**2. Choose your use.** In **Use**, pick what Ollama is for, then click **Compute the plan**.

**3. Apply.** Review the **Plan**, untick anything you don't want, click **Apply**, then pick the `-opt` models in your apps.

### First launch on a Mac

OpenBoostLLM is not signed by Apple, so macOS blocks it the first time (“Apple could not verify…”). Right-click › Open no longer works since macOS Sequoia. Two ways to allow it, once, that work on recent versions (Sequoia, Tahoe and later):

1. **Terminal (always works, even without administrator rights)**: open Terminal, type `python3 ` (with a space), drag the `openboostllm.py` file onto the window, then press Enter. Type the command rather than pasting it: since macOS 26.4, pasting text copied from a browser triggers a warning.
2. **System Settings (administrator account)**: double-click `OpenBoostLLM.command`, click **Done** in the warning, then open **System Settings › Privacy & Security**, scroll down to **Security** and click **Open Anyway**. The button stays visible for about an hour after the attempt.

Once OpenBoostLLM is open, click **Create a shortcut** in **About**. This launcher is built on your Mac with Apple's own tools, so it is not quarantined and macOS never blocks it. OpenBoostLLM also clears the block from its own launchers.

### Shortcut and Terminal

The **Create a shortcut** button in **About** (or `python3 openboostllm.py --shortcut`) adds OpenBoostLLM, with its icon, to Launchpad and Spotlight on a Mac, to the Desktop and Start menu on Windows, and to the applications menu on Linux. No administrator rights are needed. If you move the folder, create the shortcut again.

On a Mac or Linux, OpenBoostLLM detaches from Terminal once started: the launcher's window closes by itself, and if you started it by hand, you can close Terminal without stopping it. Add `--foreground` to stay attached.

### Requirements

- **Python 3.8 or later.** The one that comes with macOS is fine. Only the standard library is used.
- **Ollama.** If it is missing, OpenBoostLLM offers to install it (Homebrew on a Mac, official script on Linux) or opens the download page. If it is stopped, it offers to start it.
- **pywebview (optional).** Shows the interface in its own window. If it is missing, OpenBoostLLM offers to download it into `~/.openboostllm/venv`, without touching the system Python; if you decline, the interface opens in the browser. On Linux, the window also needs the GTK bindings for Python, usually already installed (otherwise, for example: `sudo apt install python3-gi gir1.2-webkit2-4.1`).

The language follows the system's. Switch at any time with the Français / English selector at the bottom of the left panel, or with `--lang en` / `--lang fr`; the choice is remembered.

## GPU memory on a Mac: a permanent setting

On Macs with 24 GB or more, OpenBoostLLM can raise how much memory the GPU is allowed to use. **This setting is permanent: it is applied again every time the Mac starts**, until you undo it. It must be confirmed explicitly (a checkbox in the interface, the word `PERMANENT` typed in the terminal), and the `--yes` option never applies it.

To undo it, use **Restore**, or paste into Terminal the command shown after applying it. It is also saved, in both languages, in `~/.openboostllm/revert-gpu-memory.txt`:

```bash
sudo launchctl bootout system/com.openboostllm.wiredlimit; sudo rm -f /Library/LaunchDaemons/com.openboostllm.wiredlimit.plist; sudo sysctl iogpu.wired_limit_mb=0
```

## Terminal mode

Everything the interface does is also available from the command line.

```bash
python3 openboostllm.py --cli                          # interactive
python3 openboostllm.py --cli --usage code,docs --yes  # no questions
python3 openboostllm.py --cli --usage chat --dry-run   # show the plan without changing anything
python3 openboostllm.py --cli --sampling               # also adjust generation
python3 openboostllm.py --cli --restore                # go back to the original state
python3 openboostllm.py --recommend                    # recommended models
python3 openboostllm.py --compare llama3.1:8b          # compare quantisations
python3 openboostllm.py --cleanup                      # tidy up
python3 openboostllm.py --monitor                      # live monitor
python3 openboostllm.py --network                      # network check
python3 openboostllm.py --export                       # export a profile (to Downloads)
python3 openboostllm.py --import profile.json          # import (--import-mode exact to keep the values)
python3 openboostllm.py --shortcut                     # create a shortcut (--remove-shortcut to remove it)
```

Valid uses: `chat`, `code`, `docs`, `api`, `mixte` (mixed).

## Documentation

| I want to… | Start here |
|---|---|
| Tune Ollama for coding or long documents | **Use** › **Plan**, or `--cli --usage code,docs` |
| See the plan without changing anything | `--cli --dry-run` |
| Find a model that fits my Mac | **Models › Recommended**, or `--recommend` |
| Choose between Q4, Q8 and MLX | **Models › Compare**, or `--compare <model>` |
| Free up disk space | **Models › Tidy up**, or `--cleanup` |
| Check that Ollama is not exposed | **Network**, or `--network` |
| Copy my settings to another computer | **Profiles**, or `--export` / `--import` |
| Watch memory and GPU live | **Monitor**, or `--monitor` |
| Undo everything | **Restore**, or `--cli --restore` |

The **Help** page inside the app covers each step in detail.

## How it works

```
┌──────────────────────────── openboostllm.py ─────────────────────────────┐
│                                                                          │
│   Graphical interface                         Terminal mode (--cli)      │
│   local page on 127.0.0.1, token-protected    same engine, same steps    │
│   pywebview window, or the browser                                       │
│                     │                                   │                │
│                     └─────────────────┬─────────────────┘                │
│                                       │                                  │
│   Engine: hardware · plan · apply · benchmark · restore · tools          │
│                                                                          │
└──────────┬────────────────────────────┬────────────────────────────┬─────┘
           │                            │                            │
   Ollama HTTP API              System settings              Ollama registry
   (127.0.0.1:11434)       launchctl · systemd · setx      sizes · MLX versions
                                  · sysctl (Mac)
```

| Layer | Stack |
|---|---|
| Engine | Python 3.8+, standard library only |
| Interface | One HTML page, vanilla JavaScript, served locally with a per-session token |
| Window | pywebview (optional), otherwise the default browser |
| Launchers | `.command` (macOS), `.sh` (Linux), `.bat` (Windows) |
| Data | `~/.openboostllm/`: backups, reports, preferences |

## Files and uninstalling

Backups, reports and preferences live in `~/.openboostllm/`. To uninstall: use **Restore** first, then delete that folder, the shortcut (**About › Remove the shortcut**) and the OpenBoostLLM folder.

## Why “OpenBoostLLM”?

**Open** because it is free software and nothing leaves your computer. **Boost** because the point is to get the most out of the hardware you already own. **LLM** because that is what it tunes.

## License

OpenBoostLLM is released under the [MIT License](LICENSE), © 2026 Philippe Buschini. It is an independent project, not affiliated with Ollama.
