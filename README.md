# Nebula

**Native C++ / CUDA 3D multimodal video explorer and disk organizer** powered by [Mistral Multimodal Embed (Clipstral 1.24B)](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) and native `whisper.cpp` CUDA speech-to-text — **zero Python runtime required**.

![Nebula 3D Media Space](docs/screenshot.png)

## Features

- **Pure C++ / CUDA Clipstral 1.24B Engine** — loads `model.safetensors` directly onto your NVIDIA GPU with a native C++ Tekken ByteLevel BPE tokenizer. Runs full **BF16** (~2.5 GB VRAM, 0.9999+ cosine match to PyTorch) or **Ada FP8 (E4M3)** Tensor Cores (~1.5 GB compact loader, >99% accuracy) with automatic free-VRAM GPU selection.
- **Visual + Spoken (Podcast) Indexing** — producer-consumer CPU/GPU pipeline (`ffmpeg` frame/thumbnail prefetch overlapped with Clipstral + native C++/CUDA `whisper.cpp` FlashAttention speech-to-text) plus automatic folder watching (`QFileSystemWatcher`) for newly dropped or deleted videos.
- **Multi-Library Workspaces (`Libraries`)** — keep separately indexed folders (e.g. `Podcasts`, `Reference Clips`, `Tutorials`) side by side in SQLite and switch between them instantaneously without wiping cache.
- **3D UMAP Nebula, Volumetric GMM+AIC Clouds & Live Hover Scrubbing** — GPU-accelerated 3D UMAP rendered in OpenGL 3.3 Core. Hovering any video enlarges it and plays/scrubs a live flipbook preview from its cached 4D-snake frames with a scrub bar (zero extra disk I/O). Hovering any cluster pill spotlights its volumetric diffuse nebula cloud; clicking opens a familiar **Grid / List folder view** with inline locked cluster renaming, `.m3u` playlist launch, and zero-copy symlink export.
- **4D Video Snakes** — click any video to blow it up into its time-ordered trajectory through 3D embedding space, complete with Catmull-Rom time-gradient splines, per-section thumbnails, chapter labels, reverse **"Similar"** scene search, and one-click timestamp jumping in `mpv` / `vlc`.
- **Purposeful 3D Projections (`Axes`)** — smoothly morph at 60 FPS between **Auto 3D UMAP**, **Custom X · Y · Z Axes** (mixing metadata like `Length`, `Talkiness`, `Date`, `Size`, `Resolution`, single concepts like `comedic`/`calm`, and bipolar contrasts like `serious vs comedic`), and **Guided UMAP** (steering the manifold around any topic lens).
- **Power Search & Reverse Video Search** — supports boolean vector arithmetic (`bigfoot -podcast`, `forest + thermal`), right-click **"Find Similar"** reverse video/scene search, and a collapsible **Timestamped Match Jump List** drawer with one-click `mpv` timestamp jumps and `.m3u` playlist playback.
- **3-Tier Fine-Grained AI Labeling (`AI Labels`)** —
  1. **c-TF-IDF + Clipstral Reranking:** extracts distinctive keyphrases from your Whisper transcripts and filenames and reranks them against each cluster centroid.
  2. **220+ Concept Visual Taxonomy:** fine-grained offline fallback (SQLite-cached embeddings) for silent clips and 4D-snake chapters.
  3. **Local OpenAI-Compatible LLM / VLM:** connect `llama-server`, Ollama, vLLM, or any `/v1/chat/completions` server (with optional thumbnail vision + automatic text-only fallback) to synthesize crisp human titles for clusters and 4D-snake chapters.
- **Safe Disk Organizer, Near-Duplicates & Exports** — move files on disk by Auto-Clusters, custom Prompt Buckets, or 3D Box-Selection with dry-run preview, collision-safe atomic moves, and persistent **Undo / Redo** (`Ctrl+Z` / `Ctrl+Shift+Z`); scan for **Near-Duplicate** videos by embedding similarity; or export virtual **Symlink Folders** and **`.m3u` playlists** without touching original files.

### 4D Video Snake Inspection & GMM+AIC Cluster Folder View

| 4D Snake Blow-Up | Clickable GMM+AIC Cluster Folder |
| :---: | :---: |
| ![4D Video Snake](docs/snake.png) | ![GMM Cluster Folder UI](docs/folder.png) |

## Keyboard Shortcuts

| Key | Action |
| --- | --- |
| `/` | Focus semantic search bar |
| `Esc` | Close overlay / popover / folder / 4D snake, or clear search |
| `Tab` | Toggle between Explorer and Organizer modes |
| `O` | Open and index a media folder |
| `S` | Toggle all ambient 4D snake trails |
| `C` | Toggle GMM diffuse cluster clouds & pills |
| `L` | Recompute 3D UMAP & GMM-AIC layout |
| `Space` | Open hovered video / section (or focus matches) |
| `F` | Fly 3D camera to matching videos |
| `R` | Reset 3D camera view |
| `Ctrl+Z` / `Ctrl+Shift+Z` | Undo / Redo file organization batch |
| `?` | Toggle shortcuts overlay |
| `Q` | Quit |

## Requirements & Model Setup

- **Build dependencies:** CUDA Toolkit (`/opt/cuda`, `nvcc`), Qt 6 (`core`, `gui`, `network`, `qml`, `quick`, `quickcontrols2`, `opengl`, `dbus`), `sqlite3`, `ffmpeg`/`ffprobe`.
- **Clipstral 1.24B weights:** download [mistralai/Mistral-Multimodal-Embed-1B](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) into `~/.cache/nebula/models/Mistral-Multimodal-Embed-1B/` (or set `NEBULA_MODEL_DIR`).
- **Whisper speech-to-text (optional, recommended):** place native `whisper-cli` (from [whisper.cpp](https://github.com/ggml-org/whisper.cpp) compiled with `-DGGML_CUDA=ON`) on `$PATH` (e.g. `~/.local/bin/whisper-cli`) and `ggml-base.bin` at `~/.cache/nebula/models/whisper/ggml-base.bin` (or set `NEBULA_WHISPER_MODEL`).

## Build, Test & Install

```sh
./bin/build
./bin/test
./bin/install
```

## Headless CLI

Nebula also exposes scriptable CLI subcommands with `--json` output:

```sh
nebula bench --json
nebula index /path/to/videos --precision fp8 --json
nebula index /path/to/videos --no-transcribe --json
nebula search "bigfoot" --dir /path/to/podcasts --json
nebula cluster --dir /path/to/videos --json
```

## License

MIT — see [LICENSE](LICENSE).
