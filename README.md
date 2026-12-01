# Nebula

**Native C++ / CUDA 3D multimodal video explorer and disk organizer** powered by [Mistral Multimodal Embed (Clipstral 1.24B)](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) and native `whisper.cpp` CUDA speech-to-text — **zero Python runtime required**.

![Nebula 3D Media Space](docs/screenshot.png)

## Features

- **Pure C++ / CUDA Clipstral 1.24B Engine** — loads `model.safetensors` directly onto your NVIDIA GPU with a native C++ Tekken ByteLevel BPE tokenizer. Runs full **BF16** (~2.5 GB VRAM, 0.9999+ cosine match to PyTorch) or **Ada FP8 (E4M3)** Tensor Cores (~1.5 GB compact loader, >99% accuracy) with automatic free-VRAM GPU selection.
- **Visual + Spoken (Podcast) Indexing** — extracts keyframes via `ffmpeg`, encodes video clips through Clipstral's vision + 4-layer temporal encoder, and transcribes speech **by default** using native C++/CUDA `whisper.cpp` (`whisper-cli` with FlashAttention) into timestamped chunks embedded in the same 1,024-dim space.
- **3D UMAP Thumbnail Nebula & Volumetric GMM+AIC Clusters** — GPU-accelerated 3D UMAP projection rendered with OpenGL 3.3 Core. Fits a Gaussian Mixture Model with Akaike Information Criterion (AIC) to automatically choose the optimal cluster count $K^*$, rendered as **volumetric diffuse nebula clouds** with clickable floating cluster pills that open a familiar **Grid / List folder view** of member videos.
- **4D Video Snakes** — click any video to blow it up into its time-ordered trajectory through 3D embedding space, complete with Catmull-Rom time-gradient splines, per-section thumbnails, chapter labels, and one-click timestamp jumping in `mpv` / `vlc`.
- **Purposeful 3D Custom Axes (`Axes`)** — smoothly morph your entire library at 60 FPS from auto 3D UMAP onto any three custom X / Y / Z axes combining **metadata** (`Length`, `Talkiness`, `Date`, `Size`, `Resolution`), **single semantic concepts** (`comedic`, `calm`, `cinematic`), or **bipolar contrasts** (`serious vs comedic`, `chaotic vs calm`).
- **Real-Time Semantic Downselection** — type any topic (e.g. `bigfoot`) in the search bar (~2 ms on RTX 4090) to smoothly desaturate and dim irrelevant videos while keeping visual and spoken matches vivid in color.
- **3-Tier Fine-Grained AI Labeling (`AI Labels`)** —
  1. **c-TF-IDF + Clipstral Reranking:** extracts distinctive keyphrases from your Whisper transcripts and filenames and reranks them against each cluster centroid.
  2. **220+ Concept Visual Taxonomy:** fine-grained offline fallback (SQLite-cached embeddings) for silent clips and 4D-snake chapters.
  3. **Local OpenAI-Compatible LLM / VLM:** connect `llama-server`, Ollama, vLLM, or any `/v1/chat/completions` server (with optional thumbnail vision + automatic text-only fallback) to synthesize crisp human titles for clusters and 4D-snake chapters.
- **Safe Disk Organizer Mode** — move files on disk by Auto-Clusters, custom Prompt Buckets, or 3D Box-Selection with dry-run preview, collision-safe atomic moves, and persistent **Undo / Redo** (`Ctrl+Z` / `Ctrl+Shift+Z`).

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
