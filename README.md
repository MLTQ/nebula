# Nebula

Native C++ / CUDA 3D multimodal media explorer and disk organizer powered by [Mistral Multimodal Embed (Clipstral 1.24B)](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B).

![Nebula 3D Media Space](docs/screenshot.png)

## What it does

- **Pure C++ / CUDA Clipstral 1.24B engine** — loads `model.safetensors` directly onto your NVIDIA GPU with zero Python stack. Runs full **BF16** (~2.5 GB VRAM, 0.9999+ cosine match to PyTorch) or **Ada FP8 (E4M3)** Tensor Cores (~1.25 GB weights, >99% accuracy) on RTX 40-series GPUs.
- **Visual + Spoken (Podcast) Indexing** — encodes 16-frame video clips via Clipstral's vision + spatio-temporal encoder, plus sidecar/embedded subtitles (and optional local Whisper speech-to-text) via Clipstral's long-context text tower into the same 1,024-dim space.
- **3D UMAP Thumbnail Nebula (Explorer Mode)** — GPU-accelerated 3D UMAP projection rendered with OpenGL 3.3 Core. Hover over any floating thumbnail to enlarge it and inspect matching transcript quotes with timestamps; click to launch it in your default video player.
- **Real-Time Semantic Downselection** — type a concept like `bigfoot` into the search bar (~2 ms on RTX 4090) to smoothly desaturate and dim irrelevant episodes while keeping matching videos vivid in full color.
- **Disk Organizer Mode** — group videos by auto-clusters, custom prompt buckets, or 3D box-selection; preview every move before touching disk; apply atomically with full persistent **Undo / Redo** (`Ctrl+Z` / `Ctrl+Shift+Z`).

## Keyboard Shortcuts

| Key | Action |
| --- | --- |
| `/` | Focus semantic search bar |
| `Esc` | Clear search, selection, or help overlay |
| `Tab` | Switch between Explorer and Organizer modes |
| `O` | Open and index a media folder |
| `Space` | Open hovered video (or focus matches) |
| `F` | Fly 3D camera to matching videos |
| `R` | Reset 3D camera view |
| `Ctrl+Z` | Undo last file organization batch |
| `Ctrl+Shift+Z` | Redo undone file organization batch |
| `?` | Toggle keyboard shortcuts overlay |
| `Q` | Quit |

## CLI Usage

Nebula also provides headless commands with `--json` output:

```sh
nebula bench --json
nebula index /path/to/videos --precision fp8 --json
nebula index /path/to/podcasts --transcribe --json
nebula search "bigfoot" --dir /path/to/podcasts --json
nebula cluster --dir /path/to/videos --json
```

## Build & Install (Omarchy / Arch)

```sh
./bin/build
./bin/test
./bin/install
```
