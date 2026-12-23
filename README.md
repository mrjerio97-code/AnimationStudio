# AnimationStudio — Paper Birds Toolkit

A Windows toolchain for generating and compositing short animated scenes with
[MiniMax H3 Ref2VA](https://huggingface.co/mini-max) (video + synchronized
speech) running locally in ComfyUI, then keying the results onto animated
background plates.

Built for the *Paper Birds* paper-fold animation project: two folded-paper
characters (Pip and Reed) performing timed dialogue on a golden bridge. The
same pipeline works for any two-character scene with a solid-colour backing.

## Why this project

Most local video-generation work is one-off prompting: a prompt, a seed, and
hope. This toolkit turns that into an engineering pipeline. Scene scripts
build ComfyUI API graphs programmatically with checksum-verified inputs,
cached results per recipe and guarded re-runs, so a shot is defined by data
rather than a chat history. Existing takes can be re-keyed and re-staged from
saved JSON recipes without regenerating anything.

The repository also documents findings that anyone running MiniMax H3 or
similar local models will hit: seed sensitivity that can silently replace a
chroma backing screen with scenery, VRAM and port management via a dedicated
offline server instance, guide-audio padding for lip-synced dialogue, and
per-character keying parameters that preserve faint detail edges while
removing colour spill.

**Status:** actively developed, single maintainer. Scenes 0–2 of the Paper
Birds series have been rendered with this pipeline; the toolkit is being
opened up so other creators can reproduce and extend shots.

## Roadmap

This project is under active development. Planned work, roughly in order:

- [ ] Configurable scene templates: move hardcoded paths, frame counts and
      dialogue constants out of the scripts into a per-scene config file
- [ ] Automated checks for the keying engine (matte sanity tests on sample
      frames) and input verification tests
- [ ] Reproduce an approved take end-to-end from its JSON recipe alone
- [ ] Support for more than two characters (separation and placement controls)
- [ ] CI for the test suite and documentation builds
- [ ] Guide for adapting the pipeline to other chroma colours and models

Ideas, bug reports and pull requests are welcome — open an issue to start a
discussion.

## How it works

1. **Generate** — A scene script builds a ComfyUI API graph for MiniMax H3
   Reference-to-Video: character reference images, a timed speech track, and a
   pure magenta (`#FF00FF`) backing screen. A dedicated local server
   (`tests/h3/serve.py`) runs ComfyUI in offline mode on port 8197, isolated
   from the regular Desktop install.
2. **Key** — The independent keying engine removes the magenta per character
   (each bird gets its own slider set and mask logic), recovering faint feather
   edges, removing pink spill and protecting fine details.
3. **Stage** — The keying studio places the keyed characters on the animated
   background plate, adds contact shadows, warm light and soft blur, previews
   the composite, and exports a bridge MP4 or a transparent ProRes 4444 MOV.

Existing takes can be re-keyed and re-staged without running generation again.

## Repository layout

The folder structure mirrors the runtime layout the scripts expect. Keep it
intact when cloning.

```
tests/h3/                        Dedicated ComfyUI server + submission toolkit
  serve.py                       Offline ComfyUI launcher (port 8197)
  toolkit.py                     Workflow submission, verification, checking
  manual_scene.py                Start/stop helper for the local server
PaperBirdsAnimatic/              Scene generation scripts
  opening.py                     Shared paths, worker and helper setup
  opening_v4.py                  Worker wait logic
  bridge_ref.py                  Model checks, checksums, reporting
  magenta_v2.py                  Scene 1 magenta generation (example)
  scene002_magenta_41716.py      Scene 2 magenta generation (full example)
  scene000.py                    Multi-bird scene with compositor placement
PaperBirdsIndependentScene001/   Keying engine + studio, Scene 1 variant
PaperBirdsIndependent41716/      Keying engine + studio, Scene 2 variant
launchers/                       Example .cmd launchers (edit paths for your machine)
examples/                        Saved keying preset JSON
docs/                            Workflow guide and settings reference
```

## Requirements

- Windows 10/11, NVIDIA GPU with enough VRAM for the H3 models.
- ComfyUI Desktop with the Krea install at
  `%LOCALAPPDATA%\Comfy-Desktop\ComfyUI-Installs\Krea\ComfyUI` (the launchers
  use its bundled Python environment). Other ComfyUI installs can work if you
  edit `serve.py` and the launchers.
- Python packages used by the scripts: `av` (PyAV), `numpy`, `pillow`,
  `opencv-python`, `psutil`, `imageio-ffmpeg`.
- MiniMax H3 model files (not included in this repo):
  - `minimax_h3_ref2va_pruned-w4a8_convrot_pruned.safetensors` (unet)
  - `qwen3vl_4b_int4_convrot.safetensors` + `mmh3-4b-ClipProj-v3.1-mlp.safetensors` (clip proj)
  - `minimax_h3_video_vae_int8_convrot.safetensors`, `minimax_h3_audio_vae_fp32.safetensors` (vae)
- Your own assets: character reference PNGs, dialogue WAVs, background plate
  video. The scripts reference them by path; update the paths at the top of
  each scene script (or copy the scene script and edit its constants).

## Quick start

1. Clone this repo and keep the folder layout.
2. Edit the constants at the top of a scene script (output folder, dialogue
   WAV, background plate, reference images) to point at your assets.
3. Close ComfyUI Desktop to free GPU memory.
4. Run `launchers/run-scene002-magenta.cmd` (edit paths if needed). The script
   verifies models and audio, builds the graph, submits it to the local
   server, and trims/crops the result.
5. Run `launchers/open-independent-keys.cmd` to open the keying studio, load
   the generated magenta footage, adjust the per-character key sliders, place
   both characters and export the composite.

`launchers/stop-h3-manual.cmd` frees port 8197 if a previous server session
is still open.

## Scene scripts as templates

`scene002_magenta_41716.py` is the clearest end-to-end example: magenta
EmptyImage + two character references + padded guide WAV + timed dialogue
tags in the prompt. To start a new scene, copy it, then update in one pass:
reference images, dialogue checksum, guide padding, frame counts, prompt,
seed, output prefix, cache and export paths. Run with `--check` / `--test`
before a full render.

## Notes and known limits

- The keying engines are tuned for two separated characters on a flat
  magenta screen; characters that touch or cross sides need mask work.
- Seeds matter: different seeds can change whether the model keeps the solid
  magenta screen. Check the raw background before keying each take.
- H3 ignored the magenta instruction for some character-reference takes and
  produced tinted backgrounds; the engine has per-take fallback keying
  (`slate_key`, `navy_key` in the Scene 0 script) for those cases.
- Generated media, logs and cached runs are git-ignored. Save approved takes
  and their JSON recipes separately.

## License

Code is MIT licensed (see [LICENSE](LICENSE)). Character artwork, story
material and generated footage from the Paper Birds project are **not**
included and are not licensed by this repository.