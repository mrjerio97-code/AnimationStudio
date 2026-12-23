# Workflow guide

## 1. Generation (magenta two-shot)

The generation script (`PaperBirdsAnimatic/scene002_magenta_41716.py`) assembles
a ComfyUI API graph for MiniMax H3 Reference-to-Video:

- **Picture 1**: an `EmptyImage`, 896 x 512, batch 1, pure magenta `#FF00FF`.
  The prompt asks for an even magenta screen including under the feet and
  through gaps.
- **Pictures 2 and 3**: the two character reference PNGs, uploaded to the
  worker input folder and checked by checksum.
- **Guide audio**: the dialogue WAV padded at the end (350,000 samples per
  channel for 175 frames), connected via `MiniMaxH3AddGuide` with the audio
  VAE and positive conditioning.
- **Prompt**: character placement (widths, heights, facing), framing, lighting,
  and timed `<d>[English] ...</d>` dialogue tags. Only the speaker articulates;
  include explicit beak-closed pauses.

Key settings used for the approved take:

| Setting | Value |
|---|---|
| Resolution | 896 x 512 |
| FPS | 24 |
| Length | 175 frames (trimmed to 168) |
| Steps | 20, simple scheduler, res_multistep |
| Denoise | 1.0 |
| Seed | 41716 |
| LoRA | none |
| Reference size | match |

The script validates model files and sizes, the dialogue WAV format, and the
guide padding before submitting. Results are cached by recipe; a finished take
is protected by an existing-output guard.

## 2. Post-processing

The script trims frame 0 to 168, crops 896 x 504 at (0,4), Lanczos-scales to
1280 x 720 and writes the final MP4, plus a preliminary alpha MOV and a bridge
preview.

## 3. Independent keying

`PaperBirdsIndependent41716/studio.py` opens a Tkinter studio with separate
tabs for each character. Eight keying sliders per character control the magenta
removal:

| Control | Meaning |
|---|---|
| Adaptive screen | Blend the baseline with the screen sampled on each frame |
| Protect details | Retain faint feather edges; lower if pink survives |
| Screen threshold | Clear more background vs keep softer edges |
| Motion detail | Recover soft, moving wings from nearby paper colours |
| Edge colour cleanup | Remove reflected magenta, borrow inner feather colour |
| Edge contraction | Positive shrinks the matte, negative expands it |
| Feather | Soften the matte in hundredths of a pixel |
| Feather cleanup | Reduce pink traces on fine tips while keeping alpha |

Placement controls scale and move each character around their landing point,
set the ground plane, and control shadows, warmth and blur. Load a saved
preset JSON (see `examples/`) to reproduce approved settings. Existing magenta
footage can be re-keyed without running H3.

Inspect Matte and Bridge at the opening, the widest wing pose and the last
frame — especially beaks, crests, wing folds and gaps between toes. If the
characters touch or change sides, revisit the masks.

## 4. Starting a new scene

1. Copy the successful generation script, launcher and keying studio into new
   scene-specific paths.
2. Update together: comparison guard, input references, dialogue checksum,
   guide, timing JSON, prompt, frame counts, audio samples, duration checks,
   output prefix, cache and export paths.
3. Run the script's `--check` and `--test` modes before handing over the
   launcher.
4. Recalibrate foot anchors, character separation and apparent heights against
   the previous shot.
5. Check the raw generated background before keying — seed changes can turn
   the magenta screen into scenery.
6. Inspect the final cut with sound. Preserve previous takes.

A third character needs additional separation and placement controls.