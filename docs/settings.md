# Settings reference

Approved values from the Paper Birds production, kept for reproducing takes.

## Keying studio — independent keys

Both characters in one shot use the same eight keying controls with
per-character values. Reed's indigo/purple paper needs more detail protection
and less cleanup than Pip's mint paper.

| Control | Pip | Reed |
|---|---:|---:|
| Adaptive screen | 100 | 100 |
| Protect details | 9 | 38 |
| Screen threshold | 87 | 87 |
| Motion detail | 78 | 78 |
| Edge colour cleanup | 96 | 82 |
| Edge contraction | 0 | 0 |
| Feather | 40 | 40 |
| Feather cleanup | 45 | 32 |

Shared staging values: Shadow strength 88, Softness 44, Hop response 100,
Cast direction 88, Warm light 34, Valley blur 14.

## Placement presets (1280 x 720)

| Shot | Pip scale | Pip X | Ground Y | Reed scale | Reed X | Ground Y |
|---|---:|---:|---:|---:|---:|---:|
| Scene 1 matched | 43% | 454 | 587 | 75% | 899 | 598 |
| Scene 2 seed 41716 | 35% | 525 | 590 | 71% | 899 | 600 |

Source foot anchors: Pip (280,695) and Reed (1068,704) for Scene 1;
Pip (390,683) and Reed (864,698) for Scene 2. Scene 2 groups connected alpha
shapes by centroid X relative to 730 to keep Reed's beak and Pip's raised wing
intact, with a six-pixel margin around Reed on empty background.

## H3 generation

| Setting | Value |
|---|---|
| Model | `minimax_h3_ref2va_pruned-w4a8_convrot_pruned.safetensors`, default dtype |
| ClipProj | `qwen3vl_4b_int4_convrot.safetensors` + `mmh3-4b-ClipProj-v3.1-mlp.safetensors`, auto, cuda:0, resident |
| VAEs | `minimax_h3_video_vae_int8_convrot.safetensors`, `minimax_h3_audio_vae_fp32.safetensors` |
| Guider | BasicGuider, simple scheduler, 20 steps, denoise 1.0, res_multistep |
| LoRA / sigma shift | none |
| Resolution | 896 x 512, 24 fps |
| Length | 175 frames, trimmed to 168 |
| Memory | Free ClipProj encoders after conditioning; all models before video decode |

## Dialogue timing (Scene 2 example)

| Speaker | Window | Line |
|---|---|---|
| Pip | 0.12–2.75 s | "There's a new bird living down by the pond!" |
| Reed | 3.10–4.36 s | "Oh, how lovely." |
| Pip | 4.50–6.39 s | "Oh no, it's terrible!" (beak closed 5.15–5.40 s) |

Guide WAV: dual mono PCM16, 48 kHz, end-padded to 350,000 samples per channel
for 175 frames. Use the original unpadded recording for final audio.