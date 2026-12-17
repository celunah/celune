# Voice Design

Updated: Dec 17, 2026 (POC-2 Calm reference update)

This document describes how Celune's voice identities were created, selected,
and refined.

> [!NOTE]
>
> Nol is a separate character and is not covered by this Celune voice-design
> document.

## Who is Celune

A comprehensive explanation is available in her lore documentation.

Please check [the Book of
Celune](https://github.com/celunah/celune/blob/main/resources/about/book-of-celune.pdf)
for lore-accurate details and a comprehensive description of Celune.

## Pronunciation glossary

Celune can be pronounced in one of two ways:

- English-style: Seh-LOON (IPA: /sɛˈluːn/, \[ˌsɛˈluːn\])
- French-style: Say-LUNE or See-LUNE, approximation: Say-L(Y)OON or See-L(Y)OON,
  (IPA: /seɪˈlyn/ or /seˈlyn/)

Phonetic IPA forms of Celune are only available for the canonical English way of
saying her name. French-style IPA is left simplified.

Parts in brackets may not be said equally by all speakers, as they're not native
English sounds.

Her name was made by appending a "Ce-" prefix from "celestial" onto the French
word "lune", meaning "moon".

## Models

All TTS models voice cloning from samples found in your CEVOICE or CECHAR voice
pack.

Celune native models were removed as of version 4.0.0. If you wish to use them,
please downgrade Celune to an older version.

Refer to the following models for details:

- [Qwen3-TTS](<https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base>)
- [VoxCPM2](<https://huggingface.co/openbmb/VoxCPM2>)
- [Pocket TTS](<https://huggingface.co/kyutai/pocket-tts>)
  [(ungated)](<https://huggingface.co/lunahr/pocket-tts-ungated>)
- [dots.tts](<https://huggingface.co/dots-studio/dots.tts-mf>)
- [Ming 3.0 TTS](<https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5B>)
- [SoulX-Singer](<https://huggingface.co/Soul-AILab/SoulX-Singer>)*

<sub><sup>Models marked * generate singing instead of speech.</sup></sub>

## Reference text

These are the current speaking-reference transcripts from
`voices/poc2.cevoice`:

> Calm:
>
> ```text
> Take your time. There’s no need to have an answer yet. We can let things settle for a moment. Then, when you’re ready, we can talk through what comes next.
> ```
>
> Balanced:
>
> ```text
> I feel like something good is about to happen. Really, it's just bound to come.
> ```
>
> Bold:
>
> ```text
> Wait. That wasn't supposed to happen. Show me what changed.
> ```
>
> Upbeat:
>
> ```text
> You found it. I thought we'd have to wait until tomorrow.
> ```

The audio gallery's backend comparisons are archived from an earlier pack
snapshot and do not use all of these current reference lines.

## Reference prompts

A base prompt was used to create the main voice with [Gemini 3.8 Flash
TTS](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-3-8-text-to-speech/):

```text
A feminine voice in a low register, clear and steady with mild airiness. Balanced, composed delivery with natural, restrained expression. Fully voiced, not breathy or whispered.
```

It was then guided by a style delivery prompt. They are listed below.

> Calm:
>
> ```text
> slightly hushed delivery, very subtle modulation, not a whisper
> ```
>
> Balanced:
>
> ```text
> No extra prompt
> ```
>
> Bold:
>
> ```text
> high energy, with richer modulation
> ```
>
> Upbeat:
>
> ```text
> playful with joy, richer modulation, slightly higher pitched
> ```

## Effects

Celune's voice does not incorporate any additional audio effects to ensure a
clean, natural delivery.

The voices were cleaned up of background noise.

## Output format

This format is currently enforced by Celune's DSP outputs.

- 48kHz stereo, signed 24-bit PCM, FLAC
