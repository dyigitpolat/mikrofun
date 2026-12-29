# MikroFun — Pure-Browser Karaoke Stage

A clean, modular TypeScript + Vite 6 + Tailwind CSS v4 pure-browser karaoke application featuring:
- **Upload Any Song or Music Video**: Choose (or drop) an audio or video file — MP3, M4A, WAV, FLAC, OGG, MP4, MOV, WebM, MKV… It is decoded, separated into vocals and backing track in a Web Worker (WebGPU or WASM ONNX model, with a zero-download Mid/Side DSP fallback), matched with synced lyrics from its tags or file name, and saved in browser OPFS for instant `< 1 s` replay. Files never leave your device.
- **Editorial Hug Cinema Stage**: Your video (or cover art) as a darkened muted backdrop behind an adjustable scrim (with graceful ambient fallback), Apple Music Sing multi-line left-aligned scrolling lyrics with 60 fps progressive `--fill` word sweeps, sleek full-width bottom **Melody Ribbon** (`3.8 s` lookahead, F0 contours, live voice trail), circular SVG accuracy ring, and live `AudioWorklet` McLeod Pitch Method (MPM) microphone scoring (`0–10,000` pts, octave-invariant `mod 12`, plus mic-free **Simulate Singing** mode).
- **Minimal Cinema Controls**: Ultra-slim bottom bar (`Play/Pause`, timeline scrubber, `Mic`) paired with a frosted top-right **`⚙ Settings`** menu housing Display (`Melody Ribbon`, `Score & Ring`, `Romanization`, `Video Scrim`), Audio (`Karaoke/Original`, `Guide Vocal`, `Speaker Mode`), and Singing & Sync controls.

## Live App

Open **[https://dyigitpolat.github.io/mikrofun/](https://dyigitpolat.github.io/mikrofun/)** in any modern browser (Chrome, Edge, Firefox, or Safari).

Vocal removal uses the GPU through WebGPU where the browser offers it (on iPhone, iPad, and Mac Safari that means version 26 or newer). Without WebGPU it still works, but on the CPU it can take several times longer than the song itself; the import bar shows the time left, and **Stop & Sing Now** lets you start with the part that is ready.

## Quick Start

```bash
git clone https://github.com/dyigitpolat/mikrofun.git
cd mikrofun
npm install
npm run dev
```

Open the printed `http://localhost:5173` URL in your browser.

## Scripts

```bash
npm run typecheck   # Strict TypeScript check (tsc --noEmit)
npm run test        # Vitest unit tests (audio, lyrics, pitch, UI status)
npm run build       # Typecheck + production Vite bundle (relative base './' for GitHub Pages)
npm run preview     # Serve production build locally
```

## Module Layout

- `src/types/karaoke.ts` — Shared strict TypeScript interfaces (zero `any`)
- `src/audio/` — Media file reader/decoder, local & YouTube video backdrops, COLA Hann `StemBuilder`, Web Worker `ChunkSeparator`, `GpuUnet` (runs the vocal model in Safari without ONNX Runtime), `SongOpfsCache`, and `KaraokePlaybackEngine`
- `src/lyrics/` — YouTube title cleaner, LRC/ELRC/`lyricsfile` parser, CORS LRCLIB + SponsorBlock client, Hangul/multilingual romanizer, aligner that fits timed lyrics to the extracted vocals (start, tempo, longer breaks, cut sections), and CTC Viterbi aligner
- `src/pitch/` — McLeod Pitch Method (MPM), `AudioWorklet` live mic tracker, offline melody/note-bar extractor, and cosine pitch-scoring engine
- `src/ui/` — 60 fps `PitchStageCanvas`, Apple Music Sing `LyricsOverlayController`, `SongImportController`, stage layout/bindings, modals, status formatters, and `AppController`
- `public/worklets/` — Zero-allocation `mpm-processor.js` AudioWorklet
