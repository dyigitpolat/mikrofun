/**
 * Declarative HTML templates for the MikroFun (`Editorial Hug`) dark-cinema stage shell.
 *
 * Broken into focused section builders (`buildHeaderMarkup`, `buildStageMarkup`,
 * `buildControlsDockMarkup`, `buildModalsMarkup`) so layout changes remain clear
 * and isolated from DOM bindings and runtime state.
 */

/**
 * Compute the true-alpha CSS `background` value for `[data-testid="stage-scrim"]`.
 *
 * At `scrimFraction >= 0.999` (`100%`), returns solid `'rgb(7, 7, 11)'` so mathematically
 * 0% of the underlying video or thumbnail can bleed through. Below `100%`, smoothly
 * scales the radial vignette stops so `center = p` converges cleanly to `1.0` at `p = 1`.
 */
export function buildStageScrimBackground(scrimFraction: number): string {
  const safe = Number.isFinite(scrimFraction) ? scrimFraction : 0.9;
  const p = Math.max(0, Math.min(1, safe));
  if (p >= 0.999) {
    return 'rgb(7, 7, 11)';
  }
  const center = p;
  const mid = p + (1 - p) * 0.35;
  const edge = p + (1 - p) * 0.65;
  return `radial-gradient(ellipse at 50% 42%, rgba(7,7,11,${center.toFixed(3)}) 0%, rgba(7,7,11,${mid.toFixed(3)}) 68%, rgba(6,6,10,${edge.toFixed(3)}) 100%)`;
}

/** Compose the complete MikroFun Karaoke Stage document shell. */
export function buildFullStageMarkup(): string {
  return [
    buildHeaderMarkup(),
    buildStageMarkup(),
    buildControlsDockMarkup(),
    buildModalsMarkup(),
  ].join('\n');
}

function buildHeaderMarkup(): string {
  return `
    <header class="sticky top-0 z-40 border-b border-white/10 bg-zinc-950/90 backdrop-blur-xl">
      <div class="max-w-7xl mx-auto px-3 sm:px-4 py-2.5 flex flex-col gap-2.5 min-w-0">
        <div class="flex flex-wrap items-center gap-2.5 sm:gap-3 min-w-0">
          <div class="flex items-center gap-2.5 shrink-0">
            <svg
              data-testid="brand-logo"
              class="w-8 h-8 shrink-0"
              viewBox="0 0 40 40"
              fill="none"
              role="img"
              aria-label="MikroFun logo"
            >
              <defs>
                <clipPath id="mf-mic-mesh">
                  <circle cx="20" cy="14.2" r="3.3" />
                </clipPath>
              </defs>
              <rect x="2" y="2" width="36" height="36" rx="10" fill="#0d0e14" stroke="rgba(255,255,255,0.16)" stroke-width="1.5" />
              <rect x="7.5" y="10" width="3.0" height="20" rx="1.5" fill="#f4f4f5" />
              <rect x="12.7" y="15" width="3.0" height="15" rx="1.5" fill="#a1a1aa" />
              <rect x="18.5" y="20.5" width="3.0" height="9.5" rx="1.5" fill="#34d399" />
              <rect x="24.3" y="15" width="3.0" height="15" rx="1.5" fill="#a1a1aa" />
              <rect x="29.5" y="10" width="3.0" height="20" rx="1.5" fill="#f4f4f5" />
              <circle cx="20" cy="14.2" r="3.3" fill="#34d399" />
              <g clip-path="url(#mf-mic-mesh)">
                <line x1="16.5" y1="14.2" x2="23.5" y2="14.2" stroke="#0d0e14" stroke-width="1.0" />
                <circle cx="18.6" cy="12.6" r="0.45" fill="#0d0e14" fill-opacity="0.65" />
                <circle cx="20.0" cy="12.3" r="0.45" fill="#0d0e14" fill-opacity="0.65" />
                <circle cx="21.4" cy="12.6" r="0.45" fill="#0d0e14" fill-opacity="0.65" />
                <circle cx="19.2" cy="11.4" r="0.4" fill="#0d0e14" fill-opacity="0.65" />
                <circle cx="20.8" cy="11.4" r="0.4" fill="#0d0e14" fill-opacity="0.65" />
                <circle cx="19.0" cy="15.6" r="0.4" fill="#0d0e14" fill-opacity="0.65" />
                <circle cx="20.0" cy="15.8" r="0.4" fill="#0d0e14" fill-opacity="0.65" />
                <circle cx="21.0" cy="15.6" r="0.4" fill="#0d0e14" fill-opacity="0.65" />
              </g>
            </svg>
            <div class="text-base font-extrabold tracking-tight text-white">MikroFun</div>
          </div>

          <label
            data-testid="upload-control"
            class="group flex-1 min-w-[220px] flex items-center gap-2 cursor-pointer rounded-xl focus-within:ring-2 focus-within:ring-violet-400/70"
          >
            <input
              data-testid="song-file-input"
              type="file"
              accept="audio/*,video/*,.mp3,.m4a,.aac,.wav,.flac,.ogg,.opus,.mp4,.m4v,.mov,.webm,.mkv"
              aria-label="Upload a song or music video"
              class="sr-only"
            />
            <span
              data-testid="song-file-name"
              class="flex-1 min-w-0 truncate px-3 py-1.5 rounded-xl bg-zinc-900/90 border border-dashed border-white/20 group-hover:border-violet-400/60 text-xs sm:text-sm text-zinc-400 transition"
            >Choose a song or music video, or drop it here…</span>
            <span
              class="shrink-0 px-3.5 py-1.5 rounded-xl bg-gradient-to-r from-violet-600 to-indigo-600 group-hover:from-violet-500 group-hover:to-indigo-500 text-xs sm:text-sm font-semibold text-white shadow-md shadow-violet-600/25 transition"
            >Upload</span>
          </label>

          <div
            data-testid="live-status-pill"
            role="status"
            aria-live="polite"
            class="inline-flex items-center gap-2 px-3 py-1.5 rounded-full border border-emerald-400/35 bg-zinc-900/90 text-xs font-semibold text-emerald-100 max-w-full min-w-0"
          >
            <svg
              data-testid="live-status-spinner"
              class="hidden w-3.5 h-3.5 animate-spin text-amber-300 shrink-0"
              viewBox="0 0 24 24"
              fill="none"
              aria-hidden="true"
            >
              <circle cx="12" cy="12" r="9" stroke="currentColor" stroke-width="2.5" stroke-opacity="0.25"></circle>
              <path d="M21 12a9 9 0 0 0-9-9" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"></path>
            </svg>
            <span data-testid="live-status-dot" class="w-2 h-2 rounded-full bg-emerald-400 shrink-0"></span>
            <span data-testid="live-status-text" class="truncate tabular-nums">Ready</span>
          </div>

          <div class="flex flex-wrap items-center gap-2 shrink-0">
            <button
              type="button"
              data-testid="open-cache-modal"
              class="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-zinc-900/90 hover:bg-zinc-800 border border-white/10 text-xs font-medium text-zinc-200 transition cursor-pointer"
            >
              <span>Saved</span>
              <span data-testid="cache-count-badge" class="px-1.5 py-0.5 rounded-md bg-violet-500/25 text-violet-200 text-xs font-bold leading-none">0</span>
            </button>

            <div class="relative">
              <button
                type="button"
                data-testid="settings-btn"
                aria-label="Settings"
                aria-expanded="false"
                aria-controls="settings-menu"
                title="Stage & Audio Settings"
                class="w-9 h-9 rounded-xl bg-zinc-900/90 hover:bg-zinc-800 border border-white/12 text-zinc-200 hover:text-white inline-flex items-center justify-center transition cursor-pointer"
              >
                <svg class="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                  <circle cx="12" cy="12" r="3"></circle>
                  <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1 0 2.83 2 2 0 0 1-2.83 0l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-2 2 2 2 0 0 1-2-2v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83 0 2 2 0 0 1 0-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1-2-2 2 2 0 0 1 2-2h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 0-2.83 2 2 0 0 1 2.83 0l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 2-2 2 2 0 0 1 2 2v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 0 2 2 0 0 1 0 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 2 2 2 2 0 0 1-2 2h-.09a1.65 1.65 0 0 0-1.51 1z"></path>
                </svg>
              </button>

              <div
                id="settings-menu"
                data-testid="settings-menu"
                role="dialog"
                aria-label="Stage settings"
                class="hidden absolute right-0 mt-2 z-40 w-[336px] max-w-[calc(100vw-1.5rem)] max-h-[calc(100dvh-9.5rem)] overflow-y-auto overscroll-contain settings-scroll stage-glass-strong rounded-2xl p-3.5 shadow-2xl border border-white/15 space-y-3 text-xs"
              >
                <div class="flex items-center justify-between pb-1.5 border-b border-white/10">
                  <span class="text-sm font-bold text-white tracking-tight">Stage Settings</span>
                  <span class="text-xs text-zinc-400">Esc to close</span>
                </div>

                <!-- Display Section -->
                <div class="space-y-2">
                  <div class="text-xs font-bold uppercase tracking-wider text-zinc-400">Display</div>
                  <div class="flex flex-wrap items-center gap-1.5">
                    <button type="button" data-testid="toggle-melody-btn" aria-pressed="true" title="Show or hide the melody pitch ribbon" class="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border text-xs font-medium bg-violet-500/25 border-violet-400/60 text-violet-100 transition cursor-pointer">Melody Ribbon</button>
                    <button type="button" data-testid="toggle-score-btn" aria-pressed="true" title="Show or hide the live score & accuracy ring" class="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border text-xs font-medium bg-emerald-500/25 border-emerald-400/60 text-emerald-100 transition cursor-pointer">Score & Ring</button>
                    <button type="button" data-testid="toggle-video-bg-btn" aria-pressed="true" title="Show or hide the video and cover art background" class="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border text-xs font-medium bg-sky-500/25 border-sky-400/60 text-sky-100 transition cursor-pointer">Video Background</button>
                    <button type="button" data-testid="romanization-btn" aria-pressed="false" title="Show Romanization beneath Japanese, Korean & non-Latin lyrics" class="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border text-xs font-medium bg-zinc-900/80 border-white/10 text-zinc-300 hover:border-white/25 transition cursor-pointer">Romanization</button>
                  </div>
                  <label class="flex items-center justify-between gap-3 px-2.5 py-1.5 rounded-xl bg-zinc-900/80 border border-white/10 text-zinc-200">
                    <span class="whitespace-nowrap">Video Scrim</span>
                    <div class="flex items-center gap-2 flex-1 max-w-[165px]">
                      <input data-testid="scrim-slider" type="range" min="40" max="100" step="2" value="90" class="studio-slider flex-1" />
                      <span data-testid="scrim-value" class="font-mono tabular-nums text-xs text-zinc-300 w-9 text-right">90%</span>
                    </div>
                  </label>
                </div>

                <!-- Audio Section -->
                <div class="space-y-2 pt-2.5 border-t border-white/10">
                  <div class="text-xs font-bold uppercase tracking-wider text-zinc-400">Audio</div>
                  <div class="flex items-center justify-between gap-2">
                    <span class="text-zinc-300">Monitor Mix</span>
                    <div class="inline-flex rounded-xl bg-zinc-900/90 border border-white/10 p-0.5 text-xs font-medium">
                      <button type="button" data-testid="mode-karaoke-btn" class="px-2.5 py-1 rounded-lg bg-violet-600 text-white transition cursor-pointer">Karaoke</button>
                      <button type="button" data-testid="mode-original-btn" class="px-2.5 py-1 rounded-lg text-zinc-400 hover:text-white transition cursor-pointer">Original</button>
                    </div>
                  </div>
                  <label class="flex items-center justify-between gap-3 px-2.5 py-1.5 rounded-xl bg-zinc-900/80 border border-white/10 text-zinc-200">
                    <span class="whitespace-nowrap">Guide Vocal</span>
                    <div class="flex items-center gap-2 flex-1 max-w-[165px]">
                      <input data-testid="guide-vocal-slider" type="range" min="0" max="35" step="1" value="0" class="studio-slider flex-1" />
                      <span data-testid="guide-vocal-value" class="font-mono tabular-nums text-xs text-violet-300 w-9 text-right">0%</span>
                    </div>
                  </label>
                  <div class="flex items-center justify-between gap-2">
                    <span class="text-zinc-300">Loudspeaker AEC</span>
                    <button type="button" data-testid="speaker-mode-btn" aria-pressed="true" title="Enable echoCancellation when singing over speakers" class="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border text-xs font-medium bg-sky-500/25 border-sky-400/60 text-sky-100 transition cursor-pointer">Speaker Mode · On</button>
                  </div>
                </div>

                <!-- Singing & Sync Section -->
                <div class="space-y-2 pt-2.5 border-t border-white/10">
                  <div class="text-xs font-bold uppercase tracking-wider text-zinc-400">Singing & Sync</div>
                  <div class="flex flex-wrap items-center gap-1.5">
                    <button type="button" data-testid="octave-invariant-btn" aria-pressed="true" title="Score circular pitch class (mod 12)" class="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border text-xs font-medium bg-violet-500/25 border-violet-400/60 text-violet-100 transition cursor-pointer">Octave-Forgiving</button>
                    <button type="button" data-testid="simulate-singing-btn" aria-pressed="false" class="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border text-xs font-medium bg-zinc-900/80 border-white/10 text-zinc-300 hover:border-white/25 transition cursor-pointer">Simulate Singing</button>
                  </div>
                  <div class="px-2.5 py-2 rounded-xl bg-zinc-900/80 border border-white/10 space-y-1.5 text-zinc-200">
                    <div class="flex items-center justify-between gap-2">
                      <span class="font-medium">Mic Sync</span>
                      <div class="inline-flex items-center gap-1.5">
                        <span data-testid="mic-latency-value" class="font-mono tabular-nums text-xs text-zinc-300">0 ms</span>
                        <button
                          type="button"
                          data-testid="mic-latency-reset"
                          class="hidden px-1.5 py-0.5 rounded-md bg-white/10 hover:bg-white/20 text-[11px] font-medium text-zinc-200 transition cursor-pointer"
                        >Reset</button>
                      </div>
                    </div>
                    <div class="flex items-center gap-1.5">
                      <button type="button" data-testid="mic-latency-dec" aria-label="10 ms earlier" class="w-6 h-6 rounded-md bg-zinc-800 hover:bg-zinc-700 text-zinc-200 inline-flex items-center justify-center shrink-0 cursor-pointer">−</button>
                      <input data-testid="mic-latency-slider" type="range" min="-200" max="200" step="10" value="0" aria-label="Mic Sync milliseconds" class="studio-slider flex-1" />
                      <button type="button" data-testid="mic-latency-inc" aria-label="10 ms later" class="w-6 h-6 rounded-md bg-zinc-800 hover:bg-zinc-700 text-zinc-200 inline-flex items-center justify-center shrink-0 cursor-pointer">+</button>
                    </div>
                    <div class="flex justify-between text-[11px] text-zinc-400 px-0.5">
                      <span>← Voice early</span>
                      <span>Voice late (Bluetooth) →</span>
                    </div>
                  </div>
                  <div class="px-2.5 py-2 rounded-xl bg-zinc-900/80 border border-white/10 space-y-1.5 text-zinc-200">
                    <div class="flex items-center justify-between gap-2">
                      <span class="font-medium">Lyric Timing</span>
                      <div class="inline-flex items-center gap-1.5">
                        <span data-testid="lyric-offset-value" class="font-mono tabular-nums text-xs text-zinc-300">0.0 s</span>
                        <button
                          type="button"
                          data-testid="lyric-offset-reset"
                          class="hidden px-1.5 py-0.5 rounded-md bg-white/10 hover:bg-white/20 text-[11px] font-medium text-zinc-200 transition cursor-pointer"
                        >Reset</button>
                      </div>
                    </div>
                    <div class="flex items-center gap-1.5">
                      <button type="button" data-testid="lyric-offset-dec" aria-label="0.1 seconds earlier" class="w-6 h-6 rounded-md bg-zinc-800 hover:bg-zinc-700 text-zinc-200 inline-flex items-center justify-center shrink-0 cursor-pointer">−</button>
                      <input data-testid="lyric-offset-slider" type="range" min="-15000" max="15000" step="100" value="0" aria-label="Lyric Timing seconds" class="studio-slider flex-1" />
                      <button type="button" data-testid="lyric-offset-inc" aria-label="0.1 seconds later" class="w-6 h-6 rounded-md bg-zinc-800 hover:bg-zinc-700 text-zinc-200 inline-flex items-center justify-center shrink-0 cursor-pointer">+</button>
                    </div>
                    <div class="flex justify-between text-[11px] text-zinc-400 px-0.5">
                      <span>← Lyrics earlier</span>
                      <span>Lyrics later →</span>
                    </div>
                  </div>
                  <div class="space-y-1">
                    <label class="flex items-center justify-between gap-3 px-2.5 py-1.5 rounded-xl bg-zinc-900/80 border border-white/10 text-zinc-200">
                      <span class="whitespace-nowrap">Melody Clarity</span>
                      <div class="flex items-center gap-2 flex-1 max-w-[165px]">
                        <input data-testid="melody-clarity-slider" type="range" min="0.40" max="0.85" step="0.05" value="0.55" class="studio-slider flex-1" />
                        <span data-testid="melody-clarity-value" class="font-mono tabular-nums text-xs text-violet-300 w-9 text-right">0.55</span>
                      </div>
                    </label>
                    <p class="px-1 text-xs text-zinc-400 leading-snug">
                      Lower picks up choruses &amp; raspy vocals; higher keeps only clear solo notes.
                    </p>
                  </div>

                  <!-- Collapsible Advanced Section -->
                  <details data-testid="advanced-settings-section" class="pt-1.5 border-t border-white/10">
                    <summary class="text-xs font-bold uppercase tracking-wider text-zinc-400 hover:text-zinc-200 cursor-pointer select-none">Advanced</summary>
                    <div class="mt-2 space-y-2">
                      <div class="flex items-center justify-between gap-2">
                        <span class="text-zinc-200 font-medium">Advanced Audio Separation</span>
                        <button type="button" data-testid="advanced-separation-btn" aria-pressed="false" title="Switch from standard AI (~64 MB) to RoFormer (~166 MB)" class="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border text-xs font-medium bg-zinc-900/80 border-white/10 text-zinc-300 hover:border-white/25 transition cursor-pointer">Off</button>
                      </div>
                      <p data-testid="advanced-separation-warning" class="px-2.5 py-1.5 rounded-lg border border-amber-400/25 bg-amber-500/10 text-xs text-amber-200/90 leading-snug transition-colors">
                        Standard AI (~64 MB, cached once). Turn on for RoFormer (~166 MB) — uses significantly more RAM and takes much longer to download &amp; separate.
                      </p>
                      <div data-testid="custom-model-group" class="hidden space-y-1">
                        <label class="block text-xs text-zinc-400">Custom model URL (optional)</label>
                        <input
                          data-testid="advanced-model-url-input"
                          type="url"
                          placeholder="Optional custom .onnx URL (leave blank for RoFormer)"
                          aria-label="Custom ONNX model URL"
                          class="w-full px-2.5 py-1.5 rounded-lg bg-zinc-950/90 border border-amber-400/40 text-xs text-zinc-100 placeholder:text-zinc-500 focus:outline-none focus:border-amber-300"
                        />
                      </div>

                      <div class="pt-2.5 border-t border-white/10 space-y-2">
                        <div class="flex items-center justify-between gap-2">
                          <span class="text-zinc-200 font-medium">AI Precision Sync</span>
                          <button
                            type="button"
                            data-testid="ai-precision-sync-btn"
                            aria-pressed="false"
                            title="Align pasted lyrics word-by-word to the vocals"
                            class="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border text-xs font-medium bg-zinc-900/80 border-white/10 text-zinc-300 hover:border-white/25 transition cursor-pointer"
                          >Off</button>
                        </div>
                        <p data-testid="ai-precision-sync-warning" class="px-2.5 py-1.5 rounded-lg border border-amber-400/25 bg-amber-500/10 text-xs text-amber-200/90 leading-snug transition-colors">
                          One-time ~303 MB download. Uses extra RAM &amp; time to align pasted lyrics word-by-word to the vocals.
                        </p>
                        <button
                          type="button"
                          data-testid="ai-sync-current-btn"
                          disabled
                          aria-disabled="true"
                          class="hidden w-full px-2.5 py-1.5 rounded-lg border border-emerald-400/40 bg-emerald-500/15 hover:bg-emerald-500/25 text-xs font-semibold text-emerald-100 transition cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed disabled:hover:bg-emerald-500/15"
                        >Re-sync Current Song Now</button>
                      </div>
                    </div>
                  </details>
                  <div class="pt-1.5 border-t border-white/10">
                    <button
                      type="button"
                      data-testid="replay-tutorial-btn"
                      class="w-full flex items-center justify-between px-2.5 py-1.5 rounded-xl bg-zinc-900/80 hover:bg-zinc-800 border border-white/10 hover:border-emerald-400/40 text-xs font-medium text-zinc-200 hover:text-white transition cursor-pointer"
                    >
                      <span>Replay Tutorial</span>
                      <span aria-hidden="true" class="text-emerald-300">✦</span>
                    </button>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </header>
  `;
}

function buildStageMarkup(): string {
  return `
    <main class="relative flex-1 flex flex-col justify-between overflow-hidden min-h-[500px]">
      <div class="absolute inset-0 cinema-ambient-bg"></div>
      <img
        data-testid="ambient-thumbnail"
        alt=""
        class="absolute inset-0 w-full h-full object-cover opacity-0 blur-2xl scale-110 transition-opacity duration-700 pointer-events-none"
      />
      <div
        data-testid="video-backdrop-layer"
        class="video-cover-container absolute inset-0 opacity-0 transition-opacity duration-700 pointer-events-none overflow-hidden"
      >
        <div data-testid="video-backdrop-mount" class="w-full h-full"></div>
      </div>
      <div
        data-testid="stage-scrim"
        class="absolute inset-0 pointer-events-none transition-colors duration-200"
        style="background: ${buildStageScrimBackground(0.9)}; opacity: 1;"
      ></div>
      <div
        data-testid="cinema-ambient-glow"
        class="absolute inset-0 cinema-ambient-glow pointer-events-none"
      ></div>

      <div class="relative z-10 max-w-7xl w-full mx-auto px-3 sm:px-5 py-4 flex-1 flex flex-col justify-between gap-4 min-w-0">
        <!-- Editorial Track Bar + Circular Accuracy Ring & Score HUD -->
        <div class="flex flex-wrap items-start justify-between gap-3 min-w-0">
          <div class="stage-glass rounded-2xl px-4 py-2.5 max-w-full sm:max-w-lg min-w-0">
            <div class="flex items-center gap-2 flex-wrap">
              <span
                data-testid="track-source-badge"
                class="hidden px-2.5 py-0.5 rounded-full text-xs font-bold tracking-wide bg-violet-500/20 text-violet-200 border border-violet-400/35"
              ></span>
              <button
                type="button"
                data-testid="open-lyrics-modal"
                data-action="open-lyrics"
                aria-label="Provide Lyrics"
                class="group inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full border border-white/15 bg-white/8 hover:bg-violet-500/30 hover:border-violet-300/70 text-xs font-semibold text-zinc-200 hover:text-white transition cursor-pointer"
              >
                <span data-testid="track-lyrics-pill-label" class="group-hover:hidden">Lyrics</span>
                <span data-testid="track-lyrics-pill-hover" class="hidden group-hover:inline">Provide Lyrics</span>
              </button>
            </div>
            <h1 data-testid="track-title" class="mt-1 text-base sm:text-lg font-bold text-white leading-tight truncate">
              Ready to Sing
            </h1>
            <div class="flex flex-wrap items-center gap-2 mt-0.5">
              <p data-testid="track-artist" class="text-xs text-zinc-300 truncate">Upload a song above or open Saved</p>
              <button
                type="button"
                data-testid="jump-vocals-btn"
                class="hidden px-2.5 py-0.5 rounded-md bg-violet-500/25 hover:bg-violet-500/40 border border-violet-400/40 text-xs font-semibold text-violet-200 transition cursor-pointer"
              >Skip Intro</button>
            </div>
          </div>

          <div data-testid="score-hud" class="stage-glass rounded-2xl px-3.5 py-2 flex items-center gap-3 max-w-full shrink-0">
            <!-- Circular SVG Accuracy Ring -->
            <div class="relative w-12 h-12 shrink-0 flex items-center justify-center" title="Pitch accuracy">
              <svg class="w-12 h-12 -rotate-90" viewBox="0 0 56 56" aria-label="Pitch accuracy">
                <circle cx="28" cy="28" r="22" fill="none" stroke="rgba(255,255,255,0.12)" stroke-width="4.5"></circle>
                <circle
                  data-testid="score-accuracy-ring"
                  class="accuracy-ring-arc"
                  cx="28"
                  cy="28"
                  r="22"
                  fill="none"
                  stroke="#34d399"
                  stroke-width="4.5"
                  stroke-linecap="round"
                  stroke-dasharray="138.23"
                  stroke-dashoffset="138.23"
                ></circle>
              </svg>
              <span data-testid="score-accuracy-text" class="absolute text-xs font-extrabold tabular-nums text-zinc-200">—</span>
            </div>

            <div class="text-right">
              <div class="text-xs uppercase tracking-wider text-zinc-400 font-semibold leading-none">Score</div>
              <div data-testid="score-total" class="text-xl font-black tabular-nums text-white leading-tight mt-0.5">0</div>
              <div data-testid="score-breakdown" class="text-xs text-zinc-400 tabular-nums leading-none mt-0.5">P 0 · G 0 · OK 0</div>
            </div>
            <div class="h-9 w-px bg-white/10"></div>
            <div class="text-center min-w-[42px]">
              <div class="text-xs uppercase tracking-wider text-zinc-400 font-semibold leading-none">Streak</div>
              <div data-testid="score-streak" class="text-lg font-extrabold tabular-nums text-amber-300 leading-tight mt-0.5">0</div>
            </div>
            <div
              data-testid="score-rank"
              class="w-9 h-9 rounded-xl flex items-center justify-center text-base font-black bg-zinc-800 text-zinc-200 border border-white/15 shrink-0"
            >D</div>
          </div>
        </div>

        <!-- Gentle 1-Tap Mic Prompt shown when a song finishes preparing/loading with Mic Off -->
        <div
          data-testid="mic-ready-prompt"
          class="hidden items-center justify-between flex-wrap gap-3 stage-glass-strong rounded-2xl px-4 py-2.5 border-emerald-400/35 max-w-2xl w-full mx-auto"
        >
          <div class="flex items-center gap-2.5 min-w-0">
            <span class="w-2.5 h-2.5 rounded-full bg-emerald-400 shrink-0"></span>
            <span class="text-xs sm:text-sm font-semibold text-zinc-100">Song ready! Enable your mic for live pitch tracking?</span>
          </div>
          <div class="flex items-center gap-2 shrink-0">
            <button
              type="button"
              data-testid="mic-prompt-enable"
              class="px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-xs font-semibold text-white transition cursor-pointer"
            >Enable Mic</button>
            <button
              type="button"
              data-testid="mic-prompt-dismiss"
              class="px-2.5 py-1.5 rounded-lg bg-zinc-800/90 hover:bg-zinc-700 text-xs font-medium text-zinc-300 transition cursor-pointer"
            >Not now</button>
          </div>
        </div>

        <!-- Non-blocking Ambiguous Lyrics Confirmation Prompt -->
        <div
          data-testid="lyrics-confirm-prompt"
          class="hidden items-center justify-between flex-wrap gap-3 stage-glass-strong rounded-2xl px-4 py-2.5 border-amber-400/40 max-w-2xl w-full mx-auto"
        >
          <div class="flex items-center gap-2.5 min-w-0">
            <span class="w-2.5 h-2.5 rounded-full bg-amber-400 shrink-0"></span>
            <span data-testid="lyrics-confirm-message" class="text-xs sm:text-sm font-semibold text-amber-100">Not sure about these lyrics — pick a match or paste your own?</span>
          </div>
          <div class="flex items-center gap-2 shrink-0">
            <button
              type="button"
              data-testid="lyrics-prompt-choose"
              class="px-3 py-1.5 rounded-lg bg-amber-500 hover:bg-amber-400 text-xs font-semibold text-zinc-950 transition cursor-pointer"
            >Choose Lyrics</button>
            <button
              type="button"
              data-testid="lyrics-prompt-keep"
              class="px-2.5 py-1.5 rounded-lg bg-zinc-800/90 hover:bg-zinc-700 text-xs font-medium text-zinc-300 transition cursor-pointer"
            >Keep Current</button>
          </div>
        </div>

        <!-- 5-Step Import HUD: Model Loading / Lyrics / File / Separation / Sync -->
        <div
          data-testid="import-hud"
          class="hidden stage-glass-strong rounded-2xl px-4 py-3 border-violet-400/35 max-w-4xl w-full mx-auto space-y-2.5 overflow-hidden"
        >
          <div class="flex flex-wrap items-center justify-between gap-2 min-w-0">
            <div class="flex items-center gap-2 flex-1 min-w-0">
              <svg
                data-testid="import-spinner"
                class="hidden w-4 h-4 animate-spin text-amber-300 shrink-0"
                viewBox="0 0 24 24"
                fill="none"
                aria-hidden="true"
              >
                <circle cx="12" cy="12" r="9" stroke="currentColor" stroke-width="2.5" stroke-opacity="0.25"></circle>
                <path d="M21 12a9 9 0 0 0-9-9" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"></path>
              </svg>
              <span data-testid="import-dot" class="w-2.5 h-2.5 rounded-full bg-amber-400 animate-pulse shrink-0"></span>
              <span data-testid="import-message" class="text-xs sm:text-sm font-semibold text-zinc-100 leading-snug break-words min-w-0">Preparing pipeline…</span>
            </div>
          </div>

          <div data-testid="import-steps" class="flex flex-wrap items-center gap-1.5 text-xs">
            <span data-testid="import-step-1" data-step-state="pending" class="px-2.5 py-0.5 rounded-full border border-white/10 bg-white/5 text-zinc-400 font-medium">1. AI Model</span>
            <span class="text-zinc-500" aria-hidden="true">›</span>
            <button
              type="button"
              data-testid="import-step-2"
              data-action="open-lyrics"
              data-step-state="pending"
              aria-label="Provide Lyrics"
              class="group px-2.5 py-0.5 rounded-full border border-white/10 bg-white/5 hover:border-violet-300/80 hover:bg-violet-500/35 hover:text-white text-zinc-400 font-medium transition cursor-pointer"
            >
              <span data-testid="import-step-2-label" class="group-hover:hidden">2. Lyrics</span>
              <span class="hidden group-hover:inline">Provide Lyrics</span>
            </button>
            <span class="text-zinc-500" aria-hidden="true">›</span>
            <span data-testid="import-step-3" data-step-state="pending" class="px-2.5 py-0.5 rounded-full border border-white/10 bg-white/5 text-zinc-400 font-medium">3. Read File</span>
            <span class="text-zinc-500" aria-hidden="true">›</span>
            <span data-testid="import-step-4" data-step-state="pending" class="px-2.5 py-0.5 rounded-full border border-white/10 bg-white/5 text-zinc-400 font-medium">4. Separate</span>
            <span class="text-zinc-500" aria-hidden="true">›</span>
            <span data-testid="import-step-5" data-step-state="pending" class="px-2.5 py-0.5 rounded-full border border-white/10 bg-white/5 text-zinc-400 font-medium">5. Sync</span>
          </div>

          <div class="h-1.5 rounded-full bg-white/10 overflow-hidden">
            <div data-testid="import-progress-fill" class="h-full rounded-full bg-gradient-to-r from-violet-500 to-sky-400 transition-all duration-200" style="width: 5%"></div>
          </div>

          <div class="flex flex-wrap items-center justify-between gap-2 text-xs text-zinc-300">
            <span data-testid="import-stats" class="tabular-nums min-w-0 break-words">Your file stays on this device</span>
            <div class="flex flex-wrap items-center gap-2 shrink-0">
              <button
                type="button"
                data-testid="import-save-btn"
                disabled
                aria-disabled="true"
                title="Available once audio starts processing"
                class="px-2.5 py-1 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold transition cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed disabled:hover:bg-emerald-600"
              >Stop & Sing Now</button>
              <button type="button" data-testid="import-cancel-btn" class="px-2.5 py-1 rounded-lg bg-zinc-800 hover:bg-zinc-700 text-zinc-300 text-xs font-medium transition cursor-pointer">Cancel</button>
            </div>
          </div>
        </div>

        <!-- EDITORIAL HUG FOCAL ZONE: Full-Width Apple Music Sing Lyrics + Compact Horizontal Melody Ribbon Below -->
        <div class="flex-1 flex flex-col justify-between gap-3 w-full min-w-0 py-1">
          <section
            data-testid="lyrics-overlay"
            data-cinema-expanded="false"
            class="flex-1 w-full max-w-5xl flex items-center min-h-[244px] min-w-0"
          ></section>

          <section
            data-testid="melody-panel"
            class="relative w-full min-w-0"
          >
            <span
              data-testid="pitch-cue-badge"
              class="absolute top-1.5 right-4 z-10 pointer-events-none opacity-0 transition-opacity duration-300 inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full border border-white/15 bg-zinc-900/90 text-zinc-300 text-xs font-semibold tabular-nums"
            >Listening</span>
            <div class="melody-horizon-mask w-full overflow-hidden">
              <canvas data-testid="pitch-canvas" class="block w-full h-[108px] sm:h-[118px]"></canvas>
            </div>
          </section>
        </div>
      </div>

      <div
        data-testid="drop-overlay"
        class="hidden fixed inset-3 z-50 pointer-events-none items-center justify-center rounded-3xl border-2 border-dashed border-violet-400/80 bg-zinc-950/80 text-xl font-bold text-white"
      >Drop your song to start</div>

      <div data-testid="toast-container" class="pointer-events-none fixed top-16 left-1/2 -translate-x-1/2 z-50 flex flex-col gap-2 items-center"></div>
    </main>
  `;
}

function buildControlsDockMarkup(): string {
  return `
    <footer class="sticky bottom-0 z-30 border-t border-white/10 bg-zinc-950/92 backdrop-blur-xl">
      <div class="max-w-7xl mx-auto px-3 sm:px-5 py-2.5 flex flex-wrap items-center gap-3 min-w-0">
        <button
          type="button"
          data-testid="play-pause-btn"
          data-play-state="idle"
          class="w-11 h-11 rounded-full bg-white/15 hover:bg-white/25 text-zinc-300 border border-white/15 inline-flex items-center justify-center transition cursor-pointer shrink-0"
          aria-label="Play or pause karaoke"
        >
          <svg class="w-4 h-4 translate-x-[1px]" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
            <path d="M8 5.14v13.72a1 1 0 0 0 1.52.85l11.02-6.86a1 1 0 0 0 0-1.7L9.52 4.29A1 1 0 0 0 8 5.14Z" />
          </svg>
        </button>

        <div class="flex-1 min-w-[160px] flex items-center gap-2.5">
          <span data-testid="current-time" class="text-xs font-mono tabular-nums text-zinc-300 w-10 text-right shrink-0">0:00</span>
          <div class="relative flex-1 flex items-center min-w-0">
            <input data-testid="scrub-slider" type="range" min="0" max="30" step="0.05" value="0" aria-label="Seek timeline" class="studio-slider w-full" />
            <span data-testid="vocal-entry-marker" title="Vocal entry" class="hidden pointer-events-none absolute top-1/2 -translate-y-1/2 w-1.5 h-3 rounded-full bg-emerald-400/90"></span>
          </div>
          <span data-testid="duration-time" class="text-xs font-mono tabular-nums text-zinc-400 w-10 shrink-0">0:00</span>
        </div>

        <button type="button" data-testid="mic-toggle-btn" aria-pressed="false" class="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl border bg-zinc-900/90 border-white/12 text-xs font-semibold text-zinc-200 hover:border-white/25 transition cursor-pointer shrink-0">
          <span data-testid="mic-dot" class="w-2 h-2 rounded-full bg-zinc-500"></span>
          <span data-testid="mic-label">Mic Off</span>
        </button>
      </div>
    </footer>
  `;
}

function buildModalsMarkup(): string {
  return `
    <div data-testid="lyrics-modal" class="hidden fixed inset-0 z-50 items-center justify-center bg-black/75 backdrop-blur-sm p-4">
      <div class="stage-glass-strong rounded-2xl max-w-xl w-full max-h-[88vh] p-5 shadow-2xl flex flex-col gap-3 overflow-y-auto">
        <div class="flex items-center justify-between shrink-0">
          <h2 class="text-base font-bold text-white">Choose or Paste Lyrics</h2>
          <button type="button" data-testid="lyrics-modal-close" class="px-2 py-1 rounded-lg text-zinc-400 hover:text-white hover:bg-white/10 text-xs cursor-pointer">✕</button>
        </div>

        <form data-testid="lyrics-search-form" class="flex flex-wrap items-center gap-2 shrink-0">
          <input data-testid="lyrics-search-title" type="text" placeholder="Song title" aria-label="Song title" class="flex-1 min-w-[130px] px-3 py-2 rounded-xl bg-zinc-950/90 border border-white/15 text-xs sm:text-sm text-zinc-100 placeholder:text-zinc-500 focus:outline-none focus:border-violet-400" />
          <input data-testid="lyrics-search-artist" type="text" placeholder="Artist" aria-label="Artist" class="flex-1 min-w-[130px] px-3 py-2 rounded-xl bg-zinc-950/90 border border-white/15 text-xs sm:text-sm text-zinc-100 placeholder:text-zinc-500 focus:outline-none focus:border-violet-400" />
          <button type="submit" data-testid="lyrics-search-btn" class="px-3.5 py-2 rounded-xl bg-zinc-800 hover:bg-zinc-700 border border-white/10 text-xs font-semibold text-zinc-100 transition cursor-pointer disabled:opacity-50 disabled:cursor-wait">Search Lyrics</button>
          <p data-testid="lyrics-search-status" role="status" class="hidden w-full text-xs text-amber-200"></p>
        </form>

        <div data-testid="lyrics-candidates-section" class="hidden space-y-2 shrink-0">
          <div class="text-xs font-bold uppercase tracking-wider text-zinc-400">Suggested Matches</div>
          <div data-testid="lyrics-candidates-list" class="space-y-2 max-h-56 overflow-y-auto pr-1"></div>
          <div class="flex items-center gap-2 pt-1">
            <div class="h-px flex-1 bg-white/10"></div>
            <span class="text-xs font-semibold text-zinc-400">Or paste lyrics manually</span>
            <div class="h-px flex-1 bg-white/10"></div>
          </div>
        </div>

        <p class="text-xs text-zinc-300 shrink-0">
          Paste timed <code class="text-violet-300">.lrc</code> lyrics — or plain text (e.g. from a YouTube comment) to auto-sync to the vocals.
        </p>
        <textarea data-testid="lyrics-modal-textarea" rows="5" placeholder="[00:01.00] Paste timed .lrc lyrics — or plain text to auto-sync to the vocals…" class="w-full min-h-[120px] p-3 rounded-xl bg-zinc-950/90 border border-white/15 text-xs sm:text-sm text-zinc-100 font-mono leading-relaxed overflow-y-auto resize-none focus:outline-none focus:border-violet-400"></textarea>
        <div class="flex justify-end gap-2 shrink-0">
          <button type="button" data-testid="lyrics-modal-cancel" class="px-3.5 py-2 rounded-xl bg-zinc-800/90 hover:bg-zinc-700 text-xs font-medium text-zinc-300 transition cursor-pointer">Cancel</button>
          <button type="button" data-testid="lyrics-modal-apply" class="px-4 py-2 rounded-xl bg-violet-600 hover:bg-violet-500 text-xs font-semibold text-white transition cursor-pointer">Apply Lyrics</button>
        </div>
      </div>
    </div>

    <div data-testid="cache-modal" class="hidden fixed inset-0 z-50 items-center justify-center bg-black/75 backdrop-blur-sm p-4">
      <div class="stage-glass-strong rounded-2xl max-w-xl w-full p-5 shadow-2xl max-h-[85vh] flex flex-col gap-4">
        <div class="flex items-center justify-between">
          <div>
            <h2 class="text-base font-bold text-white">Saved Songs</h2>
            <p class="text-xs text-zinc-400">Songs saved in your browser for instant replay.</p>
          </div>
          <button type="button" data-testid="cache-modal-close" class="px-2 py-1 rounded-lg text-zinc-400 hover:text-white hover:bg-white/10 text-xs cursor-pointer">✕</button>
        </div>
        <div data-testid="cache-modal-list" class="space-y-2 overflow-y-auto pr-1 max-h-80"></div>
      </div>
    </div>
  `;
}
