/**
 * YouTube title & channel metadata cleanup and diacritic-insensitive string similarity.
 *
 * Handles noisy music-video titles (`(Official Music Video)`, `[4K Remaster]`,
 * `ft./feat.`, `- Topic`, `VEVO`) and folds Turkish/German/European diacritics so
 * ASCII queries like `"Altin Gun - Goca Dunya"` match `"Altın Gün - Goca Dünya"` cleanly.
 */

const BRACKET_NOISE_RE =
  /[\(\[\{【（]\s*(?:official\b[^)\]}】）]*|music\s+video\b[^)\]}】）]*|lyric(?:s)?\s*(?:video)?\b[^)\]}】）]*|audio\b[^)\]}】）]*|visualizer\b[^)\]}】）]*|video\b[^)\]}】）]*|mv\b[^)\]}】）]*|m\/v\b[^)\]}】）]*|hd\b[^)\]}】）]*|hq\b[^)\]}】）]*|4k\b[^)\]}】）]*|8k\b[^)\]}】）]*|60fps\b[^)\]}】）]*|remaster(?:ed)?\b[^)\]}】）]*|explicit\b[^)\]}】）]*|clean\b[^)\]}】）]*|album\s+version\b[^)\]}】）]*|radio\s+edit\b[^)\]}】）]*|full\s+(?:song|audio|hd)\b[^)\]}】）]*|prod\.?\s+by\b[^)\]}】）]*|with\s+lyrics\b[^)\]}】）]*|color\s+coded\b[^)\]}】）]*|\d{4}\s+remaster[^)\]}】）]*)\s*[\)\]\}】）]/gi;

const FEAT_BRACKET_RE =
  /[\(\[\{]\s*(?:feat\.?|ft\.?|featuring|with)\s+([^)\]}]+)\s*[\)\]\}]/gi;

const FEAT_INLINE_RE = /\s+(?:feat\.?|ft\.?|featuring)\s+.+$/i;

const BARE_NOISE_RE =
  /\b(?:official\s+(?:music\s+)?(?:video|audio|lyric\s+video)|lyrics?\s+video|4k\s+remaster)\b/gi;

const PIPE_NOISE_RE =
  /\b(?:official|music\s+video|lyric|audio|4k|hd|remaster|visualizer|vevo)\b/i;

const CHANNEL_SUFFIX_RE =
  /(?:\s*-\s*topic|\s*vevo|\s+official(?:\s+(?:channel|music|artist))?|\s+music)$/i;

/**
 * Fold Latin diacritics and special Turkish/German letters into lowercase ASCII `[a-z0-9 ]`.
 *
 * Edge cases:
 * - Turkish dotted capital `İ` (`U+0130`) lowercases in JS to `"i\u0307"`, and dotless `ı`
 *   (`U+0131`) does not decompose under NFKD, so both are mapped to `"i"` explicitly first.
 * - German `ß` (`U+00DF`) does not decompose under NFKD and is mapped to `"ss"`.
 */
export function foldToAscii(text: string): string {
  const preFolded = text
    .replace(/İ/g, 'i')
    .replace(/I\u0307/g, 'i')
    .replace(/ı/g, 'i')
    .replace(/ß/g, 'ss')
    .toLowerCase();

  const stripped = preFolded.normalize('NFKD').replace(/[\u0300-\u036f]/g, '');
  return stripped.replace(/[^a-z0-9]+/g, ' ').trim();
}

function normalizeEdges(text: string): string {
  return text.replace(/\s+/g, ' ').replace(/^[\s\-_:|]+|[\s\-_:|]+$/g, '');
}

/**
 * Clean a YouTube channel name for use as an artist fallback.
 * Strips `"- Topic"`, `"VEVO"` (including CamelCase `"DaftPunkVEVO"`), `"Official"`, and `"Music"`.
 */
export function cleanChannelName(channelName?: string): { name: string; isTopic: boolean } {
  if (!channelName) {
    return { name: '', isTopic: false };
  }
  const raw = channelName.trim();
  const isTopic = /\s*-\s*topic$/i.test(raw);
  let cleaned = raw.replace(CHANNEL_SUFFIX_RE, '').trim();

  if (/vevo$/i.test(raw) && !/\s+vevo$/i.test(raw)) {
    cleaned = raw.replace(/vevo$/i, '').trim();
  }
  return { name: normalizeEdges(cleaned), isTopic };
}

const COMPOUND_HYPHEN_PREFIXES = new Set([
  'spider',
  'super',
  'anti',
  'self',
  'non',
  'pre',
  'post',
  're',
  'co',
  'ex',
  'sub',
  'semi',
  'multi',
  'auto',
  'counter',
  'inter',
  'over',
  'under',
  'out',
  'well',
  'all',
  'half',
  'high',
  'low',
  'old',
  'new',
  'good',
  'bad',
  'hip',
  'pop',
  'rock',
  'step',
  'back',
  'one',
  'two',
  'three',
  'four',
  'five',
  'six',
  'seven',
  'eight',
  'nine',
  'ten',
  'twenty',
  'thirty',
  'forty',
  'fifty',
  'sixty',
  'seventy',
  'eighty',
  'ninety',
]);

const COMPOUND_HYPHEN_SUFFIXES = new Set([
  'man',
  'men',
  'boy',
  'girl',
  'woman',
  'pop',
  'hop',
  'shirt',
  'ray',
  'in',
  'out',
  'up',
  'off',
  'on',
  'by',
  'to',
  'for',
  'of',
  'at',
]);

function lastAsciiWord(text: string): string {
  const words = foldToAscii(text).split(' ').filter(Boolean);
  return words[words.length - 1] ?? '';
}

function firstAsciiWord(text: string): string {
  const words = foldToAscii(text).split(' ').filter(Boolean);
  return words[0] ?? '';
}

function trySplitUnspacedDash(text: string): { artist: string; title: string } | null {
  // 1. En-dash or em-dash without surrounding spaces (almost never a word hyphen).
  const wideDash = text.split(/\s*[–—]\s*/);
  if (wideDash.length >= 2) {
    const left = (wideDash[0] ?? '').trim();
    const right = wideDash.slice(1).join(' - ').trim();
    if (left.length >= 2 && right.length >= 2) {
      return { artist: left, title: right };
    }
  }

  // 2. Half-spaced ASCII hyphen ("Artist -Title" or "Artist- Title") clearly intends a separator.
  const halfSpaced = /^(.+?)(?:\s+-\s*|\s*-\s+)(.+)$/.exec(text);
  if (halfSpaced && halfSpaced[1] && halfSpaced[2]) {
    const left = halfSpaced[1].trim();
    const right = halfSpaced[2].trim();
    if (left.length >= 2 && right.length >= 2) {
      return { artist: left, title: right };
    }
  }

  // 3. Strictly unspaced single hyphen ("İbrahim Tatlıses-Eşarbını Yan Bağlama", "Tarkan-Şımarık").
  const hyphenParts = text.split('-').map((p) => p.trim());
  if (hyphenParts.length !== 2) {
    return null;
  }
  const left = hyphenParts[0] ?? '';
  const right = hyphenParts[1] ?? '';
  if (left.length < 2 || right.length < 2) {
    return null;
  }

  const leftLast = lastAsciiWord(left);
  const rightFirst = firstAsciiWord(right);
  if (COMPOUND_HYPHEN_PREFIXES.has(leftLast) || COMPOUND_HYPHEN_SUFFIXES.has(rightFirst)) {
    return null;
  }

  const hasSpaceOnEitherSide = /\s/.test(left) || /\s/.test(right);
  if (hasSpaceOnEitherSide) {
    // Require the side adjacent to the hyphen not to look like a 1-2 char prefix (e.g. "K-Pop Song").
    if (left.length < 3 || right.length < 3) {
      return null;
    }
    return { artist: left, title: right };
  }

  // Single-word left & right (e.g. "Tarkan-Şımarık"): require >= 4 chars on both sides to avoid
  // splitting short hyphenated words/terms like "K-Pop", "T-Shirt", "Hip-Hop", "X-Men".
  if (left.length >= 4 && right.length >= 4) {
    return { artist: left, title: right };
  }

  return null;
}

/**
 * Clean a noisy YouTube video title and optional channel name into `{ artist, title }`.
 *
 * Handles:
 * - Bracketed tags: `(Official Music Video)`, `[4K Remaster]`, `(Lyrics)`, `(feat. Guest)`
 * - Pipe-separated suffixes: `Artist - Song | Official Video`
 * - Standard `Artist - Title` (spaced, half-spaced, or unspaced hyphen/en-dash/em-dash),
 *   `Artist: Title`, and `Artist "Song"`
 * - Fallback to cleaned channel name when the title contains only the song name.
 */
export function cleanYouTubeTitle(
  rawTitle: string,
  channelName?: string,
): { artist: string; title: string } {
  let text = rawTitle
    .replace(FEAT_BRACKET_RE, ' ')
    .replace(BRACKET_NOISE_RE, ' ');

  const pipeParts = text
    .split('|')
    .map((part) => part.trim())
    .filter((part) => part.length > 0);

  if (pipeParts.length > 1) {
    const kept = pipeParts.filter((part) => !PIPE_NOISE_RE.test(part));
    const chosen = kept.length > 0 ? kept.slice(0, 2) : pipeParts.slice(0, 1);
    text = chosen.join(' - ');
  }

  text = text.replace(BARE_NOISE_RE, ' ').trim();

  const { name: fallbackArtist } = cleanChannelName(channelName);
  let artist = '';
  let title = '';

  const dashSplit = text.split(/\s+[-–—]\s+/);
  if (dashSplit.length >= 2) {
    artist = dashSplit[0] ?? '';
    title = dashSplit.slice(1).join(' - ');
  } else {
    const colonMatch = /^([^:]{2,40}):\s+(.+)$/.exec(text);
    const quoteMatch = /^(.+?)\s*["“](.+?)["”]\s*$/.exec(text);
    if (quoteMatch && quoteMatch[1] && quoteMatch[2]) {
      artist = quoteMatch[1];
      title = quoteMatch[2];
    } else if (colonMatch && colonMatch[1] && colonMatch[2]) {
      artist = colonMatch[1];
      title = colonMatch[2];
    } else {
      const unspacedDash = trySplitUnspacedDash(text);
      if (unspacedDash) {
        artist = unspacedDash.artist;
        title = unspacedDash.title;
      } else {
        artist = fallbackArtist;
        title = text;
      }
    }
  }

  artist = normalizeEdges(artist.replace(FEAT_INLINE_RE, ''));
  title = normalizeEdges(title.replace(FEAT_INLINE_RE, '')).replace(/^["“'`]+|["”'`]+$/g, '');

  if (!artist && fallbackArtist) {
    artist = fallbackArtist;
  }

  return { artist, title };
}

/** Words that describe an upload rather than name a song. Only dropped once a full search fails. */
const DESCRIPTION_WORDS_RE =
  /(?<![\p{L}\p{N}])(?:official|video|clip|klip|audio|lyrics?|s[öo]zleri|karaoke|visuali[sz]er|live|canl[ıi]|konser|concert|performance|performans|session|version|remaster(?:ed)?|hd|hq|4k|full|eurovision(?:\s+song\s+contest)?|esc|(?:grand|semi)[\s-]*finals?|finals?|winner|(?:19|20)\d{2})(?![\p{L}\p{N}])/giu;
const EMOJI_RE = /[\p{Extended_Pictographic}\p{Regional_Indicator}\u{FE0F}\u{200D}]/gu;
const ANY_BRACKETS_RE = /[([{【（][^)\]}】）]*[)\]}】）]/g;

/**
 * Reduce a title (or artist) to its likely core: the first part that says more than "live", a year,
 * or an event, without brackets or emoji. `"Deli - Türkiye 🇹🇷 - Grand Final - Eurovision 2008"`
 * becomes `"Deli"`. Returns the input when nothing sensible would be left.
 */
export function coreTitle(text: string): string {
  const parts = text
    .replace(EMOJI_RE, ' ')
    .replace(ANY_BRACKETS_RE, ' ')
    .split(/\s+[-–—•·~]+\s+|\s*[|｜:]\s*/)
    .map((part) => normalizeEdges(part.replace(DESCRIPTION_WORDS_RE, ' ')))
    .filter((part) => /[\p{L}\p{N}]/u.test(part));
  return parts[0] ?? text.trim();
}

function normalizeForSimilarity(text: string): string {
  const folded = foldToAscii(text);
  if (folded.length > 0) {
    return folded;
  }
  // Preserve non-Latin scripts (Korean Hangul, Japanese, Arabic, Cyrillic) when ASCII fold is empty.
  return text
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, ' ')
    .trim();
}

function buildBigrams(text: string): Map<string, number> {
  const counts = new Map<string, number>();
  for (let i = 0; i < text.length - 1; i++) {
    const gram = text.slice(i, i + 2);
    counts.set(gram, (counts.get(gram) ?? 0) + 1);
  }
  return counts;
}

/**
 * Compute diacritic-folded Sørensen–Dice bigram similarity in `[0, 1]`.
 *
 * Returns `1.0` for identical folded strings (e.g. `"Goca Dunya"` vs `"Goca Dünya"`,
 * or Korean `"나는 반딧불"` vs `"나는 반딧불"`).
 */
export function stringSimilarity(a: string, b: string): number {
  const na = normalizeForSimilarity(a);
  const nb = normalizeForSimilarity(b);
  if (!na || !nb) {
    return 0;
  }
  if (na === nb) {
    return 1;
  }
  if (na.length < 2 || nb.length < 2) {
    return na.includes(nb) || nb.includes(na) ? 0.8 : 0;
  }

  const gramsA = buildBigrams(na);
  const gramsB = buildBigrams(nb);
  let overlap = 0;
  for (const [gram, countA] of gramsA) {
    const countB = gramsB.get(gram);
    if (countB !== undefined) {
      overlap += Math.min(countA, countB);
    }
  }

  const totalBigrams = na.length - 1 + (nb.length - 1);
  return (2 * overlap) / totalBigrams;
}
