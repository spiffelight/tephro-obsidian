// Pure TypeScript text normalization, stemming, Obsidian markdown cleaning, and passage splitting.
// Zero Node.js imports so this runs identically on Desktop, iOS, and Android.

const COMBINING_MARKS = /[\u0300-\u036f]/g;
const CURLY_APOS = /[\u2018\u2019\u02bc]/g;
const WORD_RE = /[\p{L}\p{N}]+(?:'[\p{L}\p{N}]+)*/gu;
const CLITICS = ["'s", "'d", "'m", "'ll", "'ve", "'re"];
const IMAGE_EXTS = new Set(["png", "jpg", "jpeg", "gif", "svg", "webp", "bmp", "avif"]);

export const STOP_WORDS = new Set([
	"a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "could", "did", "do",
	"does", "for", "from", "had", "has", "have", "he", "her", "hers", "him", "his", "how",
	"i", "if", "in", "into", "is", "it", "its", "just", "me", "my", "no", "not", "of",
	"on", "or", "our", "out", "she", "so", "some", "that", "the", "their", "them", "then",
	"there", "these", "they", "this", "to", "too", "up", "us", "was", "we", "were", "what",
	"when", "where", "which", "who", "why", "will", "with", "would", "you", "your",
]);

/** Lowercase, fold diacritics, unify curly apostrophes, and NFKC-normalize. */
export function normalize(s: string): string {
	let ascii = true;
	for (let i = 0; i < s.length; i++) {
		if (s.charCodeAt(i) > 127) {
			ascii = false;
			break;
		}
	}
	if (ascii) return s.toLowerCase();
	return s
		.normalize("NFKD")
		.replace(COMBINING_MARKS, "")
		.replace(CURLY_APOS, "'")
		.toLowerCase()
		.normalize("NFKC");
}

function stripClitic(w: string): string {
	let s = w;
	while (s.startsWith("'")) s = s.slice(1);
	while (s.endsWith("'")) s = s.slice(0, -1);
	for (const suf of CLITICS) {
		if (s.endsWith(suf) && s.length - suf.length >= 2) {
			return s.slice(0, s.length - suf.length);
		}
	}
	return s;
}

/** Normalized word tokens with English possessives/clitics stripped. */
export function words(s: string): string[] {
	const norm = normalize(s);
	const out: string[] = [];
	const matches = norm.match(WORD_RE);
	if (!matches) return out;
	for (const m of matches) {
		const w = stripClitic(m);
		if (w.length > 0) out.push(w);
	}
	return out;
}

/** Lightweight English morphological stemmer matching Tephro's `~stem` recall boost. */
export function stem(w: string): string {
	const len = w.length;
	if (len <= 3) return w;
	// Only stem ASCII alphabetic words.
	for (let i = 0; i < len; i++) {
		const c = w.charCodeAt(i);
		if (c < 97 || c > 122) return w;
	}
	if (len > 5 && w.endsWith("ies")) return w.slice(0, -3) + "y";
	if (len > 5 && w.endsWith("ing")) {
		const base = w.slice(0, -3);
		if (base.length >= 3 && base[base.length - 1] === base[base.length - 2] && !"lsz".includes(base[base.length - 1])) {
			return base.slice(0, -1);
		}
		return base;
	}
	if (len > 5 && w.endsWith("ied")) return w.slice(0, -3) + "y";
	if (len > 4 && w.endsWith("ed")) {
		const base = w.slice(0, -2);
		if (base.length >= 3 && base[base.length - 1] === base[base.length - 2] && !"lsz".includes(base[base.length - 1])) {
			return base.slice(0, -1);
		}
		return base;
	}
	if (len > 5 && w.endsWith("ness")) return w.slice(0, -4);
	if (len > 5 && w.endsWith("ment")) return w.slice(0, -4);
	if (len > 5 && w.endsWith("tion")) return w.slice(0, -3) + "t";
	if (len > 4 && w.endsWith("es") && /(?:sh|ch|x|z|s)es$/.test(w)) return w.slice(0, -2);
	if (len > 4 && w.endsWith("ly")) return w.slice(0, -2);
	if (len > 3 && w.endsWith("s") && !w.endsWith("ss") && !w.endsWith("us") && !w.endsWith("is")) {
		return w.slice(0, -1);
	}
	return w;
}

/** Extract `(term, count)` pairs with optional `~stem` entries. */
export function termCounts(ws: string[], includeStems = true): Map<string, number> {
	const counts = new Map<string, number>();
	for (const w of ws) {
		counts.set(w, (counts.get(w) ?? 0) + 1);
		if (includeStems) {
			const st = stem(w);
			if (st !== w) {
				const key = `~${st}`;
				counts.set(key, (counts.get(key) ?? 0) + 1);
			}
		}
	}
	return counts;
}

export interface ParsedFrontmatter {
	id: string | null;
	tags: string[];
	aliases: string[];
	body: string;
}

/** Parse lightweight YAML frontmatter (`id`, `tags`, `aliases`) and strip it from the body. */
export function parseFrontmatter(raw: string): ParsedFrontmatter {
	const match = raw.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n?/);
	if (!match) return { id: null, tags: [], aliases: [], body: raw };
	const yaml = match[1];
	const body = raw.slice(match[0].length);
	let id: string | null = null;
	const tags: string[] = [];
	const aliases: string[] = [];

	const lines = yaml.split(/\r?\n/);
	let activeList: "tags" | "aliases" | null = null;
	for (const line of lines) {
		const trimmed = line.trim();
		if (!trimmed || trimmed.startsWith("#")) continue;
		if (activeList && /^\s*-\s+/.test(line)) {
			const val = line.replace(/^\s*-\s+/, "").trim().replace(/^["']|["']$/g, "");
			if (val) (activeList === "tags" ? tags : aliases).push(val);
			continue;
		}
		activeList = null;
		const kv = line.match(/^([A-Za-z0-9_-]+)\s*:\s*(.*)$/);
		if (!kv) continue;
		const key = kv[1].toLowerCase();
		const rest = kv[2].trim();
		if (key === "id" && rest) {
			id = rest.replace(/^["']|["']$/g, "").trim() || null;
		} else if (key === "tags" || key === "tag" || key === "aliases" || key === "alias") {
			const target = key.startsWith("tag") ? tags : aliases;
			if (!rest) {
				activeList = key.startsWith("tag") ? "tags" : "aliases";
			} else if (rest.startsWith("[") && rest.endsWith("]")) {
				for (const item of rest.slice(1, -1).split(",")) {
					const clean = item.trim().replace(/^["']|["']$/g, "");
					if (clean) target.push(clean);
				}
			} else {
				const clean = rest.replace(/^["']|["']$/g, "");
				if (clean) target.push(clean);
			}
		}
	}
	return { id, tags, aliases, body };
}

function fileExt(name: string): string | null {
	const base = name.slice(name.lastIndexOf("/") + 1);
	const dot = base.lastIndexOf(".");
	if (dot <= 0) return null;
	const e = base.slice(dot + 1).toLowerCase();
	return e.length > 0 && e.length <= 5 ? e : null;
}

function fileStem(name: string): string {
	const base = name.slice(name.lastIndexOf("/") + 1);
	const dot = base.lastIndexOf(".");
	const s = dot > 0 ? base.slice(0, dot) : base;
	return s.replace(/[-_]/g, " ");
}

export interface CleanedObsidian {
	text: string;
	links: string[];
	embeds: string[];
}

/** Rewrite Obsidian `[[wikilinks]]`, `![[embeds]]`, and `![alt](img)` into searchable plain words. */
export function cleanObsidian(body: string): CleanedObsidian {
	const links: string[] = [];
	const embeds: string[] = [];
	let out = "";
	let pos = 0;

	while (pos < body.length) {
		const start = body.indexOf("[[", pos);
		if (start < 0) {
			out += body.slice(pos);
			break;
		}
		const end = body.indexOf("]]", start + 2);
		if (end < 0) {
			out += body.slice(pos);
			break;
		}
		const embed = start > pos && body.charCodeAt(start - 1) === 33; // '!'
		out += body.slice(pos, embed ? start - 1 : start);
		const inner = body.slice(start + 2, end);
		const pipe = inner.indexOf("|");
		const targetPart = pipe >= 0 ? inner.slice(0, pipe) : inner;
		const shown = pipe >= 0 ? inner.slice(pipe + 1) : null;
		const hash = targetPart.indexOf("#");
		const target = (hash >= 0 ? targetPart.slice(0, hash) : targetPart).trim();
		const heading = hash >= 0 ? targetPart.slice(hash + 1) : null;
		const ext = fileExt(target);
		const isNote = ext === null || ext === "md";

		if (embed && !isNote) {
			const kind = ext !== null && IMAGE_EXTS.has(ext) ? "image" : "attachment";
			out += `(${kind}: ${fileStem(target)})`;
			embeds.push(target);
		} else {
			let label: string;
			if (shown !== null && !embed) label = shown.trim();
			else if (heading !== null && target) label = `${target} ${heading}`;
			else if (heading !== null) label = heading;
			else label = target;
			if (target) links.push(target.endsWith(".md") ? target.slice(0, -3) : target);
			out += embed ? `(embedded note: ${label})` : label;
		}
		pos = end + 2;
	}

	// Markdown images `![alt](path)`
	const src = out;
	out = "";
	pos = 0;
	while (pos < src.length) {
		const start = src.indexOf("![", pos);
		if (start < 0) {
			out += src.slice(pos);
			break;
		}
		const mid = src.indexOf("](", start + 2);
		if (mid < 0) {
			out += src.slice(pos);
			break;
		}
		const end = src.indexOf(")", mid + 2);
		if (end < 0) {
			out += src.slice(pos);
			break;
		}
		const alt = src.slice(start + 2, mid).trim();
		const target = src.slice(mid + 2, end);
		out += src.slice(pos, start);
		out += `(image: ${alt || fileStem(target)})`;
		if (!target.includes("://")) embeds.push(target);
		pos = end + 1;
	}

	return { text: out, links, embeds };
}

/**
 * Split a markdown note into heading-aware passages of ~1,000 chars so long notes still
 * get tight, accurate semantic embeddings and focused search snippets.
 */
export function splitPassages(title: string, cleanBody: string, maxChars = 1000, overlap = 160): string[] {
	const trimmed = cleanBody.trim();
	if (!trimmed) return [title];
	if (trimmed.length <= maxChars) return [`${title}\n${trimmed}`];

	// Group paragraphs under their nearest markdown heading.
	const blocks: { heading: string; text: string }[] = [];
	let currentHeading = "";
	let buf: string[] = [];
	const flush = () => {
		const joined = buf.join("\n").trim();
		if (joined) blocks.push({ heading: currentHeading, text: joined });
		buf = [];
	};

	for (const line of trimmed.split(/\r?\n/)) {
		if (/^#{1,6}\s+/.test(line)) {
			flush();
			currentHeading = line.replace(/^#{1,6}\s+/, "").trim();
			buf.push(line);
		} else {
			buf.push(line);
		}
	}
	flush();

	const passages: string[] = [];
	for (const b of blocks) {
		const prefix = b.heading && b.heading.toLowerCase() !== title.toLowerCase() ? `${title} — ${b.heading}\n` : `${title}\n`;
		if (b.text.length <= maxChars) {
			// Merge tiny adjacent blocks with the previous passage if space allows.
			const candidate = prefix + b.text;
			if (passages.length > 0 && passages[passages.length - 1].length + b.text.length + 2 <= maxChars) {
				passages[passages.length - 1] += `\n\n${b.text}`;
			} else {
				passages.push(candidate);
			}
			continue;
		}
		// Sliding window over long sections at sentence/newline/space boundaries.
		let start = 0;
		const step = Math.max(200, maxChars - overlap);
		while (start < b.text.length) {
			let end = Math.min(b.text.length, start + maxChars);
			if (end < b.text.length) {
				const nl = b.text.lastIndexOf("\n", end);
				const sp = b.text.lastIndexOf(" ", end);
				if (nl > start + maxChars * 0.55) end = nl;
				else if (sp > start + maxChars * 0.55) end = sp;
			}
			const chunk = b.text.slice(start, end).trim();
			if (chunk) passages.push(prefix + chunk);
			if (end >= b.text.length) break;
			start = Math.max(start + 1, end - overlap);
			const nextSpace = b.text.indexOf(" ", start);
			if (nextSpace > start && nextSpace - start < 32) start = nextSpace + 1;
			if (passages.length >= 24) break;
		}
		if (passages.length >= 24) break;
	}
	return passages.length > 0 ? passages : [title];
}
