// Pure TypeScript StaticEmbedder + BERT WordPiece tokenizer + Safetensors INT8/F16/F32 loader.
// Matches Tephro's `src/embed.rs` (`ember-v4-q8` 256d INT8 vocab, mean pooling, L2 norm).
// Zero Node.js imports — runs identically on Desktop, iOS, and Android.
import { normalize } from "./text";

export interface QuantizedVocab {
	embQ8: Int8Array;
	rawSc: Float32Array;
	unitSc: Float32Array;
	rows: number;
	dim: number;
}

function isCjkCodePoint(cp: number): boolean {
	return (
		(cp >= 0x4e00 && cp <= 0x9fff) ||
		(cp >= 0x3400 && cp <= 0x4dbf) ||
		(cp >= 0x20000 && cp <= 0x2a6df) ||
		(cp >= 0x2a700 && cp <= 0x2b73f) ||
		(cp >= 0x2b740 && cp <= 0x2b81f) ||
		(cp >= 0x2b820 && cp <= 0x2ceaf) ||
		(cp >= 0xf900 && cp <= 0xfaff) ||
		(cp >= 0x2f800 && cp <= 0x2fa1f)
	);
}

function isBertPunct(ch: string): boolean {
	const cp = ch.codePointAt(0) ?? 0;
	if ((cp >= 33 && cp <= 47) || (cp >= 58 && cp <= 64) || (cp >= 91 && cp <= 96) || (cp >= 123 && cp <= 126)) {
		return true;
	}
	return /\p{P}/u.test(ch);
}

function isWhitespace(ch: string): boolean {
	return /\s/.test(ch);
}

/** Expand OOV camelCase identifiers like `myFunctionName` into words when the whole word is not in vocab. */
function expandOovCamel(s: string, hasWord: (w: string) => boolean): string {
	let hasUpper = false;
	for (let i = 1; i < s.length; i++) {
		const c = s.charCodeAt(i);
		if (c >= 65 && c <= 90) {
			hasUpper = true;
			break;
		}
	}
	if (!hasUpper) return s;
	return s.replace(/[A-Za-z][A-Za-z0-9]+/g, (tok) => {
		const low = tok.toLowerCase();
		if (hasWord(low)) return tok;
		const split = tok.replace(/([a-z0-9])([A-Z])/g, "$1 $2").replace(/([A-Z]+)([A-Z][a-z])/g, "$1 $2");
		return split;
	});
}

function bertPretokenize(norm: string, onWord: (w: string) => void): void {
	let cur = "";
	for (const ch of norm) {
		const cp = ch.codePointAt(0) ?? 0;
		if (isWhitespace(ch)) {
			if (cur) {
				onWord(cur);
				cur = "";
			}
		} else if (isBertPunct(ch) || isCjkCodePoint(cp)) {
			if (cur) {
				onWord(cur);
				cur = "";
			}
			onWord(ch);
		} else {
			cur += ch;
		}
	}
	if (cur) onWord(cur);
}

export class WordPieceTokenizer {
	readonly vocab: Map<string, number>;
	readonly unkId: number | null;
	readonly maxId: number;

	private constructor(vocab: Map<string, number>, unkId: number | null, maxId: number) {
		this.vocab = vocab;
		this.unkId = unkId;
		this.maxId = maxId;
	}

	static fromJson(jsonStr: string): WordPieceTokenizer {
		const parsed = JSON.parse(jsonStr) as {
			model?: { type?: string; continuing_subword_prefix?: string; unk_token?: string; vocab?: Record<string, number> };
		};
		const model = parsed.model;
		if (!model || model.type !== "WordPiece") {
			throw new Error(`Unsupported tokenizer type: ${model?.type ?? "missing"}`);
		}
		if (model.continuing_subword_prefix !== "##") {
			throw new Error(`Unsupported subword prefix: ${model.continuing_subword_prefix ?? "missing"}`);
		}
		const rawVocab = model.vocab;
		if (!rawVocab) throw new Error("Tokenizer vocab missing");
		const vocab = new Map<string, number>();
		let maxId = 0;
		for (const [k, v] of Object.entries(rawVocab)) {
			if (typeof v === "number") {
				vocab.set(k, v);
				if (v > maxId) maxId = v;
			}
		}
		const unkId = typeof model.unk_token === "string" ? (vocab.get(model.unk_token) ?? null) : null;
		return new WordPieceTokenizer(vocab, unkId, maxId);
	}

	has(word: string): boolean {
		return this.vocab.has(word);
	}

	wordpiece(word: string, out: number[]): boolean {
		if (word.length <= 100) {
			const direct = this.vocab.get(word);
			if (direct !== undefined) {
				out.push(direct);
				return true;
			}
		}
		if (word.length > 100) return false;
		const origLen = out.length;
		let start = 0;
		const len = word.length;
		while (start < len) {
			let end = len;
			let found: number | undefined;
			while (start < end) {
				const slice = start === 0 ? word.slice(start, end) : "##" + word.slice(start, end);
				const id = this.vocab.get(slice);
				if (id !== undefined) {
					found = id;
					break;
				}
				end -= 1;
			}
			if (found !== undefined) {
				out.push(found);
				start = end;
			} else {
				out.length = origLen;
				return false;
			}
		}
		return true;
	}

	tokenize(text: string, maxTokens = 512, keepUnk = false): Uint32Array {
		const expanded = expandOovCamel(text, (w) => this.vocab.has(w));
		const norm = normalize(expanded);
		const ids: number[] = [];
		bertPretokenize(norm, (word) => {
			if (ids.length >= maxTokens) return;
			if (!this.wordpiece(word, ids) && keepUnk && this.unkId !== null) {
				ids.push(this.unkId);
			}
		});
		if (ids.length > maxTokens) ids.length = maxTokens;
		return Uint32Array.from(ids);
	}
}

function f16ToF32(h: number): number {
	const sign = (h & 0x8000) !== 0 ? -1 : 1;
	const exp = (h >> 10) & 0x1f;
	const frac = h & 0x3ff;
	if (exp === 0) return sign * Math.pow(2, -14) * (frac / 1024);
	if (exp === 31) return frac === 0 ? sign * Infinity : NaN;
	return sign * Math.pow(2, exp - 15) * (1 + frac / 1024);
}

interface SafetensorEntry {
	dtype: string;
	shape: number[];
	data_offsets: [number, number];
}

/** Parse a safetensors embedding table (`I8` + optional `row_scales`, or `F16`/`F32`) into a compact INT8 QuantizedVocab. */
export function readSafetensorsQ8(bytes: Uint8Array, tensorName = "embeddings"): QuantizedVocab {
	if (bytes.byteLength < 8) throw new Error("Safetensors file too short");
	const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
	const headerLo = dv.getUint32(0, true);
	const headerHi = dv.getUint32(4, true);
	if (headerHi !== 0 || headerLo > bytes.byteLength - 8) {
		throw new Error("Invalid safetensors header length");
	}
	const headerBytes = bytes.subarray(8, 8 + headerLo);
	const headerText = new TextDecoder("utf-8").decode(headerBytes);
	const header = JSON.parse(headerText) as Record<string, SafetensorEntry>;
	const entry = header[tensorName];
	if (!entry) throw new Error(`Tensor "${tensorName}" not found in safetensors`);
	if (!Array.isArray(entry.shape) || entry.shape.length !== 2) {
		throw new Error(`Expected 2-D tensor "${tensorName}", got ${JSON.stringify(entry.shape)}`);
	}
	const [rows, dim] = entry.shape;
	const dataBase = 8 + headerLo;
	const [off0, off1] = entry.data_offsets;
	const rawSc = new Float32Array(rows);
	const unitSc = new Float32Array(rows);
	const embQ8 = new Int8Array(rows * dim);

	if (entry.dtype === "I8") {
		if (off1 - off0 !== rows * dim) throw new Error("I8 tensor byte length mismatch");
		embQ8.set(new Int8Array(bytes.buffer, bytes.byteOffset + dataBase + off0, rows * dim));
		const scEntry = header["row_scales"];
		if (scEntry) {
			const [s0, s1] = scEntry.data_offsets;
			const scDv = new DataView(bytes.buffer, bytes.byteOffset + dataBase + s0, s1 - s0);
			if (scEntry.dtype === "F32") {
				for (let r = 0; r < rows; r++) rawSc[r] = scDv.getFloat32(r * 4, true);
			} else if (scEntry.dtype === "F16") {
				for (let r = 0; r < rows; r++) rawSc[r] = f16ToF32(scDv.getUint16(r * 2, true));
			} else {
				throw new Error(`Unsupported row_scales dtype: ${scEntry.dtype}`);
			}
		} else {
			rawSc.fill(1 / 127);
		}
		for (let r = 0; r < rows; r++) {
			const base = r * dim;
			let sq = 0;
			for (let k = 0; k < dim; k++) {
				const q = embQ8[base + k];
				sq += q * q;
			}
			if (sq > 0) unitSc[r] = 1 / Math.sqrt(sq);
		}
	} else if (entry.dtype === "F32" || entry.dtype === "F16") {
		const bpe = entry.dtype === "F32" ? 4 : 2;
		if (off1 - off0 !== rows * dim * bpe) throw new Error(`${entry.dtype} tensor byte length mismatch`);
		const tDv = new DataView(bytes.buffer, bytes.byteOffset + dataBase + off0, off1 - off0);
		const rowBuf = new Float32Array(dim);
		for (let r = 0; r < rows; r++) {
			let normSq = 0;
			let maxAbs = 0;
			const rowByteOff = r * dim * bpe;
			for (let k = 0; k < dim; k++) {
				const v = bpe === 4 ? tDv.getFloat32(rowByteOff + k * 4, true) : f16ToF32(tDv.getUint16(rowByteOff + k * 2, true));
				rowBuf[k] = v;
				normSq += v * v;
				const a = Math.abs(v);
				if (a > maxAbs) maxAbs = a;
			}
			const norm = Math.sqrt(normSq);
			if (norm > 1e-12 && maxAbs > 1e-12) {
				const inv = 127 / maxAbs;
				const base = r * dim;
				for (let k = 0; k < dim; k++) {
					const q = Math.round(rowBuf[k] * inv);
					embQ8[base + k] = q > 127 ? 127 : q < -127 ? -127 : q;
				}
				rawSc[r] = maxAbs / 127;
				unitSc[r] = maxAbs / (norm * 127);
			}
		}
	} else {
		throw new Error(`Unsupported embedding dtype: ${entry.dtype}`);
	}

	return { embQ8, rawSc, unitSc, rows, dim };
}

export function l2Normalize(v: Float32Array): void {
	let sq = 0;
	for (let i = 0; i < v.length; i++) sq += v[i] * v[i];
	if (sq > 0) {
		const inv = 1 / Math.sqrt(sq);
		for (let i = 0; i < v.length; i++) v[i] *= inv;
	}
}

export function quantizeVec(v: Float32Array): { q8: Int8Array; scale: number } {
	let maxAbs = 0;
	for (let i = 0; i < v.length; i++) {
		const a = Math.abs(v[i]);
		if (a > maxAbs) maxAbs = a;
	}
	const q8 = new Int8Array(v.length);
	if (maxAbs <= 1e-12) return { q8, scale: 0 };
	const inv = 127 / maxAbs;
	for (let i = 0; i < v.length; i++) {
		const q = Math.round(v[i] * inv);
		q8[i] = q > 127 ? 127 : q < -127 ? -127 : q;
	}
	return { q8, scale: maxAbs / 127 };
}

export class StaticEmbedder {
	readonly tok: WordPieceTokenizer;
	readonly vocab: QuantizedVocab;
	readonly dim: number;
	readonly maxTokens = 512;

	private constructor(tok: WordPieceTokenizer, vocab: QuantizedVocab) {
		this.tok = tok;
		this.vocab = vocab;
		this.dim = vocab.dim;
	}

	static fromBytes(safetensorsBytes: Uint8Array, tokenizerJson: string): StaticEmbedder {
		const tok = WordPieceTokenizer.fromJson(tokenizerJson);
		const vocab = readSafetensorsQ8(safetensorsBytes, "embeddings");
		if (tok.maxId >= vocab.rows) {
			throw new Error(`Tokenizer max id ${tok.maxId} exceeds embedding rows ${vocab.rows}`);
		}
		return new StaticEmbedder(tok, vocab);
	}

	tokenize(text: string, maxTokens = this.maxTokens): Uint32Array {
		return this.tok.tokenize(text, maxTokens, false);
	}

	private addRowScaled(id: number, weight: number, dst: Float32Array): void {
		const scale = this.vocab.rawSc[id] * weight;
		if (scale === 0) return;
		const dim = this.dim;
		const base = id * dim;
		const emb = this.vocab.embQ8;
		for (let k = 0; k < dim; k++) {
			dst[k] += emb[base + k] * scale;
		}
	}

	embed(text: string): Float32Array {
		const ids = this.tokenize(text);
		const v = new Float32Array(this.dim);
		if (ids.length === 0) return v;
		for (let i = 0; i < ids.length; i++) {
			this.addRowScaled(ids[i], 1, v);
		}
		l2Normalize(v);
		return v;
	}

	embedIds(ids: Uint32Array): Float32Array {
		const v = new Float32Array(this.dim);
		if (ids.length === 0) return v;
		for (let i = 0; i < ids.length; i++) {
			this.addRowScaled(ids[i], 1, v);
		}
		l2Normalize(v);
		return v;
	}

	embedQueryWeighted(text: string, weightFn: (word: string) => number): Float32Array {
		const expanded = expandOovCamel(text, (w) => this.tok.has(w));
		const norm = normalize(expanded);
		const v = new Float32Array(this.dim);
		const tmp: number[] = [];
		let count = 0;
		bertPretokenize(norm, (word) => {
			if (count >= this.maxTokens) return;
			const wt = weightFn(word);
			if (wt <= 0) return;
			tmp.length = 0;
			this.tok.wordpiece(word, tmp);
			for (let i = 0; i < tmp.length && count < this.maxTokens; i++) {
				this.addRowScaled(tmp[i], wt, v);
				count++;
			}
		});
		if (count === 0) return this.embed(text);
		l2Normalize(v);
		return v;
	}

	/** Per-word unit vectors for fine-grained token MaxSim reranking. */
	queryWordVecs(wordsList: string[], maxWords = 16): Array<{ word: string; vec: Float32Array }> {
		const out: Array<{ word: string; vec: Float32Array }> = [];
		const tmp: number[] = [];
		for (const w of wordsList) {
			if (w.length < 2) continue;
			tmp.length = 0;
			this.tok.wordpiece(w, tmp);
			if (tmp.length === 0) continue;
			const vec = new Float32Array(this.dim);
			for (let i = 0; i < tmp.length; i++) this.addRowScaled(tmp[i], 1, vec);
			l2Normalize(vec);
			let nonZero = false;
			for (let k = 0; k < this.dim; k++) {
				if (vec[k] !== 0) {
					nonZero = true;
					break;
				}
			}
			if (nonZero) {
				out.push({ word: w, vec });
				if (out.length >= maxWords) break;
			}
		}
		return out;
	}

	/** Compute token-level ColBERT MaxSim score between weighted query word vectors and a passage's token IDs. */
	maxSim(qWords: Array<{ weight: number; q8: Int8Array; scale: number }>, docIds: Uint32Array): number {
		const nq = qWords.length;
		if (nq === 0 || docIds.length === 0) return 0;
		const dim = this.dim;
		const emb = this.vocab.embQ8;
		const unitSc = this.vocab.unitSc;
		let totalW = 0;
		let totalSim = 0;
		for (let qi = 0; qi < nq; qi++) {
			const qw = qWords[qi];
			if (qw.weight <= 0 || qw.scale === 0) continue;
			totalW += qw.weight;
			const qVec = qw.q8;
			const qSc = qw.scale;
			let best = 0;
			for (let j = 0; j < docIds.length; j++) {
				const id = docIds[j];
				const rSc = unitSc[id];
				if (rSc === 0) continue;
				const base = id * dim;
				let dot = 0;
				for (let k = 0; k < dim; k++) dot += qVec[k] * emb[base + k];
				const cos = dot * rSc * qSc;
				if (cos > best) best = cos;
			}
			totalSim += qw.weight * (best > 1 ? 1 : best);
		}
		return totalW > 0 ? totalSim / totalW : 0;
	}
}
