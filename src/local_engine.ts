// Pure TypeScript Standalone Tephro retrieval engine (zero Node.js dependencies).
// Runs directly inside Obsidian on Windows, macOS, Linux, iOS, and Android:
//   - BM25 with exact + morphological `~stem` recall (works immediately, even offline!)
//   - INT8 quantized `ember-v4-q8` 256d static embeddings
//   - Token-level MaxSim + `EmberCross` v2 (104 KB) shortlist reranking
//   - Calibrated softmax decision layer (`confident` / `ambiguous` / `none`)
//   - Incremental binary cache (`.tephro/obsidian-index.bin`) so reloads are instant
import type { Recall, RecallItem, RecallOpts } from "./client";
import { StaticEmbedder, quantizeVec } from "./embedder";
import { EmberCross } from "./ember_cross";
import { fallbackId } from "./ids";
import type { VaultBinaryStore } from "./model_store";
import { STOP_WORDS, cleanObsidian, parseFrontmatter, splitPassages, termCounts, words } from "./text";

const INDEX_MAGIC = 0x54504f32; // "TPO2"
const INDEX_CACHE_PATH = ".tephro/obsidian-index.bin";
const BM25_K1 = 1.2;
const BM25_B = 0.75;
const STEM_WEIGHT = 0.78;
const DIM = 256;

export interface VaultNoteInput {
	path: string;
	basename: string;
	mtime: number;
	read: () => Promise<string>;
}

interface IndexedPassage {
	noteIdx: number;
	text: string;
	q8: Int8Array | null; // 256 bytes when semantic model is loaded
	scale: number;
	tokIds: Uint32Array | null; // capped at 256 tokens for MaxSim & EmberCross
	terms: Map<string, number>;
	docLen: number;
}

interface IndexedNote {
	id: string;
	path: string;
	title: string;
	mtime: number;
	links: string[];
	embeds: string[];
	passageIndices: number[];
}

interface CachedNote {
	id: string;
	path: string;
	title: string;
	mtime: number;
	passages: Array<{ text: string; q8: Int8Array; scale: number; tokIds: Uint32Array }>;
}

function yieldFrame(): Promise<void> {
	return new Promise((resolve) => {
		if (typeof window !== "undefined" && typeof window.setTimeout === "function") {
			window.setTimeout(resolve, 0);
		} else {
			setTimeout(resolve, 0);
		}
	});
}

function perfNowMs(): number {
	return typeof performance !== "undefined" ? performance.now() : Date.now();
}

export class LocalTephroEngine {
	private embedder: StaticEmbedder | null = null;
	private cross: EmberCross | null = null;

	private notes: Array<IndexedNote | null> = [];
	private pathToNote = new Map<string, number>();
	private passages: Array<IndexedPassage | null> = [];
	private postings = new Map<string, Map<number, number>>(); // term -> (passageIdx -> tf)
	private totalDocLen = 0;
	private livePassages = 0;
	private liveNotes = 0;
	private dirtyCache = false;
	private saveTimer: ReturnType<typeof setTimeout> | null = null;

	setModels(embedder: StaticEmbedder, cross: EmberCross | null): void {
		this.embedder = embedder;
		this.cross = cross;
	}

	get hasSemanticModel(): boolean {
		return this.embedder !== null;
	}

	get noteCount(): number {
		return this.liveNotes;
	}

	get passageCount(): number {
		return this.livePassages;
	}

	clear(): void {
		this.notes = [];
		this.pathToNote.clear();
		this.passages = [];
		this.postings.clear();
		this.totalDocLen = 0;
		this.livePassages = 0;
		this.liveNotes = 0;
	}

	private removeNoteAt(noteIdx: number): void {
		const existing = this.notes[noteIdx];
		if (!existing) return;
		this.pathToNote.delete(existing.path);
		for (const pIdx of existing.passageIndices) {
			const p = this.passages[pIdx];
			if (!p) continue;
			this.totalDocLen -= p.docLen;
			this.livePassages--;
			for (const term of p.terms.keys()) {
				const post = this.postings.get(term);
				if (post) {
					post.delete(pIdx);
					if (post.size === 0) this.postings.delete(term);
				}
			}
			this.passages[pIdx] = null;
		}
		this.notes[noteIdx] = null;
		this.liveNotes--;
	}

	removePath(relPath: string): void {
		const idx = this.pathToNote.get(relPath);
		if (idx !== undefined) {
			this.removeNoteAt(idx);
			this.dirtyCache = true;
		}
	}

	/** Index or re-index one note directly from its raw markdown text. */
	upsertRaw(relPath: string, basename: string, mtime: number, raw: string): void {
		const prevIdx = this.pathToNote.get(relPath);
		if (prevIdx !== undefined) this.removeNoteAt(prevIdx);

		const fm = parseFrontmatter(raw);
		const id = fm.id ?? fallbackId(relPath);
		const cleaned = cleanObsidian(fm.body);
		const extraMeta = [...fm.tags, ...fm.aliases].join(" ");
		const bodyForChunks = extraMeta ? `${cleaned.text}\n${extraMeta}` : cleaned.text;
		const chunks = splitPassages(basename, bodyForChunks);

		const noteIdx = this.notes.length;
		const passageIndices: number[] = [];

		for (const chunkText of chunks) {
			const ws = words(chunkText);
			const terms = termCounts(ws, true);
			const docLen = Math.max(1, ws.length);
			let q8: Int8Array | null = null;
			let scale = 0;
			let tokIds: Uint32Array | null = null;
			if (this.embedder) {
				const fullIds = this.embedder.tokenize(chunkText, 512);
				const vec = this.embedder.embedIds(fullIds);
				const q = quantizeVec(vec);
				q8 = q.q8;
				scale = q.scale;
				tokIds = fullIds.length > 256 ? fullIds.slice(0, 256) : fullIds;
			}

			const pIdx = this.passages.length;
			this.passages.push({ noteIdx, text: chunkText, q8, scale, tokIds, terms, docLen });
			passageIndices.push(pIdx);
			this.totalDocLen += docLen;
			this.livePassages++;

			for (const [term, tf] of terms) {
				let post = this.postings.get(term);
				if (!post) {
					post = new Map<number, number>();
					this.postings.set(term, post);
				}
				post.set(pIdx, tf);
			}
		}

		this.notes.push({
			id,
			path: relPath,
			title: basename,
			mtime,
			links: cleaned.links,
			embeds: cleaned.embeds,
			passageIndices,
		});
		this.pathToNote.set(relPath, noteIdx);
		this.liveNotes++;
		this.dirtyCache = true;
	}

	private insertCachedNote(cached: CachedNote): void {
		const noteIdx = this.notes.length;
		const passageIndices: number[] = [];
		for (const cp of cached.passages) {
			const ws = words(cp.text);
			const terms = termCounts(ws, true);
			const docLen = Math.max(1, ws.length);
			const pIdx = this.passages.length;
			this.passages.push({
				noteIdx,
				text: cp.text,
				q8: cp.q8,
				scale: cp.scale,
				tokIds: cp.tokIds,
				terms,
				docLen,
			});
			passageIndices.push(pIdx);
			this.totalDocLen += docLen;
			this.livePassages++;

			for (const [term, tf] of terms) {
				let post = this.postings.get(term);
				if (!post) {
					post = new Map<number, number>();
					this.postings.set(term, post);
				}
				post.set(pIdx, tf);
			}
		}
		this.notes.push({
			id: cached.id,
			path: cached.path,
			title: cached.title,
			mtime: cached.mtime,
			links: [],
			embeds: [],
			passageIndices,
		});
		this.pathToNote.set(cached.path, noteIdx);
		this.liveNotes++;
	}

	/**
	 * Sync the index with all vault markdown files. Reuses unchanged vectors from the binary
	 * cache so subsequent Obsidian startups take milliseconds; yields periodically to keep UI smooth.
	 */
	async syncVault(
		files: VaultNoteInput[],
		store?: VaultBinaryStore,
		onProgress?: (done: number, total: number) => void,
		forceRebuild = false,
	): Promise<void> {
		const cachedByPath = new Map<string, CachedNote>();
		if (!forceRebuild && store && this.embedder) {
			const loaded = await this.loadCache(store);
			for (const c of loaded) cachedByPath.set(c.path, c);
		}
		this.clear();

		const total = files.length;
		let reindexed = 0;
		for (let i = 0; i < total; i++) {
			const f = files[i];
			const cached = cachedByPath.get(f.path);
			if (cached && cached.mtime === f.mtime && this.embedder) {
				this.insertCachedNote(cached);
			} else {
				try {
					const raw = await f.read();
					this.upsertRaw(f.path, f.basename, f.mtime, raw);
					reindexed++;
				} catch {
					// Skip unreadable file without breaking the rest of the vault.
				}
			}
			if (i % 25 === 24 || i + 1 === total) {
				onProgress?.(i + 1, total);
				if (reindexed > 0) await yieldFrame();
			}
		}

		if (store && this.embedder && (reindexed > 0 || cachedByPath.size !== total || forceRebuild)) {
			await this.saveCache(store);
		}
	}

	scheduleCacheSave(store: VaultBinaryStore, delayMs = 2500): void {
		if (!this.embedder || !this.dirtyCache) return;
		if (this.saveTimer) clearTimeout(this.saveTimer);
		this.saveTimer = setTimeout(() => {
			this.saveTimer = null;
			void this.saveCache(store);
		}, delayMs);
	}

	cancelPendingSave(): void {
		if (this.saveTimer) {
			clearTimeout(this.saveTimer);
			this.saveTimer = null;
		}
	}

	async saveCache(store: VaultBinaryStore): Promise<void> {
		if (!this.embedder) return;
		const live: IndexedNote[] = [];
		for (const n of this.notes) {
			if (n) live.push(n);
		}
		const enc = new TextEncoder();
		const chunks: Uint8Array[] = [];
		let totalBytes = 8; // magic + noteCount

		const hdr = new ArrayBuffer(8);
		const hdrDv = new DataView(hdr);
		hdrDv.setUint32(0, INDEX_MAGIC, true);
		hdrDv.setUint32(4, live.length, true);
		chunks.push(new Uint8Array(hdr));

		for (const n of live) {
			const idB = enc.encode(n.id);
			const pathB = enc.encode(n.path);
			const titleB = enc.encode(n.title);
			const validPassages = n.passageIndices
				.map((idx) => this.passages[idx])
				.filter((p): p is IndexedPassage => p !== null && p.q8 !== null && p.tokIds !== null);

			const metaLen = 4 + idB.length + 4 + pathB.length + 4 + titleB.length + 8 + 4;
			const meta = new Uint8Array(metaLen);
			const mdv = new DataView(meta.buffer);
			let off = 0;
			mdv.setUint32(off, idB.length, true); off += 4;
			meta.set(idB, off); off += idB.length;
			mdv.setUint32(off, pathB.length, true); off += 4;
			meta.set(pathB, off); off += pathB.length;
			mdv.setUint32(off, titleB.length, true); off += 4;
			meta.set(titleB, off); off += titleB.length;
			mdv.setFloat64(off, n.mtime, true); off += 8;
			mdv.setUint32(off, validPassages.length, true);
			chunks.push(meta);
			totalBytes += meta.byteLength;

			for (const p of validPassages) {
				const textB = enc.encode(p.text);
				const tokCount = p.tokIds!.length;
				const pLen = 4 + textB.length + 4 + DIM + 4 + tokCount * 4;
				const pb = new Uint8Array(pLen);
				const pdv = new DataView(pb.buffer);
				let po = 0;
				pdv.setUint32(po, textB.length, true); po += 4;
				pb.set(textB, po); po += textB.length;
				pdv.setFloat32(po, p.scale, true); po += 4;
				pb.set(new Uint8Array(p.q8!.buffer, p.q8!.byteOffset, DIM), po); po += DIM;
				pdv.setUint32(po, tokCount, true); po += 4;
				for (let k = 0; k < tokCount; k++) {
					pdv.setUint32(po + k * 4, p.tokIds![k], true);
				}
				chunks.push(pb);
				totalBytes += pb.byteLength;
			}
		}

		const out = new Uint8Array(totalBytes);
		let cursor = 0;
		for (const c of chunks) {
			out.set(c, cursor);
			cursor += c.byteLength;
		}
		try {
			await store.mkdir(".tephro");
			await store.writeBinary(INDEX_CACHE_PATH, out.buffer);
			this.dirtyCache = false;
		} catch {
			// Non-fatal: search still works from memory.
		}
	}

	private async loadCache(store: VaultBinaryStore): Promise<CachedNote[]> {
		try {
			if (!(await store.exists(INDEX_CACHE_PATH))) return [];
			const ab = await store.readBinary(INDEX_CACHE_PATH);
			const bytes = new Uint8Array(ab);
			if (bytes.byteLength < 8) return [];
			const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
			if (dv.getUint32(0, true) !== INDEX_MAGIC) return [];
			const noteCount = dv.getUint32(4, true);
			const dec = new TextDecoder("utf-8");
			const out: CachedNote[] = [];
			let off = 8;

			const readStr = (): string => {
				const len = dv.getUint32(off, true);
				off += 4;
				const s = dec.decode(bytes.subarray(off, off + len));
				off += len;
				return s;
			};

			for (let i = 0; i < noteCount; i++) {
				const id = readStr();
				const path = readStr();
				const title = readStr();
				const mtime = dv.getFloat64(off, true); off += 8;
				const pCount = dv.getUint32(off, true); off += 4;
				const passages: CachedNote["passages"] = [];
				for (let j = 0; j < pCount; j++) {
					const text = readStr();
					const scale = dv.getFloat32(off, true); off += 4;
					const q8 = new Int8Array(DIM);
					q8.set(new Int8Array(bytes.buffer, bytes.byteOffset + off, DIM));
					off += DIM;
					const tokCount = dv.getUint32(off, true); off += 4;
					const tokIds = new Uint32Array(tokCount);
					for (let k = 0; k < tokCount; k++) {
						tokIds[k] = dv.getUint32(off + k * 4, true);
					}
					off += tokCount * 4;
					passages.push({ text, q8, scale, tokIds });
				}
				out.push({ id, path, title, mtime, passages });
			}
			return out;
		} catch {
			return [];
		}
	}

	private idf(term: string): number {
		const n = this.livePassages;
		if (n === 0) return 0;
		const post = this.postings.get(term);
		const df = post ? post.size : 0;
		if (df === 0) return 0;
		return Math.log((n - df + 0.5) / (df + 0.5) + 1);
	}

	/** Hybrid recall matching `TephroClient.recall` shape: BM25 + INT8 dense + MaxSim + EmberCross v2. */
	recall(query: string, opts: RecallOpts = {}): Recall {
		const t0 = perfNowMs();
		const k = Math.max(1, opts.k ?? 10);
		const excluded = new Set(opts.exclude ?? []);
		const qTrim = query.trim();

		if (!qTrim || this.livePassages === 0) {
			return { status: "none", turn_id: "local", items: [], none_p: 1, margin: 0, timing_us: 0 };
		}

		// 1) BM25 scoring across passages (exact + morphological `~stem`)
		const qWords = words(qTrim);
		const qTerms = termCounts(qWords, true);
		const avgdl = this.totalDocLen / Math.max(1, this.livePassages);
		const bm25Scores = new Map<number, number>();

		for (const [term, qtf] of qTerms) {
			const post = this.postings.get(term);
			if (!post) continue;
			const isStem = term.startsWith("~");
			const idf = this.idf(term);
			if (idf <= 0) continue;
			const weight = (isStem ? STEM_WEIGHT : 1.0) * (1 + Math.log(qtf));
			for (const [pIdx, tf] of post) {
				const p = this.passages[pIdx];
				if (!p) continue;
				const note = this.notes[p.noteIdx];
				if (!note || excluded.has(note.id)) continue;
				const num = tf * (BM25_K1 + 1);
				const den = tf + BM25_K1 * (1 - BM25_B + BM25_B * (p.docLen / avgdl));
				bm25Scores.set(pIdx, (bm25Scores.get(pIdx) ?? 0) + weight * idf * (num / den));
			}
		}

		// Top BM25 passages
		const bm25Ranked = Array.from(bm25Scores.entries()).sort((a, b) => b[1] - a[1]);
		const topBm25 = bm25Ranked.slice(0, 80);

		// 2) Dense INT8 semantic search (when model is loaded)
		const denseScores = new Map<number, number>();
		const denseRanked: Array<[number, number]> = [];
		let qVec: Float32Array | null = null;
		let qIds: Uint32Array | null = null;

		if (this.embedder) {
			const maxIdf = Math.max(1e-6, Math.log(this.livePassages + 1));
			qVec = this.embedder.embedQueryWeighted(qTrim, (w) => {
				if (STOP_WORDS.has(w)) return 0.15;
				const post = this.postings.get(w);
				if (!post) return 1.0;
				const df = post.size;
				return 0.35 + 0.65 * Math.min(1, Math.log((this.livePassages + 1) / (df + 1)) / maxIdf);
			});
			qIds = this.embedder.tokenize(qTrim, 64);
			const qq = quantizeVec(qVec);
			const qq8 = qq.q8;
			const qSc = qq.scale;

			if (qSc > 0) {
				for (let pIdx = 0; pIdx < this.passages.length; pIdx++) {
					const p = this.passages[pIdx];
					if (!p || !p.q8 || p.scale === 0) continue;
					const note = this.notes[p.noteIdx];
					if (!note || excluded.has(note.id)) continue;
					const pq = p.q8;
					let dot = 0;
					for (let d = 0; d < DIM; d++) dot += qq8[d] * pq[d];
					const cos = dot * qSc * p.scale;
					denseScores.set(pIdx, cos);
					denseRanked.push([pIdx, cos]);
				}
				denseRanked.sort((a, b) => b[1] - a[1]);
			}
		}

		// 3) Candidate fusion per note (keep best passage per note)
		const vecRank = new Map<number, number>();
		const topDense = denseRanked.slice(0, 96);
		for (let i = 0; i < topDense.length; i++) vecRank.set(topDense[i][0], i);

		const bmRank = new Map<number, number>();
		for (let i = 0; i < topBm25.length; i++) bmRank.set(topBm25[i][0], i);

		const candPassages = new Set<number>();
		for (const [pIdx] of topDense) candPassages.add(pIdx);
		for (const [pIdx] of topBm25) candPassages.add(pIdx);

		if (candPassages.size === 0) {
			return {
				status: "none",
				turn_id: "local",
				items: [],
				none_p: 1,
				margin: 0,
				timing_us: Math.round((perfNowMs() - t0) * 1000),
			};
		}

		// Aggregate to best passage per note
		const bestByNote = new Map<number, { pIdx: number; cos: number; bm25: number; vRank: number; bRank: number; preScore: number }>();
		const maxBm25 = topBm25.length > 0 ? Math.max(topBm25[0][1], 1e-6) : 1;

		for (const pIdx of candPassages) {
			const p = this.passages[pIdx];
			if (!p) continue;
			const cos = denseScores.get(pIdx) ?? 0;
			const bm = bm25Scores.get(pIdx) ?? 0;
			const vr = vecRank.get(pIdx);
			const br = bmRank.get(pIdx);
			const rrf = (vr !== undefined ? 1 / (vr + 24) : 0) + (br !== undefined ? 1 / (br + 24) : 0);
			const preScore = cos * 2.2 + (bm / maxBm25) * 1.6 + rrf * 10;
			const cur = bestByNote.get(p.noteIdx);
			if (!cur || preScore > cur.preScore) {
				bestByNote.set(p.noteIdx, {
					pIdx,
					cos,
					bm25: bm,
					vRank: vr ?? 999,
					bRank: br ?? 999,
					preScore,
				});
			}
		}

		const shortlist = Array.from(bestByNote.entries())
			.sort((a, b) => b[1].preScore - a[1].preScore)
			.slice(0, 36);

		// 4) Compute mean/std of cosine over shortlist for cosine_z
		let cosSum = 0;
		for (const [, c] of shortlist) cosSum += c.cos;
		const cosMean = cosSum / shortlist.length;
		let cosVar = 0;
		for (const [, c] of shortlist) {
			const d = c.cos - cosMean;
			cosVar += d * d;
		}
		const cosStd = Math.max(0.05, Math.sqrt(cosVar / shortlist.length));

		// 5) Token MaxSim + EmberCross v2 reranking over shortlist
		const maxSimScores = new Float32Array(shortlist.length);
		const crossScores = new Float32Array(shortlist.length);
		let hasCross = false;

		if (this.embedder) {
			const contentWords = qWords.filter((w) => w.length >= 2 && !STOP_WORDS.has(w));
			const wordVecs = this.embedder.queryWordVecs(contentWords.length > 0 ? contentWords : qWords, 12);
			const qWordQuant = wordVecs.map((wv) => {
				const q = quantizeVec(wv.vec);
				const idf = Math.max(0.25, this.idf(wv.word) || 1.0);
				return { weight: idf, q8: q.q8, scale: q.scale };
			});
			for (let i = 0; i < shortlist.length; i++) {
				const p = this.passages[shortlist[i][1].pIdx];
				if (p?.tokIds) maxSimScores[i] = this.embedder.maxSim(qWordQuant, p.tokIds);
			}

			if (this.cross && qIds && qIds.length > 0) {
				hasCross = true;
				const qs = this.cross.prepareQuery(qIds);
				for (let i = 0; i < shortlist.length; i++) {
					const p = this.passages[shortlist[i][1].pIdx];
					if (p?.tokIds && p.tokIds.length > 0) {
						crossScores[i] = this.cross.scoreWindowedPrepared(qs, p.tokIds, 3);
					}
				}
			}
		}

		// Z-normalize cross scores across the shortlist so they blend cleanly with linear features
		let crossMean = 0;
		let crossStd = 1;
		if (hasCross && shortlist.length > 1) {
			for (let i = 0; i < shortlist.length; i++) crossMean += crossScores[i];
			crossMean /= shortlist.length;
			let cv = 0;
			for (let i = 0; i < shortlist.length; i++) {
				const d = crossScores[i] - crossMean;
				cv += d * d;
			}
			crossStd = Math.max(0.08, Math.sqrt(cv / shortlist.length));
		}

		// 6) Final linear score + NONE option softmax (calibrated to Tephro's decision layer)
		const logits = new Float32Array(shortlist.length);
		let bestCosZ = -Infinity;
		let bestBm25 = 0;
		let bestCos = 0;

		for (let i = 0; i < shortlist.length; i++) {
			const c = shortlist[i][1];
			const cosZ = (c.cos - cosMean) / cosStd;
			const bmNorm = c.bm25 / maxBm25;
			const vecInv = c.vRank < 999 ? 1 / (c.vRank + 1) : 0;
			const bmInv = c.bRank < 999 ? 1 / (c.bRank + 1) : 0;
			const crossZ = hasCross ? (crossScores[i] - crossMean) / crossStd : 0;

			let score: number;
			if (this.embedder) {
				score =
					3.2 * c.cos +
					0.9 * cosZ +
					2.1 * bmNorm +
					0.8 * vecInv +
					0.6 * bmInv +
					1.8 * maxSimScores[i] +
					(hasCross ? 1.35 * crossZ : 0);
			} else {
				// Keyword-only fallback when offline before model download
				score = 3.8 * bmNorm + 1.2 * bmInv + 0.3 * Math.log1p(c.bm25);
			}
			logits[i] = score;
			if (cosZ > bestCosZ) bestCosZ = cosZ;
			if (c.bm25 > bestBm25) bestBm25 = c.bm25;
			if (c.cos > bestCos) bestCos = c.cos;
		}

		const noneLogit = this.embedder
			? 3.1 - 0.65 * Math.max(0, bestCosZ) - 0.55 * Math.log1p(bestBm25) - 2.4 * Math.max(0, bestCos)
			: 2.2 - 0.85 * Math.log1p(bestBm25);

		let maxLogit = noneLogit;
		for (let i = 0; i < logits.length; i++) {
			if (logits[i] > maxLogit) maxLogit = logits[i];
		}
		const exps = new Float32Array(logits.length);
		let expSum = Math.exp(noneLogit - maxLogit);
		for (let i = 0; i < logits.length; i++) {
			const e = Math.exp(logits[i] - maxLogit);
			exps[i] = e;
			expSum += e;
		}
		const noneP = Math.exp(noneLogit - maxLogit) / expSum;

		const ranked = shortlist.map(([noteIdx, c], i) => ({
			noteIdx,
			c,
			p: exps[i] / expSum,
			ms: maxSimScores[i],
			cross: crossScores[i],
		}));
		ranked.sort((a, b) => b.p - a.p);

		const top = ranked.slice(0, k);
		const items: RecallItem[] = top.map((r) => {
			const note = this.notes[r.noteIdx]!;
			const passage = this.passages[r.c.pIdx]!;
			const why: string[] = [];
			if (r.c.cos > 0.35) why.push("semantic");
			if (r.c.bm25 > 0) why.push("keyword");
			if (hasCross && r.cross > crossMean) why.push("reranked");
			return {
				id: note.id,
				title: note.title,
				text: passage.text,
				p: r.p,
				why,
				note_type: "note",
			};
		});

		const p0 = items[0]?.p ?? 0;
		const p1 = items[1]?.p ?? 0;
		const top5Mass = items.slice(0, 5).reduce((acc, it) => acc + it.p, 0);
		const status: Recall["status"] =
			p0 >= 0.55 ? "confident" : top5Mass >= 0.45 && noneP < 0.65 ? "ambiguous" : "none";

		return {
			status,
			turn_id: "local",
			items,
			none_p: noneP,
			margin: p0 - p1,
			timing_us: Math.round((perfNowMs() - t0) * 1000),
		};
	}
}
