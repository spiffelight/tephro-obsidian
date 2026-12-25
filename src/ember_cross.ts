// Pure TypeScript port of Tephro's `EmberCross` (`EMBX0001` / `EMBX0002`, 104 KB reranker).
// Matches `src/ember_cross.rs` feature-for-feature, with lazy per-token 64-dim projection so
// startup takes <1 ms even on mobile devices. Zero Node.js imports.
import { QuantizedVocab } from "./embedder";

const D_IN = 256;
const D_HID = 64;
const MAX_Q = 32;
const MAX_D = 128;
const SPAN_W = 12;

function silu(x: number): number {
	return x / (1 + Math.exp(-x));
}

function sigmoid(x: number): number {
	return 1 / (1 + Math.exp(-x));
}

function clamp(x: number, lo: number, hi: number): number {
	return x < lo ? lo : x > hi ? hi : x;
}

function l2NormSlice(arr: Float32Array, off: number, len: number): number {
	let s = 0;
	for (let i = 0; i < len; i++) {
		const v = arr[off + i];
		s += v * v;
	}
	const n = Math.sqrt(s);
	return n > 1e-12 ? n : 1e-12;
}

function layerNorm(
	x: Float32Array,
	xOff: number,
	w: Float32Array,
	b: Float32Array,
	out: Float32Array,
	outOff: number,
): void {
	let sum = 0;
	for (let i = 0; i < D_HID; i++) sum += x[xOff + i];
	const mean = sum / D_HID;
	let v = 0;
	for (let i = 0; i < D_HID; i++) {
		const d = x[xOff + i] - mean;
		v += d * d;
	}
	const inv = 1 / Math.sqrt(v / D_HID + 1e-5);
	for (let i = 0; i < D_HID; i++) {
		out[outOff + i] = (x[xOff + i] - mean) * inv * w[i] + b[i];
	}
}

export interface CrossQueryState {
	qIds: Uint32Array;
	qRawU: Float32Array; // lq * 256
	qPoolU: Float32Array; // 256
	uq: Float32Array; // lq * 64
	cqPoolU: Float32Array; // 64
	qw: Float32Array; // lq
}

export class EmberCross {
	readonly version: 1 | 2;
	private readonly nFeats: number;
	private readonly mlpHid: number;
	private readonly qvocab: QuantizedVocab;
	private readonly vocab: number;
	private readonly proj: Float32Array; // D_HID * D_IN (64 KB)
	private readonly projCache = new Map<number, Float32Array>();

	private readonly ln1W: Float32Array;
	private readonly ln1B: Float32Array;
	private readonly dw1Wt: Float32Array; // 3 * D_HID
	private readonly dw1B: Float32Array;
	private readonly pw1Wt: Float32Array; // D_HID * D_HID ([c * D_HID + o])
	private readonly pw1B: Float32Array;
	private readonly ln2W: Float32Array;
	private readonly ln2B: Float32Array;
	private readonly dw2Wt: Float32Array; // 5 * D_HID
	private readonly dw2B: Float32Array;
	private readonly pw2Wt: Float32Array;
	private readonly pw2B: Float32Array;
	private readonly resScale0: number;
	private readonly resScale1: number;
	private readonly qGateW: Float32Array;
	private readonly qGateB: number;
	private readonly idfScale: number;
	private readonly mlp1W: Float32Array;
	private readonly mlp1B: Float32Array;
	private readonly mlp2W: Float32Array;
	private readonly mlp2B: number;

	// Reusable scratch buffers (zero allocations per candidate in hot rerank).
	private readonly xBuf = new Float32Array(MAX_D * D_HID);
	private readonly normBuf = new Float32Array(MAX_D * D_HID);
	private readonly dwBuf = new Float32Array(MAX_D * D_HID);
	private readonly udBuf = new Float32Array(MAX_D * D_HID);
	private readonly simBuf = new Float32Array(MAX_Q * MAX_D);
	private readonly maxVals = new Float32Array(MAX_Q);
	private readonly rawMax = new Float32Array(MAX_Q);
	private readonly argmaxJ = new Int32Array(MAX_Q);
	private readonly dSum = new Float32Array(D_IN);
	private readonly cdSum = new Float32Array(D_HID);
	private readonly att = new Float32Array(D_HID);
	private readonly posMass = new Float32Array(MAX_D);
	private readonly feats = new Float32Array(18);

	private constructor(raw: Uint8Array, qvocab: QuantizedVocab) {
		if (raw.byteLength < 24) throw new Error("ember-cross weights file too short");
		if (qvocab.dim !== D_IN) throw new Error(`EmberCross expects ${D_IN}d vocab, got ${qvocab.dim}`);
		const magic = String.fromCharCode(...raw.subarray(0, 8));
		if (magic === "EMBX0001") this.version = 1;
		else if (magic === "EMBX0002") this.version = 2;
		else throw new Error(`Unsupported ember-cross header: ${magic}`);

		const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
		const dIn = dv.getUint32(8, true);
		const dHid = dv.getUint32(12, true);
		this.nFeats = dv.getUint32(16, true);
		this.mlpHid = dv.getUint32(20, true);
		if (dIn !== D_IN || dHid !== D_HID) throw new Error(`Unexpected EmberCross dims (${dIn}, ${dHid})`);
		if (this.nFeats > 18 || this.mlpHid > 48) throw new Error("Unexpected EmberCross MLP shape");

		let pos = 24;
		const readF32 = (n: number): Float32Array => {
			const out = new Float32Array(n);
			for (let i = 0; i < n; i++) {
				out[i] = dv.getFloat32(pos, true);
				pos += 4;
			}
			return out;
		};

		this.qvocab = qvocab;
		this.vocab = qvocab.rows;
		this.proj = readF32(D_HID * D_IN);
		this.ln1W = readF32(D_HID);
		this.ln1B = readF32(D_HID);
		const dw1W = readF32(D_HID * 3);
		this.dw1B = readF32(D_HID);
		const pw1W = readF32(D_HID * D_HID);
		this.pw1B = readF32(D_HID);
		this.ln2W = readF32(D_HID);
		this.ln2B = readF32(D_HID);
		const dw2W = readF32(D_HID * 5);
		this.dw2B = readF32(D_HID);
		const pw2W = readF32(D_HID * D_HID);
		this.pw2B = readF32(D_HID);
		const resScale = readF32(2);
		this.resScale0 = resScale[0];
		this.resScale1 = resScale[1];
		this.qGateW = readF32(D_HID);
		this.qGateB = readF32(1)[0];
		this.idfScale = this.version === 2 ? readF32(1)[0] : 0;
		this.mlp1W = readF32(this.mlpHid * this.nFeats);
		this.mlp1B = readF32(this.mlpHid);
		this.mlp2W = readF32(this.mlpHid);
		this.mlp2B = readF32(1)[0];
		if (pos !== raw.byteLength) {
			throw new Error(`ember-cross byte length mismatch: parsed ${pos}, file ${raw.byteLength}`);
		}

		// Pre-transpose conv weights for contiguous inner loops.
		this.dw1Wt = new Float32Array(3 * D_HID);
		for (let c = 0; c < D_HID; c++) {
			for (let k = 0; k < 3; k++) this.dw1Wt[k * D_HID + c] = dw1W[c * 3 + k];
		}
		this.dw2Wt = new Float32Array(5 * D_HID);
		for (let c = 0; c < D_HID; c++) {
			for (let k = 0; k < 5; k++) this.dw2Wt[k * D_HID + c] = dw2W[c * 5 + k];
		}
		this.pw1Wt = new Float32Array(D_HID * D_HID);
		this.pw2Wt = new Float32Array(D_HID * D_HID);
		for (let o = 0; o < D_HID; o++) {
			for (let c = 0; c < D_HID; c++) {
				this.pw1Wt[c * D_HID + o] = pw1W[o * D_HID + c];
				this.pw2Wt[c * D_HID + o] = pw2W[o * D_HID + c];
			}
		}
	}

	static fromBytes(raw: Uint8Array, qvocab: QuantizedVocab): EmberCross {
		return new EmberCross(raw, qvocab);
	}

	private getProjected(id: number): Float32Array {
		const idx = id < this.vocab ? id : this.vocab - 1;
		const cached = this.projCache.get(idx);
		if (cached) return cached;
		const out = new Float32Array(D_HID);
		const emb = this.qvocab.embQ8;
		const rs = this.qvocab.rawSc[idx];
		const base = idx * D_IN;
		const proj = this.proj;
		for (let o = 0; o < D_HID; o++) {
			const pOff = o * D_IN;
			let acc = 0;
			for (let k = 0; k < D_IN; k++) acc += emb[base + k] * proj[pOff + k];
			out[o] = acc * rs;
		}
		// Cap cache size so RAM stays tiny even on huge vaults.
		if (this.projCache.size >= 8192) this.projCache.clear();
		this.projCache.set(idx, out);
		return out;
	}

	private encodeInto(ids: Uint32Array, len: number, x: Float32Array, normed: Float32Array, dw: Float32Array): void {
		for (let t = 0; t < len; t++) {
			const p = this.getProjected(ids[t]);
			x.set(p, t * D_HID);
		}

		// Block 1: LN + DWConv(k=3) + SiLU + PWConv + residual
		for (let t = 0; t < len; t++) layerNorm(x, t * D_HID, this.ln1W, this.ln1B, normed, t * D_HID);
		const dw1Wt = this.dw1Wt;
		const dw1B = this.dw1B;
		for (let t = 0; t < len; t++) {
			const tOff = t * D_HID;
			const prevOff = (t - 1) * D_HID;
			const nextOff = (t + 1) * D_HID;
			for (let c = 0; c < D_HID; c++) {
				let acc = dw1B[c] + normed[tOff + c] * dw1Wt[D_HID + c];
				if (t > 0) acc += normed[prevOff + c] * dw1Wt[c];
				if (t + 1 < len) acc += normed[nextOff + c] * dw1Wt[2 * D_HID + c];
				dw[tOff + c] = silu(acc);
			}
		}
		const pw1Wt = this.pw1Wt;
		const pw1B = this.pw1B;
		const s1 = this.resScale0;
		for (let t = 0; t < len; t++) {
			const tOff = t * D_HID;
			for (let o = 0; o < D_HID; o++) x[tOff + o] += s1 * pw1B[o];
			for (let c = 0; c < D_HID; c++) {
				const v = dw[tOff + c] * s1;
				const wOff = c * D_HID;
				for (let o = 0; o < D_HID; o++) x[tOff + o] += v * pw1Wt[wOff + o];
			}
		}

		// Block 2: LN + DWConv(k=5, dilation=1 or 2) + SiLU + PWConv + residual
		const dilation = this.version === 2 ? 2 : 1;
		for (let t = 0; t < len; t++) layerNorm(x, t * D_HID, this.ln2W, this.ln2B, normed, t * D_HID);
		const dw2Wt = this.dw2Wt;
		const dw2B = this.dw2B;
		for (let t = 0; t < len; t++) {
			const tOff = t * D_HID;
			for (let c = 0; c < D_HID; c++) {
				let acc = dw2B[c];
				for (let ki = 0; ki < 5; ki++) {
					const src = t + (ki - 2) * dilation;
					if (src >= 0 && src < len) {
						acc += normed[src * D_HID + c] * dw2Wt[ki * D_HID + c];
					}
				}
				dw[tOff + c] = silu(acc);
			}
		}
		const pw2Wt = this.pw2Wt;
		const pw2B = this.pw2B;
		const s2 = this.resScale1;
		for (let t = 0; t < len; t++) {
			const tOff = t * D_HID;
			for (let o = 0; o < D_HID; o++) x[tOff + o] += s2 * pw2B[o];
			for (let c = 0; c < D_HID; c++) {
				const v = dw[tOff + c] * s2;
				const wOff = c * D_HID;
				for (let o = 0; o < D_HID; o++) x[tOff + o] += v * pw2Wt[wOff + o];
			}
		}
	}

	prepareQuery(qIdsFull: Uint32Array, qIdf?: Float32Array): CrossQueryState {
		const lq = Math.min(qIdsFull.length, MAX_Q);
		const qIds = qIdsFull.subarray(0, lq);
		const cq = new Float32Array(lq * D_HID);
		if (lq > 0) {
			const nBuf = new Float32Array(lq * D_HID);
			const dBuf = new Float32Array(lq * D_HID);
			this.encodeInto(qIds, lq, cq, nBuf, dBuf);
		}

		// Query attention gate
		const logits = new Float32Array(lq);
		let gMax = -Infinity;
		for (let i = 0; i < lq; i++) {
			let acc = this.qGateB;
			const off = i * D_HID;
			for (let k = 0; k < D_HID; k++) acc += cq[off + k] * this.qGateW[k];
			if (this.version === 2) {
				const idf = qIdf && i < qIdf.length ? qIdf[i] : 0.5;
				acc += this.idfScale * idf;
			}
			logits[i] = acc;
			if (acc > gMax) gMax = acc;
		}
		const qw = new Float32Array(lq);
		let gSum = 0;
		for (let i = 0; i < lq; i++) {
			const e = Math.exp(logits[i] - gMax);
			qw[i] = e;
			gSum += e;
		}
		if (gSum > 0) {
			for (let i = 0; i < lq; i++) qw[i] /= gSum;
		}

		// Raw unit query token vectors + pooled query vector
		const vmax = this.vocab - 1;
		const qRawU = new Float32Array(lq * D_IN);
		const qPoolU = new Float32Array(D_IN);
		const emb = this.qvocab.embQ8;
		const rawSc = this.qvocab.rawSc;
		const unitSc = this.qvocab.unitSc;
		for (let i = 0; i < lq; i++) {
			const r = Math.min(qIds[i], vmax);
			const base = r * D_IN;
			const qOff = i * D_IN;
			const rs = rawSc[r];
			const us = unitSc[r];
			const wi = qw[i];
			for (let k = 0; k < D_IN; k++) {
				const uk = emb[base + k] * us;
				qRawU[qOff + k] = uk;
				qPoolU[k] += this.version === 2 ? uk * wi : emb[base + k] * rs;
			}
		}
		const qpn = l2NormSlice(qPoolU, 0, D_IN);
		for (let k = 0; k < D_IN; k++) qPoolU[k] /= qpn;

		// Contextualized query token unit vectors + pooled contextual query vector
		const uq = new Float32Array(lq * D_HID);
		const cqPoolU = new Float32Array(D_HID);
		for (let i = 0; i < lq; i++) {
			const off = i * D_HID;
			const inv = 1 / l2NormSlice(cq, off, D_HID);
			const wi = qw[i];
			for (let k = 0; k < D_HID; k++) {
				uq[off + k] = cq[off + k] * inv;
				cqPoolU[k] += cq[off + k] * wi;
			}
		}
		const cqn = l2NormSlice(cqPoolU, 0, D_HID);
		for (let k = 0; k < D_HID; k++) cqPoolU[k] /= cqn;

		return { qIds, qRawU, qPoolU, uq, cqPoolU, qw };
	}

	scorePrepared(qs: CrossQueryState, dIdsFull: Uint32Array): number {
		const lq = qs.qIds.length;
		const ld = Math.min(dIdsFull.length, MAX_D);
		if (lq === 0 || ld === 0) return 0;
		const dIds = dIdsFull.subarray(0, ld);
		const vmax = this.vocab - 1;
		const emb = this.qvocab.embQ8;
		const rawSc = this.qvocab.rawSc;
		const unitSc = this.qvocab.unitSc;

		// 1) Raw cosine + per-query-token raw max
		const dSum = this.dSum;
		dSum.fill(0);
		for (let j = 0; j < ld; j++) {
			const r = Math.min(dIds[j], vmax);
			const base = r * D_IN;
			const rs = rawSc[r];
			for (let k = 0; k < D_IN; k++) dSum[k] += emb[base + k] * rs;
		}
		const dn = l2NormSlice(dSum, 0, D_IN);
		let rawCos = 0;
		for (let k = 0; k < D_IN; k++) rawCos += qs.qPoolU[k] * (dSum[k] / dn);

		const rawMax = this.rawMax;
		for (let i = 0; i < lq; i++) {
			const qOff = i * D_IN;
			let best = -Infinity;
			for (let j = 0; j < ld; j++) {
				const r = Math.min(dIds[j], vmax);
				const us = unitSc[r];
				const base = r * D_IN;
				let dot = 0;
				for (let k = 0; k < D_IN; k++) dot += qs.qRawU[qOff + k] * emb[base + k];
				dot *= us;
				if (dot > best) best = dot;
			}
			rawMax[i] = best;
		}

		let rawMsW = 0;
		let rawMsU = 0;
		let rTop1 = -Infinity;
		let rTop2 = -Infinity;
		for (let i = 0; i < lq; i++) {
			const rv = rawMax[i];
			rawMsW += rv * qs.qw[i];
			rawMsU += rv;
			if (rv > rTop1) {
				rTop2 = rTop1;
				rTop1 = rv;
			} else if (rv > rTop2) {
				rTop2 = rv;
			}
		}
		rawMsU /= lq;
		const rawTop2 = lq >= 2 ? 0.5 * (clamp(rTop1, -1, 1) + clamp(rTop2, -1, 1)) : clamp(rTop1, -1, 1);

		// 2) Contextual doc encoding
		const x = this.xBuf;
		const ud = this.udBuf;
		this.encodeInto(dIds, ld, x, this.normBuf, this.dwBuf);

		const cdSum = this.cdSum;
		cdSum.fill(0);
		for (let j = 0; j < ld; j++) {
			const off = j * D_HID;
			const inv = 1 / l2NormSlice(x, off, D_HID);
			for (let k = 0; k < D_HID; k++) {
				cdSum[k] += x[off + k];
				ud[off + k] = x[off + k] * inv;
			}
		}
		const cdn = l2NormSlice(cdSum, 0, D_HID);
		let ctxCos = 0;
		for (let k = 0; k < D_HID; k++) ctxCos += qs.cqPoolU[k] * (cdSum[k] / cdn);

		// 3) Similarity matrix [lq x ld]
		const sim = this.simBuf;
		const maxVals = this.maxVals;
		const argmaxJ = this.argmaxJ;
		for (let i = 0; i < lq; i++) {
			const qOff = i * D_HID;
			const rowOff = i * ld;
			let best = -Infinity;
			let bestJ = 0;
			for (let j = 0; j < ld; j++) {
				const dOff = j * D_HID;
				let dot = 0;
				for (let k = 0; k < D_HID; k++) dot += qs.uq[qOff + k] * ud[dOff + k];
				sim[rowOff + j] = dot;
				if (dot > best) {
					best = dot;
					bestJ = j;
				}
			}
			maxVals[i] = best;
			argmaxJ[i] = bestJ;
		}

		// 4) Interaction features
		let ctxMsMean = 0;
		let ctxMsMin = Infinity;
		let ctxPeak1 = -Infinity;
		let cov05 = 0;
		let cov07 = 0;
		let cov085 = 0;
		let negMax = -Infinity;
		for (let i = 0; i < lq; i++) {
			const mv = maxVals[i];
			const w = qs.qw[i];
			ctxMsMean += mv * w;
			if (mv < ctxMsMin) ctxMsMin = mv;
			if (mv > ctxPeak1) ctxPeak1 = mv;
			cov05 += sigmoid((mv - 0.5) * 8) * w;
			cov07 += sigmoid((mv - 0.7) * 8) * w;
			cov085 += sigmoid((mv - 0.85) * 10) * w;
			if (-4 * mv > negMax) negMax = -4 * mv;
		}
		ctxMsMin = clamp(ctxMsMin, -1, 1);
		ctxPeak1 = clamp(ctxPeak1, -1, 1);
		let negSum = 0;
		let ctxMsLow = 0;
		for (let i = 0; i < lq; i++) {
			const e = Math.exp(-4 * maxVals[i] - negMax);
			negSum += e;
			ctxMsLow += e * maxVals[i];
		}
		ctxMsLow /= negSum;

		let fwdAlign = 0;
		let revAlign = 0;
		let orderGap = 0;
		if (lq > 1) {
			let fAcc = 0;
			let rAcc = 0;
			let wAcc = 0;
			for (let i = 0; i < lq - 1; i++) {
				const jc = argmaxJ[i];
				const j1 = Math.min(jc + 1, ld - 1);
				const j2 = Math.min(jc + 2, ld - 1);
				const jp = jc > 0 ? jc - 1 : 0;
				const row = (i + 1) * ld;
				const pw = this.version === 2 ? 0.5 * (qs.qw[i] + qs.qw[i + 1]) : 1;
				fAcc += Math.max(sim[row + j1], sim[row + j2]) * pw;
				rAcc += sim[row + jp] * pw;
				wAcc += pw;
			}
			const denom = wAcc > 1e-6 ? wAcc : 1e-6;
			fwdAlign = fAcc / denom;
			revAlign = rAcc / denom;
			orderGap = fwdAlign - revAlign;
		}

		// Softmax cross-attention cosine
		const att = this.att;
		let crossCos = 0;
		const invT = 1 / 0.15;
		for (let i = 0; i < lq; i++) {
			const row = i * ld;
			let sMax = -Infinity;
			for (let j = 0; j < ld; j++) {
				const v = sim[row + j] * invT;
				if (v > sMax) sMax = v;
			}
			att.fill(0);
			let aSum = 0;
			for (let j = 0; j < ld; j++) {
				const e = Math.exp(sim[row + j] * invT - sMax);
				aSum += e;
				const dOff = j * D_HID;
				for (let k = 0; k < D_HID; k++) att[k] += e * ud[dOff + k];
			}
			const invA = 1 / aSum;
			for (let k = 0; k < D_HID; k++) att[k] *= invA;
			const invN = 1 / l2NormSlice(att, 0, D_HID);
			const qOff = i * D_HID;
			let dot = 0;
			for (let k = 0; k < D_HID; k++) dot += qs.uq[qOff + k] * (att[k] * invN);
			crossCos += dot * qs.qw[i];
		}

		const feats = this.feats;
		if (this.version === 1) {
			feats[0] = rawCos;
			feats[1] = rawMsU;
			feats[2] = ctxMsMean;
			feats[3] = ctxMsMin;
			feats[4] = ctxMsLow;
			feats[5] = cov05;
			feats[6] = cov07;
			feats[7] = fwdAlign;
			feats[8] = revAlign;
			feats[9] = orderGap;
			feats[10] = ctxCos;
			feats[11] = crossCos;
		} else {
			// Best 12-token local span density
			const posMass = this.posMass;
			posMass.fill(0, 0, ld);
			for (let i = 0; i < lq; i++) {
				const mv = maxVals[i];
				if (mv > 0) posMass[argmaxJ[i]] += qs.qw[i] * mv;
			}
			let localSpan = 0;
			if (ld >= SPAN_W) {
				let wSum = 0;
				for (let j = 0; j < SPAN_W; j++) wSum += posMass[j];
				localSpan = wSum;
				for (let j = SPAN_W; j < ld; j++) {
					wSum += posMass[j] - posMass[j - SPAN_W];
					if (wSum > localSpan) localSpan = wSum;
				}
			} else {
				for (let j = 0; j < ld; j++) localSpan += posMass[j];
			}

			// Top-4 document-to-query precision
			let t0 = -Infinity, t1 = -Infinity, t2 = -Infinity, t3 = -Infinity;
			for (let j = 0; j < ld; j++) {
				let dMax = -Infinity;
				for (let i = 0; i < lq; i++) {
					const v = sim[i * ld + j];
					if (v > dMax) dMax = v;
				}
				if (dMax > t3) {
					t3 = dMax;
					if (t3 > t2) { const tmp = t2; t2 = t3; t3 = tmp; }
					if (t2 > t1) { const tmp = t1; t1 = t2; t2 = tmp; }
					if (t1 > t0) { const tmp = t0; t0 = t1; t1 = tmp; }
				}
			}
			const k4 = Math.min(ld, 4);
			const top4 = [t0, t1, t2, t3];
			let dpSum = 0;
			for (let k = 0; k < k4; k++) dpSum += clamp(top4[k], -1, 1);
			const docPrec = dpSum / Math.max(k4, 1);

			feats[0] = rawCos;
			feats[1] = rawMsW;
			feats[2] = rawMsU;
			feats[3] = rawTop2;
			feats[4] = ctxMsMean;
			feats[5] = ctxMsMin;
			feats[6] = ctxMsLow;
			feats[7] = ctxPeak1;
			feats[8] = cov05;
			feats[9] = cov07;
			feats[10] = cov085;
			feats[11] = fwdAlign;
			feats[12] = revAlign;
			feats[13] = orderGap;
			feats[14] = localSpan;
			feats[15] = docPrec;
			feats[16] = ctxCos;
			feats[17] = crossCos;
		}

		// 5) 2-layer SiLU MLP
		let out = this.mlp2B;
		const nf = this.nFeats;
		for (let o = 0; o < this.mlpHid; o++) {
			const wOff = o * nf;
			let acc = this.mlp1B[o];
			for (let k = 0; k < nf; k++) acc += feats[k] * this.mlp1W[wOff + k];
			out += silu(acc) * this.mlp2W[o];
		}

		if (this.version === 1) {
			return rawMsU + 0.5 * rawCos + 0.6 * Math.tanh(out / 3);
		}
		return rawMsW + 0.35 * rawCos + 1.2 * Math.tanh(out / 3);
	}

	scoreWindowedPrepared(qs: CrossQueryState, dIds: Uint32Array, maxWin = 3): number {
		if (dIds.length <= MAX_D) return this.scorePrepared(qs, dIds);
		const stride = 96;
		const windows: Array<{ s: number; e: number; hits: number }> = [];
		let start = 0;
		while (start < dIds.length) {
			const end = Math.min(start + MAX_D, dIds.length);
			windows.push({ s: start, e: end, hits: 0 });
			if (end === dIds.length) break;
			start += stride;
		}
		if (windows.length <= maxWin) {
			let best = -Infinity;
			for (const w of windows) {
				const sc = this.scorePrepared(qs, dIds.subarray(w.s, w.e));
				if (sc > best) best = sc;
			}
			return best;
		}
		for (const w of windows) {
			let hits = 0;
			for (let i = 0; i < qs.qIds.length; i++) {
				const qt = qs.qIds[i];
				for (let j = w.s; j < w.e; j++) {
					if (dIds[j] === qt) {
						hits++;
						break;
					}
				}
			}
			w.hits = hits;
		}
		windows.sort((a, b) => b.hits - a.hits);
		let best = -Infinity;
		const take = Math.min(maxWin, windows.length);
		for (let i = 0; i < take; i++) {
			const w = windows[i];
			const sc = this.scorePrepared(qs, dIds.subarray(w.s, w.e));
			if (sc > best) best = sc;
		}
		return best;
	}
}
