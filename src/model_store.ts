// One-time verified download and vault-local cache for Tephro's non-executable model data files:
//   - model.safetensors (ember-v4-q8 INT8 static embedding table, 7.32 MiB)
//   - tokenizer.json    (WordPiece vocabulary, 668 KiB)
//   - ember-cross-v2.bin (contextual reranker weights, 104 KiB)
// Verified with pinned SHA-256 hashes before saving. Zero Node.js imports (Desktop + Mobile).

export interface VaultBinaryStore {
	exists(path: string): Promise<boolean>;
	readBinary(path: string): Promise<ArrayBuffer>;
	writeBinary(path: string, data: ArrayBuffer): Promise<void>;
	mkdir(path: string): Promise<void>;
}

export type HttpFetcher = (url: string) => Promise<ArrayBuffer>;

export interface ModelSpec {
	filename: string;
	sha256: string;
	approxBytes: number;
	optional?: boolean;
}

export const MODEL_RELEASE_BASE = "https://github.com/spiffelight/tephro/releases/download/v0.6.0";
export const MODEL_DIR = ".tephro/model";

export const MODEL_FILES: readonly ModelSpec[] = [
	{
		filename: "tokenizer.json",
		sha256: "e67e803f624fb4d67dea1c730d06e1067e1b14d830e2c2202569e3ef0f70bb50",
		approxBytes: 683_666,
	},
	{
		filename: "ember-cross-v2.bin",
		sha256: "46c3cee5843864e9cae544967709b2ed70fcba3f3e763585794a49f8cfba3bf5",
		approxBytes: 106_540,
		optional: true,
	},
	{
		filename: "model.safetensors",
		sha256: "7b08383d84bc3d61365508556af6babbdb8d99890b317f033c9ed0edfe5ba2c2",
		approxBytes: 7_677_448,
	},
];

// Compact FIPS 180-4 SHA-256 fallback for environments where `crypto.subtle` is unavailable.
const SHA256_K = new Uint32Array([
	0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
	0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
	0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
	0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
	0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
	0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
	0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
	0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

function sha256Fallback(data: Uint8Array): string {
	let h0 = 0x6a09e667, h1 = 0xbb67ae85, h2 = 0x3c6ef372, h3 = 0xa54ff53a;
	let h4 = 0x510e527f, h5 = 0x9b05688c, h6 = 0x1f83d9ab, h7 = 0x5be0cd19;
	const len = data.byteLength;
	const paddedLen = Math.ceil((len + 9) / 64) * 64;
	const buf = new Uint8Array(paddedLen);
	buf.set(data);
	buf[len] = 0x80;
	const dv = new DataView(buf.buffer);
	const bitLenHi = Math.floor((len * 8) / 0x100000000);
	const bitLenLo = (len * 8) >>> 0;
	dv.setUint32(paddedLen - 8, bitLenHi, false);
	dv.setUint32(paddedLen - 4, bitLenLo, false);

	const w = new Uint32Array(64);
	for (let off = 0; off < paddedLen; off += 64) {
		for (let i = 0; i < 16; i++) w[i] = dv.getUint32(off + i * 4, false);
		for (let i = 16; i < 64; i++) {
			const s0 = ((w[i - 15] >>> 7) | (w[i - 15] << 25)) ^ ((w[i - 15] >>> 18) | (w[i - 15] << 14)) ^ (w[i - 15] >>> 3);
			const s1 = ((w[i - 2] >>> 17) | (w[i - 2] << 15)) ^ ((w[i - 2] >>> 19) | (w[i - 2] << 13)) ^ (w[i - 2] >>> 10);
			w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
		}
		let a = h0, b = h1, c = h2, d = h3, e = h4, f = h5, g = h6, h = h7;
		for (let i = 0; i < 64; i++) {
			const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
			const ch = (e & f) ^ (~e & g);
			const temp1 = (h + S1 + ch + SHA256_K[i] + w[i]) >>> 0;
			const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
			const maj = (a & b) ^ (a & c) ^ (b & c);
			const temp2 = (S0 + maj) >>> 0;
			h = g; g = f; f = e; e = (d + temp1) >>> 0;
			d = c; c = b; b = a; a = (temp1 + temp2) >>> 0;
		}
		h0 = (h0 + a) >>> 0; h1 = (h1 + b) >>> 0; h2 = (h2 + c) >>> 0; h3 = (h3 + d) >>> 0;
		h4 = (h4 + e) >>> 0; h5 = (h5 + f) >>> 0; h6 = (h6 + g) >>> 0; h7 = (h7 + h) >>> 0;
	}
	return [h0, h1, h2, h3, h4, h5, h6, h7].map((x) => x.toString(16).padStart(8, "0")).join("");
}

export async function sha256Hex(bytes: Uint8Array): Promise<string> {
	const subtle = (typeof window !== "undefined" ? window.crypto : typeof crypto !== "undefined" ? crypto : undefined)?.subtle;
	if (subtle) {
		try {
			const copy = new Uint8Array(bytes.byteLength);
			copy.set(bytes);
			const digest = await subtle.digest("SHA-256", copy);
			return Array.from(new Uint8Array(digest))
				.map((b) => b.toString(16).padStart(2, "0"))
				.join("");
		} catch {
			// Fall back to pure JS below.
		}
	}
	return sha256Fallback(bytes);
}

export interface LoadedModelBundle {
	safetensors: Uint8Array;
	tokenizerJson: string;
	crossWeights: Uint8Array | null;
	downloaded: boolean;
}

/**
 * Ensure the verified model data files exist in `.tephro/model/`, downloading any missing
 * files once from Tephro's GitHub release and validating every file's SHA-256 hash.
 */
export async function ensureModelBundle(
	store: VaultBinaryStore,
	fetcher: HttpFetcher,
	onProgress?: (msg: string) => void,
	baseUrl = MODEL_RELEASE_BASE,
): Promise<LoadedModelBundle> {
	await store.mkdir(".tephro");
	await store.mkdir(MODEL_DIR);

	const loaded = new Map<string, Uint8Array>();
	let downloaded = false;

	for (let i = 0; i < MODEL_FILES.length; i++) {
		const spec = MODEL_FILES[i];
		const relPath = `${MODEL_DIR}/${spec.filename}`;

		if (await store.exists(relPath)) {
			try {
				const raw = new Uint8Array(await store.readBinary(relPath));
				const hash = await sha256Hex(raw);
				if (hash === spec.sha256) {
					loaded.set(spec.filename, raw);
					continue;
				}
			} catch {
				// Re-download corrupted cache file below.
			}
		}

		onProgress?.(`Downloading local search model (${i + 1}/${MODEL_FILES.length})…`);
		const url = `${baseUrl}/${spec.filename}`;
		try {
			const buf = await fetcher(url);
			const bytes = new Uint8Array(buf);
			const hash = await sha256Hex(bytes);
			if (hash !== spec.sha256) {
				throw new Error(`Checksum mismatch for ${spec.filename}`);
			}
			await store.writeBinary(relPath, bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
			loaded.set(spec.filename, bytes);
			downloaded = true;
		} catch (e) {
			if (spec.optional) continue;
			throw e;
		}
	}

	const safetensors = loaded.get("model.safetensors");
	const tokenizerRaw = loaded.get("tokenizer.json");
	if (!safetensors || !tokenizerRaw) {
		throw new Error("Could not load Tephro's local search model.");
	}
	return {
		safetensors,
		tokenizerJson: new TextDecoder("utf-8").decode(tokenizerRaw),
		crossWeights: loaded.get("ember-cross-v2.bin") ?? null,
		downloaded,
	};
}
