// Tephro gives a note without a frontmatter `id` the id `p-<fnv1a64(relative path)>`
// (src/memory/sync.rs `fallback_id`). Recomputing it here maps results back to files exactly.

const FNV_OFFSET = 0xcbf29ce484222325n;
const FNV_PRIME = 0x100000001b3n;
const MASK = 0xffffffffffffffffn;
const encoder = new TextEncoder();

export function fnv1a64(bytes: Uint8Array): bigint {
	let h = FNV_OFFSET;
	for (const b of bytes) {
		h ^= BigInt(b);
		h = (h * FNV_PRIME) & MASK;
	}
	return h;
}

/** `relPath` is vault-relative with forward slashes, as Obsidian's `TFile.path` is. */
export function fallbackId(relPath: string): string {
	return "p-" + fnv1a64(encoder.encode(relPath)).toString(16).padStart(16, "0");
}
