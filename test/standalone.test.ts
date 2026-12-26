// Tests for the zero-setup Pure TypeScript Standalone engine (Desktop + Mobile).
// Runs in plain Node without Obsidian. If TEPHRO_MODEL points to an ember-v4-q8 folder
// (containing model.safetensors, tokenizer.json, and optionally ember-cross-v2.bin),
// also verifies full semantic search, EmberCross v2 reranking, cache persistence, and latency.
import { test } from "node:test";
import assert from "node:assert/strict";
import * as fs from "node:fs";
import * as path from "node:path";
import * as vm from "node:vm";
import { StaticEmbedder } from "../src/embedder";
import { EmberCross } from "../src/ember_cross";
import { fallbackId } from "../src/ids";
import { LocalTephroEngine, VaultNoteInput } from "../src/local_engine";
import { MODEL_FILES, VaultBinaryStore, ensureModelBundle, sha256Hex } from "../src/model_store";
import { cleanObsidian, normalize, parseFrontmatter, splitPassages, stem, words } from "../src/text";

// Plugin code uses window timers per Obsidian's popout-window guideline; shim window in Node tests.
(globalThis as { window?: unknown }).window ??= globalThis;

class MemoryStore implements VaultBinaryStore {
	files = new Map<string, Uint8Array>();
	async exists(p: string): Promise<boolean> {
		return this.files.has(p);
	}
	async readBinary(p: string): Promise<ArrayBuffer> {
		const b = this.files.get(p);
		if (!b) throw new Error(`missing ${p}`);
		return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
	}
	async writeBinary(p: string, data: ArrayBuffer): Promise<void> {
		this.files.set(p, new Uint8Array(data.slice(0)));
	}
	async mkdir(_p: string): Promise<void> {}
}

const NOTES: Record<string, string> = {
	"Sourdough.md": "# Sourdough\n\nFeed the starter with rye flour every morning. Bake bread at 250 °C with steam for a crisp crust.",
	"Garden/Tomatoes.md": "Tomatoes need full sun, deep watering twice a week, and a stake once they reach knee height.",
	"Travel/Kyoto trip.md": "Visited [[Fushimi Inari]] at dawn. Kyoto temples, moss gardens and ![[torii.png]] photos.",
	"Fushimi Inari.md": "Shrine in Kyoto with thousands of vermilion torii gates on the mountain trail.",
	"Café notes ü.md": "The espresso machine needs descaling every month; grind beans fine for ristretto.",
	"Pinned.md": "---\nid: my-custom-id\ntags: [rust, programming]\n---\nRust borrow checker tips: lifetimes, ownership and moving values into closures.",
};

function resolveModelDir(): string {
	const env = process.env.TEPHRO_MODEL?.trim();
	if (env && fs.existsSync(path.join(env, "model.safetensors"))) return env;
	const local = process.env.LOCALAPPDATA ? path.join(process.env.LOCALAPPDATA, "tephro", "ember-v4-q8") : "";
	if (local && fs.existsSync(path.join(local, "model.safetensors"))) return local;
	return "";
}

const MODEL_DIR = resolveModelDir();
const skipSemantic = !MODEL_DIR && "set TEPHRO_MODEL to an ember-v4-q8 folder for full semantic tests";

test("text normalization, stemming, frontmatter, and Obsidian cleaning match Tephro rules", () => {
	assert.equal(normalize("Café’s Mökki"), "cafe's mokki");
	assert.deepEqual(words("Caroline’s rust-lang notes"), ["caroline", "rust", "lang", "notes"]);
	assert.equal(stem("running"), "run");
	assert.equal(stem("tomatoes"), "tomatoe");
	assert.equal(stem("berries"), "berry");

	const fm = parseFrontmatter("---\nid: custom-42\ntags: [a, b]\naliases:\n  - My Alias\n---\nHello world");
	assert.equal(fm.id, "custom-42");
	assert.deepEqual(fm.tags, ["a", "b"]);
	assert.deepEqual(fm.aliases, ["My Alias"]);
	assert.equal(fm.body, "Hello world");

	const cleaned = cleanObsidian(
		"See [[Settings]] and [[Command palette|the palette]], also [[Sync#Pricing]].\n![[trip-photo.png#x|600]] ![[Other note]] ![chart](img/sales.svg)",
	);
	assert.deepEqual(cleaned.links, ["Settings", "Command palette", "Sync", "Other note"]);
	assert.deepEqual(cleaned.embeds, ["trip-photo.png", "img/sales.svg"]);
	assert.ok(cleaned.text.includes("See Settings and the palette, also Sync Pricing."));
	assert.ok(cleaned.text.includes("(image: trip photo)"));
	assert.ok(cleaned.text.includes("(embedded note: Other note)"));
	assert.ok(cleaned.text.includes("(image: chart)"));

	const chunks = splitPassages("Long Note", "# Part 1\n" + "alpha beta gamma ".repeat(120) + "\n# Part 2\n" + "delta epsilon ".repeat(90));
	assert.ok(chunks.length >= 3, `expected >=3 chunks, got ${chunks.length}`);
	assert.ok(chunks[0].startsWith("Long Note"));
});

test("keyword-only offline fallback ranks matching notes and handles live add/delete", () => {
	const eng = new LocalTephroEngine();
	for (const [rel, raw] of Object.entries(NOTES)) {
		const base = path.basename(rel, ".md");
		eng.upsertRaw(rel, base, 1000, raw);
	}
	assert.equal(eng.noteCount, 6);
	const res = eng.recall("espresso machine descaling");
	assert.equal(res.items[0]?.id, fallbackId("Café notes ü.md"));
	assert.equal(eng.recall("rust borrow checker lifetimes").items[0]?.id, "my-custom-id");

	eng.removePath("Café notes ü.md");
	assert.equal(eng.noteCount, 5);
	assert.ok(!eng.recall("espresso machine descaling").items.some((i) => i.id === fallbackId("Café notes ü.md")));
});

test("model store verifies SHA-256 and rejects tampered downloads", async () => {
	const hash = await sha256Hex(new TextEncoder().encode("abc"));
	assert.equal(hash, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

	const store = new MemoryStore();
	await assert.rejects(
		ensureModelBundle(store, async () => new TextEncoder().encode("corrupted payload").buffer),
		/Checksum mismatch/,
	);
	assert.equal(MODEL_FILES.length, 3);
});

test("standalone semantic + EmberCross v2 engine passes all semantic queries, related notes, and incremental cache", { skip: skipSemantic }, async () => {
	const stBytes = new Uint8Array(fs.readFileSync(path.join(MODEL_DIR, "model.safetensors")));
	const tokJson = fs.readFileSync(path.join(MODEL_DIR, "tokenizer.json"), "utf8");
	const crossPath = [
		path.join(MODEL_DIR, "ember-cross-v2.bin"),
		process.env.TEPHRO_CROSS ?? "",
		"G:/Cowork/Tephro-Ember/models/ember-cross-v2.bin",
	].find((p) => p && fs.existsSync(p));

	const embedder = StaticEmbedder.fromBytes(stBytes, tokJson);
	const cross = crossPath ? EmberCross.fromBytes(new Uint8Array(fs.readFileSync(crossPath)), embedder.vocab) : null;
	assert.ok(cross !== null, "expected ember-cross-v2.bin to be loaded for parity verification");

	const eng = new LocalTephroEngine();
	eng.setModels(embedder, cross);

	const store = new MemoryStore();
	const inputs: VaultNoteInput[] = Object.entries(NOTES).map(([rel, raw]) => ({
		path: rel,
		basename: path.basename(rel, ".md"),
		mtime: 123456,
		read: async () => raw,
	}));
	await eng.syncVault(inputs, store);

	const byId = new Map<string, string>();
	for (const rel of Object.keys(NOTES)) byId.set(rel === "Pinned.md" ? "my-custom-id" : fallbackId(rel), rel);

	const cases: [string, string][] = [
		["how do I keep my bread starter alive", "Sourdough.md"],
		["watering vegetables in summer", "Garden/Tomatoes.md"],
		["coffee machine maintenance", "Café notes ü.md"],
		["ownership and lifetimes in Rust", "Pinned.md"],
		["red gates shrine", "Fushimi Inari.md"],
	];
	for (const [q, want] of cases) {
		const res = eng.recall(q, { k: 5 });
		assert.ok(res.items.length > 0, `no results for "${q}"`);
		assert.equal(byId.get(res.items[0].id), want, `top hit for "${q}" was ${byId.get(res.items[0].id)} (p=${res.items[0].p.toFixed(3)})`);
	}

	// Related notes exclude the active note
	const kyotoRel = "Travel/Kyoto trip.md";
	const related = eng.recall(`Kyoto trip\n${NOTES[kyotoRel]}`, { k: 5, exclude: [fallbackId(kyotoRel)] });
	assert.ok(!related.items.some((it) => byId.get(it.id) === kyotoRel));
	assert.equal(byId.get(related.items[0].id), "Fushimi Inari.md");

	// Incremental cache reload: zero reads when mtime is unchanged!
	let reads = 0;
	const eng2 = new LocalTephroEngine();
	eng2.setModels(embedder, cross);
	await eng2.syncVault(
		inputs.map((inp) => ({
			...inp,
			read: async () => {
				reads++;
				return inp.read();
			},
		})),
		store,
	);
	assert.equal(reads, 0, "cached vault should not re-read unchanged notes");
	assert.equal(byId.get(eng2.recall("how do I keep my bread starter alive").items[0].id), "Sourdough.md");

	// Performance sanity check on 500 notes
	const big = new LocalTephroEngine();
	big.setModels(embedder, cross);
	const tIndex0 = performance.now();
	for (let i = 0; i < 500; i++) {
		big.upsertRaw(`Notes/n${i}.md`, `Note ${i}`, i, `Note ${i} covers gardening, sourdough baking, or travel topic ${i % 41} in detail.`);
	}
	big.upsertRaw("Notes/target.md", "Bike Repair", 999, "How to patch a punctured bicycle inner tube and pump the tire back to pressure.");
	const indexMs = performance.now() - tIndex0;
	const tSearch0 = performance.now();
	const hit = big.recall("fix a flat bike tyre", { k: 10 });
	const searchMs = performance.now() - tSearch0;
	assert.equal(hit.items[0]?.id, fallbackId("Notes/target.md"));
	assert.ok(searchMs < 250, `expected fast search on 500 notes, got ${searchMs.toFixed(1)} ms`);
	console.log(`[standalone-bench] 501 notes indexed in ${indexMs.toFixed(0)} ms, semantic+EmberCross-v2 search in ${searchMs.toFixed(1)} ms`);
});

test("built main.js loads cleanly in a mobile-like sandbox with zero top-level Node requires", () => {
	const mainJsPath = path.resolve("main.js");
	if (!fs.existsSync(mainJsPath)) return;
	const code = fs.readFileSync(mainJsPath, "utf8");
	const required: string[] = [];
	const mockObsidian = {
		Plugin: class {},
		PluginSettingTab: class {},
		ItemView: class {},
		SuggestModal: class {},
		FileSystemAdapter: class {},
		Platform: { isDesktopApp: false },
		debounce: (fn: unknown) => fn,
	};
	const sandboxRequire = (id: string) => {
		required.push(id);
		if (id === "obsidian") return mockObsidian;
		throw new Error(`Forbidden top-level Node require on mobile: ${id}`);
	};
	const mod = { exports: {} as Record<string, unknown> };
	vm.runInNewContext(code, {
		module: mod,
		exports: mod.exports,
		require: sandboxRequire,
		console,
		TextEncoder,
		TextDecoder,
		Uint8Array,
		Int8Array,
		Float32Array,
		Uint32Array,
		Int32Array,
		ArrayBuffer,
		DataView,
		Map,
		Set,
		Promise,
		Math,
		Date,
		Object,
		Array,
		String,
		Number,
		Error,
		BigInt,
		RegExp,
		JSON,
		setTimeout,
		clearTimeout,
	});
	assert.deepEqual(required, ["obsidian"], `expected ONLY 'obsidian' at top-level load, got ${JSON.stringify(required)}`);
	assert.equal(typeof mod.exports.default, "function");
});
