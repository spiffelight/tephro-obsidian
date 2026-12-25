// Runs the plugin's server launcher and client against a real tephro-server on a temporary
// Obsidian-style vault. Set TEPHRO_SERVER to the binary's path; without it the tests skip.
import { test, before, after } from "node:test";
import assert from "node:assert/strict";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { TephroClient, TephroError, isConnRefused } from "../src/client";
import { fallbackId } from "../src/ids";
import { LaunchError, ServerProcess, buildServerArgs } from "../src/server";

// The plugin code uses window timers, as Obsidian asks; Node has no window.
(globalThis as { window?: unknown }).window ??= globalThis;

const BIN = process.env.TEPHRO_SERVER ?? "";
const PORT = 17711 + Math.floor(Math.random() * 1000);
const skip = !BIN && "set TEPHRO_SERVER to a tephro-server binary";

const NOTES: Record<string, string> = {
	"Sourdough.md": "# Sourdough\n\nFeed the starter with rye flour every morning. Bake bread at 250 °C with steam for a crisp crust.",
	"Garden/Tomatoes.md": "Tomatoes need full sun, deep watering twice a week, and a stake once they reach knee height.",
	"Travel/Kyoto trip.md": "Visited [[Fushimi Inari]] at dawn. Kyoto temples, moss gardens and ![[torii.png]] photos.",
	"Fushimi Inari.md": "Shrine in Kyoto with thousands of vermilion torii gates on the mountain trail.",
	"Café notes ü.md": "The espresso machine needs descaling every month; grind beans fine for ristretto.",
	"Pinned.md": "---\nid: my-custom-id\ntags: [x]\n---\nRust borrow checker tips: lifetimes, ownership and moving values into closures.",
};

let vault = "";
let server: ServerProcess | null = null;
const byId = new Map<string, string>();

before(async () => {
	if (skip) return;
	vault = fs.mkdtempSync(path.join(os.tmpdir(), "tephro-obsidian-test-"));
	fs.mkdirSync(path.join(vault, ".obsidian"));
	for (const [rel, text] of Object.entries(NOTES)) {
		fs.mkdirSync(path.dirname(path.join(vault, rel)), { recursive: true });
		fs.writeFileSync(path.join(vault, rel), text);
		byId.set(rel === "Pinned.md" ? "my-custom-id" : fallbackId(rel), rel);
	}
	fs.writeFileSync(path.join(vault, "Travel", "torii.png"), "");
	const model = process.env.TEPHRO_MODEL ?? "";
	server = await ServerProcess.start({ binary: BIN, vault, port: PORT, model, readyTimeoutMs: 120_000 });
});

after(async () => {
	await server?.stop();
	if (vault) fs.rmSync(vault, { recursive: true, force: true });
});

const top = async (q: string, k = 5) => (await server!.client.recall(q, { k })).items;

test("search ranks the matching note first, and every id maps to a file", { skip }, async () => {
	const cases: [string, string][] = [
		["how do I keep my bread starter alive", "Sourdough.md"],
		["watering vegetables in summer", "Garden/Tomatoes.md"],
		["coffee machine maintenance", "Café notes ü.md"],
		["ownership and lifetimes in Rust", "Pinned.md"],
		["red gates shrine", "Fushimi Inari.md"],
	];
	for (const [q, want] of cases) {
		const items = await top(q);
		assert.ok(items.length > 0, `no results for ${q}`);
		for (const it of items) assert.ok(byId.has(it.id), `unmapped id ${it.id} (${it.title})`);
		assert.equal(byId.get(items[0].id), want, `top hit for "${q}"`);
	}
});

test("related notes exclude the note itself", { skip }, async () => {
	const rel = "Travel/Kyoto trip.md";
	const q = `Kyoto trip\n${NOTES[rel]}`;
	const res = await server!.client.recall(q, { k: 10, exclude: [fallbackId(rel)] });
	assert.ok(!res.items.some((it) => byId.get(it.id) === rel), "note itself was returned");
	assert.equal(byId.get(res.items[0].id), "Fushimi Inari.md");
});

test("a note created after start is found", { skip }, async () => {
	fs.writeFileSync(path.join(vault, "Bikes.md"), "Fix a flat bicycle tyre: remove the inner tube, find the puncture, patch it.");
	byId.set(fallbackId("Bikes.md"), "Bikes.md");
	let found = false;
	for (let i = 0; i < 20 && !found; i++) {
		const items = await top("repair a punctured bike tire", 3);
		found = items.length > 0 && byId.get(items[0].id) === "Bikes.md";
		if (!found) await new Promise((r) => setTimeout(r, 300));
	}
	assert.ok(found, "new note not found");
});

test("requests without the launch token are refused", { skip }, async () => {
	await assert.rejects(new TephroClient(PORT, null).health(), (e) => e instanceof TephroError && e.status === 401);
});

test("a second launch on the same port reports port-busy", { skip }, async () => {
	await assert.rejects(
		ServerProcess.start({ binary: BIN, vault, port: PORT, model: "", readyTimeoutMs: 5000, portWaitMs: 1000 }),
		(e) => e instanceof LaunchError && e.kind === "port-busy",
	);
});

test("a start right after a stop waits for the port (plugin reload)", { skip }, async () => {
	const stopping = server!.stop(); // Obsidian does not await onunload
	server = await ServerProcess.start({ binary: BIN, vault, port: PORT, model: "", readyTimeoutMs: 60_000 });
	await stopping;
	assert.ok((await server.client.health()).ok);
	assert.equal(byId.get((await top("red gates shrine", 1))[0].id), "Fushimi Inari.md");
});

test("stopping a launch that is still starting leaves no server behind", { skip }, async () => {
	// A second vault on its own port, so this launch is still indexing when we stop it.
	const big = fs.mkdtempSync(path.join(os.tmpdir(), "tephro-obsidian-big-"));
	fs.mkdirSync(path.join(big, ".obsidian"));
	for (let i = 0; i < 3000; i++) fs.writeFileSync(path.join(big, `n${i}.md`), `Note ${i} about topic ${i % 37} and more words ${i * 7}.`);
	const port = PORT + 2;
	try {
		const sp = ServerProcess.launch({ binary: BIN, vault: big, port, model: "", readyTimeoutMs: 120_000 });
		await new Promise((r) => setTimeout(r, 300));
		await sp.stop();
		await assert.rejects(sp.ready, (e) => e instanceof LaunchError && e.kind === "stopped");
		await new Promise((r) => setTimeout(r, 1500));
		await assert.rejects(new TephroClient(port, null).health(1000), (e) => isConnRefused(e));
		// The interrupted index recovers on the next start.
		const again = await ServerProcess.start({ binary: BIN, vault: big, port, model: "", readyTimeoutMs: 120_000 });
		const hit = (await again.client.recall("Note 1234", { k: 3 })).items[0];
		await again.stop();
		assert.equal(hit?.id, fallbackId("n1234.md"));
	} finally {
		fs.rmSync(big, { recursive: true, force: true });
	}
});

test("a missing binary reports missing-binary", async () => {
	await assert.rejects(
		ServerProcess.start({ binary: path.join(os.tmpdir(), "no-such-tephro-server.exe"), vault: os.tmpdir(), port: PORT + 1, model: "", readyTimeoutMs: 2000 }),
		(e) => e instanceof LaunchError && e.kind === "missing-binary",
	);
});

test("buildServerArgs auto-detects models/ember-v4-q8 and prefers ember-cross-v2.bin over ember-cross.bin", () => {
	const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "tephro-obsidian-args-"));
	try {
		const bin = path.join(tmp, "tephro-server.exe");
		const q8 = path.join(tmp, "models", "ember-v4-q8");
		fs.mkdirSync(q8, { recursive: true });
		fs.writeFileSync(path.join(q8, "model.safetensors"), "");
		fs.writeFileSync(path.join(q8, "ember-cross.bin"), "");
		const argsV1 = buildServerArgs({ vault: tmp, port: 7711, model: "" }, bin, true);
		assert.deepEqual(argsV1, [tmp, "--port", "7711", "--host", "127.0.0.1", "--model", q8, "--ember-cross", path.join(q8, "ember-cross.bin")]);
		fs.writeFileSync(path.join(q8, "ember-cross-v2.bin"), "");
		const argsV2 = buildServerArgs({ vault: tmp, port: 7711, model: "" }, bin, true);
		assert.deepEqual(argsV2, [tmp, "--port", "7711", "--host", "127.0.0.1", "--model", q8, "--ember-cross", path.join(q8, "ember-cross-v2.bin")]);
		const nc = path.join(tmp, "ember-neural-cross-l2.bin");
		const argsNc = buildServerArgs({ vault: tmp, port: 7711, model: "", neuralCross: nc }, bin, true);
		assert.deepEqual(argsNc, [tmp, "--port", "7711", "--host", "127.0.0.1", "--model", q8, "--ember-cross", path.join(q8, "ember-cross-v2.bin"), "--neural-cross", nc]);
	} finally {
		fs.rmSync(tmp, { recursive: true, force: true });
	}
});

test("stop shuts the server down and frees the port", { skip }, async () => {
	await server!.stop();
	assert.equal(server!.running, false);
	await assert.rejects(new TephroClient(PORT, null).health(1000), (e) => isConnRefused(e));
	server = null;
});
