// Starts and stops a desktop tephro-server child process for one vault. No Obsidian imports here.
// All Node built-ins are required lazily so importing this module on Obsidian Mobile never crashes.
import type { ChildProcess } from "child_process";
import { TephroClient, TephroError, isConnRefused } from "./client";

interface NodeMods {
	cp: typeof import("child_process");
	crypto: typeof import("crypto");
	fs: typeof import("fs");
	os: typeof import("os");
	path: typeof import("path");
}

let _mods: NodeMods | null = null;
function nodeMods(): NodeMods {
	if (!_mods) {
		_mods = {
			cp: require("child_process") as typeof import("child_process"),
			crypto: require("crypto") as typeof import("crypto"),
			fs: require("fs") as typeof import("fs"),
			os: require("os") as typeof import("os"),
			path: require("path") as typeof import("path"),
		};
	}
	return _mods;
}

export interface LaunchOptions {
	binary: string; // absolute path, or "" to look up `tephro-server` on PATH
	vault: string; // absolute vault folder
	port: number;
	model: string; // optional embedding model folder, "" for Tephro's default lookup
	neuralCross?: string; // optional EMBX0003 neural cross-encoder binary path, "" to disable
	readyTimeoutMs: number;
	portWaitMs?: number; // how long to wait for a busy port to free up (default 6 s)
	onLog?: (line: string) => void;
}

export class LaunchError extends Error {
	constructor(
		message: string,
		readonly kind: "missing-binary" | "port-busy" | "exited" | "timeout" | "stopped",
	) {
		super(message);
	}
}

export function expandHome(p: string): string {
	const { os, path } = nodeMods();
	return p.startsWith("~") ? path.join(os.homedir(), p.slice(1)) : p;
}

export function defaultBinaryName(): string {
	return process.platform === "win32" ? "tephro-server.exe" : "tephro-server";
}

/**
 * Build CLI arguments for tephro-server.
 * When `model` is empty and a bundled `models/ember-v4-q8` or `models/ember-v4` folder sits next to
 * the binary, select it automatically. Whenever the selected model folder contains `ember-cross-v2.bin`
 * or `ember-cross.bin`, pass `--ember-cross` automatically (preferring v2) for higher recall with
 * negligible latency overhead.
 */
export function buildServerArgs(
	opts: Pick<LaunchOptions, "vault" | "port" | "model" | "neuralCross">,
	binary: string,
	hasExplicitBinary: boolean,
): string[] {
	const { fs, path } = nodeMods();
	const args = [opts.vault, "--port", String(opts.port), "--host", "127.0.0.1"];
	let modelDir = opts.model.trim() ? expandHome(opts.model.trim()) : "";
	if (!modelDir && hasExplicitBinary) {
		const binDir = path.dirname(binary);
		for (const candidate of ["ember-v4-q8", "ember-v4"]) {
			const dir = path.join(binDir, "models", candidate);
			if (fs.existsSync(path.join(dir, "model.safetensors"))) {
				modelDir = dir;
				break;
			}
		}
	}
	if (modelDir) {
		args.push("--model", modelDir);
		for (const crossFile of ["ember-cross-v2.bin", "ember-cross.bin"]) {
			const crossPath = path.join(modelDir, crossFile);
			if (fs.existsSync(crossPath)) {
				args.push("--ember-cross", crossPath);
				break;
			}
		}
	}
	const neuralCross = opts.neuralCross?.trim() ? expandHome(opts.neuralCross.trim()) : "";
	if (neuralCross) {
		args.push("--neural-cross", neuralCross);
	}
	return args;
}

const sleep = (ms: number) =>
	new Promise<void>((r) => {
		if (typeof window !== "undefined" && typeof window.setTimeout === "function") {
			window.setTimeout(r, ms);
		} else {
			setTimeout(r, ms);
		}
	});

/**
 * One launch of tephro-server. `launch` returns at once; `ready` settles when the server
 * answers (or the launch fails). `stop` and `kill` work at any point, also while starting,
 * so a launch that is no longer wanted never leaves a server running.
 */
export class ServerProcess {
	private child: ChildProcess | null = null;
	private tail: string[] = [];
	private exitInfo: string | null = null;
	private stopped = false;
	private isReady = false;
	readonly client: TephroClient;
	readonly ready: Promise<void>;
	/** Lines from stderr that the user should see (e.g. no model found). */
	warnings: string[] = [];

	private constructor(private readonly opts: LaunchOptions) {
		const { crypto } = nodeMods();
		// A fresh bearer token per launch, so other local programs cannot use this vault's server.
		this.client = new TephroClient(opts.port, crypto.randomBytes(24).toString("hex"));
		this.ready = this.boot();
		this.ready.catch(() => {}); // callers that never await `ready` must not see an unhandled rejection
	}

	static launch(opts: LaunchOptions): ServerProcess {
		return new ServerProcess(opts);
	}

	static async start(opts: LaunchOptions): Promise<ServerProcess> {
		const sp = ServerProcess.launch(opts);
		await sp.ready;
		return sp;
	}

	private checkStopped() {
		if (this.stopped) throw new LaunchError("The launch was stopped.", "stopped");
	}

	private async boot(): Promise<void> {
		const { cp, fs, path } = nodeMods();
		const opts = this.opts;
		const binary = opts.binary ? expandHome(opts.binary.trim()) : defaultBinaryName();
		if (opts.binary && !fs.existsSync(binary)) {
			throw new LaunchError(`tephro-server not found at ${binary}`, "missing-binary");
		}

		// Refuse to share the port with any other server: we could not tell which vault it serves.
		// Wait a little first: a server this plugin stopped a moment ago (plugin reload, restart)
		// may still be flushing its index.
		const probe = new TephroClient(opts.port, null);
		const freeBy = Date.now() + (opts.portWaitMs ?? 6000);
		for (;;) {
			this.checkStopped();
			let busy: string;
			try {
				await probe.health(1500);
				busy = "another Tephro server";
			} catch (e) {
				if (isConnRefused(e)) break;
				busy = e instanceof TephroError ? "another Tephro server" : `another program (${(e as Error).message})`;
			}
			if (Date.now() >= freeBy) {
				throw new LaunchError(`Port ${opts.port} is already in use by ${busy}.`, "port-busy");
			}
			await sleep(300);
		}
		this.checkStopped();

		const args = buildServerArgs(opts, binary, Boolean(opts.binary.trim()));
		// Run from the binary's folder so a `models/` folder unpacked next to it is found.
		const cwd = opts.binary ? path.dirname(binary) : undefined;
		const child = cp.spawn(binary, args, {
			cwd,
			env: { ...process.env, TEPHRO_TOKEN: this.client.token ?? "" },
			stdio: ["ignore", "pipe", "pipe"],
			windowsHide: true,
		});
		this.child = child;
		const onData = (buf: Buffer) => {
			for (const line of buf.toString("utf8").split(/\r?\n/)) {
				if (!line.trim()) continue;
				this.tail.push(line);
				if (this.tail.length > 40) this.tail.shift();
				if (/hashing embedder|no model at|file watching unavailable/i.test(line)) this.warnings.push(line);
				opts.onLog?.(line);
			}
		};
		child.stdout?.on("data", onData);
		child.stderr?.on("data", onData);
		const failed: { err: (Error & { code?: string }) | null } = { err: null };
		child.once("error", (e) => (failed.err = e));
		child.once("exit", (code, signal) => {
			this.exitInfo = `exited with ${signal ?? `code ${code}`}`;
			if (this.child === child) this.child = null;
		});

		const deadline = Date.now() + opts.readyTimeoutMs;
		while (Date.now() < deadline) {
			this.checkStopped();
			const err = failed.err;
			if (err) {
				this.child = null;
				if (err.code === "ENOENT") {
					throw new LaunchError(`Could not run ${binary}: file not found.`, "missing-binary");
				}
				throw new LaunchError(`Could not run ${binary}: ${err.message}`, "exited");
			}
			if (this.exitInfo) {
				throw new LaunchError(`tephro-server ${this.exitInfo}:\n${this.tail.slice(-8).join("\n")}`, "exited");
			}
			try {
				await this.client.health(1500);
				this.checkStopped();
				this.isReady = true;
				return;
			} catch (e) {
				if (e instanceof LaunchError) throw e;
				if (e instanceof TephroError) {
					this.kill();
					throw new LaunchError(`Port ${opts.port} answered with: ${e.message}`, "port-busy");
				}
			}
			await sleep(400);
		}
		this.kill();
		throw new LaunchError(`tephro-server did not answer within ${opts.readyTimeoutMs / 1000} s.`, "timeout");
	}

	/** The server answers requests. */
	get running(): boolean {
		return this.isReady && this.child !== null;
	}

	logTail(): string {
		return this.tail.join("\n");
	}

	/**
	 * Ask a ready server to flush and exit; force-kill if it has not exited after `graceMs`.
	 * A server that is still starting is killed at once (its index is rebuilt from the notes).
	 */
	async stop(graceMs = 4000): Promise<void> {
		this.stopped = true;
		const child = this.child;
		if (!child) return;
		if (!this.isReady) {
			this.kill();
			return;
		}
		const exited = new Promise<void>((r) => child.once("exit", () => r()));
		try {
			await this.client.shutdown();
		} catch {
			// Fall through to kill.
		}
		await Promise.race([exited, sleep(graceMs)]);
		this.kill();
	}

	/** Immediate kill, for app quit where async work may not finish. */
	kill(): void {
		this.stopped = true;
		this.isReady = false;
		if (this.child && this.child.exitCode === null) this.child.kill();
		this.child = null;
	}
}
