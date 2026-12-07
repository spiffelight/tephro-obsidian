// Starts and stops a tephro-server child process for one vault. No Obsidian imports here.
import { spawn, ChildProcess } from "child_process";
import { randomBytes } from "crypto";
import * as fs from "fs";
import * as os from "os";
import * as path from "path";
import { TephroClient, TephroError, isConnRefused } from "./client";

export interface LaunchOptions {
	binary: string; // absolute path, or "" to look up `tephro-server` on PATH
	vault: string; // absolute vault folder
	port: number;
	model: string; // optional embedding model folder, "" for Tephro's default lookup
	readyTimeoutMs: number;
	portWaitMs?: number; // how long to wait for a busy port to free up (default 6 s)
	onLog?: (line: string) => void;
}

export class LaunchError extends Error {
	constructor(
		message: string,
		readonly kind: "missing-binary" | "port-busy" | "exited" | "timeout",
	) {
		super(message);
	}
}

export function expandHome(p: string): string {
	return p.startsWith("~") ? path.join(os.homedir(), p.slice(1)) : p;
}

export function defaultBinaryName(): string {
	return process.platform === "win32" ? "tephro-server.exe" : "tephro-server";
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

export class ServerProcess {
	private child: ChildProcess | null = null;
	private tail: string[] = [];
	private exitInfo: string | null = null;
	readonly client: TephroClient;
	/** Lines from stderr that the user should see (e.g. no model found). */
	warnings: string[] = [];

	private constructor(private readonly opts: LaunchOptions, token: string) {
		this.client = new TephroClient(opts.port, token);
	}

	static async start(opts: LaunchOptions): Promise<ServerProcess> {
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

		// A fresh bearer token per launch, so other local programs cannot use this vault's server.
		const token = randomBytes(24).toString("hex");
		const sp = new ServerProcess(opts, token);
		const args = [opts.vault, "--port", String(opts.port), "--host", "127.0.0.1"];
		if (opts.model.trim()) args.push("--model", expandHome(opts.model.trim()));
		// Run from the binary's folder so a `models/` folder unpacked next to it is found.
		const cwd = opts.binary ? path.dirname(binary) : undefined;
		const child = spawn(binary, args, {
			cwd,
			env: { ...process.env, TEPHRO_TOKEN: token },
			stdio: ["ignore", "pipe", "pipe"],
			windowsHide: true,
		});
		sp.child = child;
		const onData = (buf: Buffer) => {
			for (const line of buf.toString("utf8").split(/\r?\n/)) {
				if (!line.trim()) continue;
				sp.tail.push(line);
				if (sp.tail.length > 40) sp.tail.shift();
				if (/hashing embedder|no model at|file watching unavailable/i.test(line)) sp.warnings.push(line);
				opts.onLog?.(line);
			}
		};
		child.stdout?.on("data", onData);
		child.stderr?.on("data", onData);
		const failed: { err: (Error & { code?: string }) | null } = { err: null };
		child.once("error", (e) => (failed.err = e));
		child.once("exit", (code, signal) => {
			sp.exitInfo = `exited with ${signal ?? `code ${code}`}`;
			sp.child = null;
		});

		const deadline = Date.now() + opts.readyTimeoutMs;
		while (Date.now() < deadline) {
			const err = failed.err;
			if (err) {
				sp.child = null;
				if (err.code === "ENOENT") {
					throw new LaunchError(`Could not run ${binary}: file not found.`, "missing-binary");
				}
				throw new LaunchError(`Could not run ${binary}: ${err.message}`, "exited");
			}
			if (sp.exitInfo) {
				throw new LaunchError(`tephro-server ${sp.exitInfo}:\n${sp.tail.slice(-8).join("\n")}`, "exited");
			}
			try {
				await sp.client.health(1500);
				return sp;
			} catch (e) {
				if (e instanceof TephroError) {
					sp.kill();
					throw new LaunchError(`Port ${opts.port} answered with: ${e.message}`, "port-busy");
				}
			}
			await sleep(400);
		}
		sp.kill();
		throw new LaunchError(`tephro-server did not answer within ${opts.readyTimeoutMs / 1000} s.`, "timeout");
	}

	get running(): boolean {
		return this.child !== null;
	}

	logTail(): string {
		return this.tail.join("\n");
	}

	/** Ask the server to flush and exit; force-kill if it has not exited after `graceMs`. */
	async stop(graceMs = 4000): Promise<void> {
		const child = this.child;
		if (!child) return;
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
		if (this.child && this.child.exitCode === null) this.child.kill();
		this.child = null;
	}
}
