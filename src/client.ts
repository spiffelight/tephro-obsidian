// Minimal HTTP client for an external tephro-server (same API shape as Tephro's sdk/js/index.mjs).
// Node's `http` module is loaded lazily inside `request()` so importing this file never touches
// Node built-ins on Obsidian Mobile (iOS / Android).

let _http: typeof import("http") | null = null;
function getHttp(): typeof import("http") {
	if (!_http) _http = require("http") as typeof import("http");
	return _http;
}

export interface LinkedNote {
	id: string;
	title: string;
}

export interface RecallItem {
	id: string;
	title: string;
	text: string;
	p: number;
	why: string[];
	note_type: string;
	links?: LinkedNote[];
	attachments?: string[];
}

export interface Recall {
	status: "confident" | "ambiguous" | "none";
	turn_id: string;
	items: RecallItem[];
	none_p: number;
	margin: number;
	timing_us: number;
}

export interface RecallOpts {
	k?: number;
	exclude?: string[];
}

export interface SearchBackend {
	recall(query: string, opts?: RecallOpts): Promise<Recall>;
}

export class TephroError extends Error {
	constructor(message: string, readonly status: number) {
		super(message);
	}
}

export class TephroClient implements SearchBackend {
	constructor(
		readonly port: number,
		readonly token: string | null = null,
		readonly host = "127.0.0.1",
	) {}

	private request(method: "GET" | "POST", op: string, body?: unknown, timeoutMs = 15000): Promise<unknown> {
		const http = getHttp();
		const payload = body === undefined ? "" : JSON.stringify(body);
		const headers: Record<string, string | number> = {
			"Content-Type": "application/json",
			"Content-Length": Buffer.byteLength(payload),
		};
		if (this.token) headers["Authorization"] = `Bearer ${this.token}`;
		return new Promise((resolve, reject) => {
			const req = http.request(
				{ host: this.host, port: this.port, path: `/v1/${op}`, method, headers, timeout: timeoutMs },
				(res) => {
					const chunks: Buffer[] = [];
					res.on("data", (c: Buffer) => chunks.push(c));
					res.on("end", () => {
						const text = Buffer.concat(chunks).toString("utf8");
						let data: unknown = null;
						try {
							data = text ? JSON.parse(text) : null;
						} catch {
							data = { error: text };
						}
						const status = res.statusCode ?? 0;
						if (status >= 400) {
							const msg = (data as { error?: string } | null)?.error ?? `HTTP ${status}`;
							reject(new TephroError(`tephro ${op}: ${msg}`, status));
						} else {
							resolve(data);
						}
					});
				},
			);
			req.on("timeout", () => req.destroy(new Error(`tephro ${op}: timed out after ${timeoutMs} ms`)));
			req.on("error", reject);
			req.end(payload);
		});
	}

	health(timeoutMs = 3000): Promise<{ ok: boolean; mode?: string; stats?: Record<string, unknown> }> {
		return this.request("GET", "health", undefined, timeoutMs) as Promise<{ ok: boolean }>;
	}

	recall(query: string, opts: RecallOpts = {}): Promise<Recall> {
		return this.request("POST", "recall", { query, ...opts }) as Promise<Recall>;
	}

	shutdown(): Promise<unknown> {
		return this.request("POST", "shutdown", {}, 3000);
	}
}

/** Node's connection errors: nothing listens on the port yet. */
export function isConnRefused(e: unknown): boolean {
	const code = (e as { code?: string } | null)?.code;
	return code === "ECONNREFUSED" || code === "ECONNRESET";
}
