import {
	App,
	FileSystemAdapter,
	ItemView,
	Notice,
	Platform,
	Plugin,
	PluginSettingTab,
	Setting,
	SuggestModal,
	TAbstractFile,
	TFile,
	WorkspaceLeaf,
	debounce,
	requestUrl,
} from "obsidian";
import { RecallItem, SearchBackend, TephroClient } from "./client";
import { StaticEmbedder } from "./embedder";
import { EmberCross } from "./ember_cross";
import { fallbackId } from "./ids";
import { LocalTephroEngine, VaultNoteInput } from "./local_engine";
import { VaultBinaryStore, ensureModelBundle } from "./model_store";
import { LaunchError, ServerProcess } from "./server";

const RELEASES_URL = "https://github.com/spiffelight/tephro/releases";
const VIEW_RELATED = "tephro-related";

export type EngineMode = "builtin" | "server";

interface TephroSettings {
	engineMode: EngineMode;
	binaryPath: string;
	port: number;
	autoStart: boolean;
	modelPath: string;
	neuralCrossPath: string;
	token: string; // only for a server you start yourself (auto-start off)
}

const DEFAULTS: TephroSettings = {
	engineMode: "builtin",
	binaryPath: "",
	port: 7711,
	autoStart: true,
	modelPath: "",
	neuralCrossPath: "",
	token: "",
};

type Status = "off" | "starting" | "ready" | "keyword-only" | "error";

export default class TephroPlugin extends Plugin {
	settings: TephroSettings = { ...DEFAULTS };
	server: ServerProcess | null = null;
	localEngine: LocalTephroEngine | null = null;
	status: Status = "off";
	statusDetail = "";
	lastError = "";
	private statusEl: HTMLElement | null = null;
	private idMap: Map<string, TFile> | null = null;
	private builtinBoot: Promise<void> | null = null;
	private bootEpoch = 0;
	private pendingUpdates = new Set<string>();
	private flushUpdates = debounce(() => void this.processPendingUpdates(), 500, true);

	/** Mobile always runs the built-in engine; desktop respects the user's choice. */
	effectiveMode(): EngineMode {
		if (!Platform.isDesktopApp) return "builtin";
		return this.settings.engineMode;
	}

	private vaultStore(): VaultBinaryStore {
		const adapter = this.app.vault.adapter;
		return {
			exists: (p) => adapter.exists(p),
			readBinary: (p) => adapter.readBinary(p),
			writeBinary: (p, data) => adapter.writeBinary(p, data),
			mkdir: async (p) => {
				if (!(await adapter.exists(p))) await adapter.mkdir(p);
			},
		};
	}

	async onload() {
		await this.loadSettings();

		this.statusEl = this.addStatusBarItem();
		this.setStatus("off");

		this.registerView(VIEW_RELATED, (leaf) => new RelatedView(leaf, this));
		this.addSettingTab(new TephroSettingTab(this.app, this));

		this.addCommand({
			id: "search-memory",
			name: "Search memory",
			callback: () => new SearchModal(this.app, this).open(),
		});
		this.addCommand({
			id: "open-related",
			name: "Show related notes",
			callback: () => this.activateRelatedView(),
		});
		this.addCommand({
			id: "refresh-index",
			name: "Refresh index",
			callback: () => void this.refreshIndex(),
		});
		this.addCommand({
			id: "restart-server",
			name: "Restart server",
			callback: () => void this.restartEngine(),
		});
		this.addRibbonIcon("search", "Tephro: search memory", () => new SearchModal(this.app, this).open());

		// Keep id -> file map and built-in index synced as notes change.
		const onFileChanged = (f: TAbstractFile) => {
			this.idMap = null;
			if (this.effectiveMode() === "builtin" && f instanceof TFile && f.extension === "md") {
				this.pendingUpdates.add(f.path);
				this.flushUpdates();
			}
		};
		const onFileDeleted = (f: TAbstractFile) => {
			this.idMap = null;
			if (this.effectiveMode() === "builtin" && f instanceof TFile && f.extension === "md") {
				this.pendingUpdates.delete(f.path);
				this.localEngine?.removePath(f.path);
				this.localEngine?.scheduleCacheSave(this.vaultStore());
				this.updateReadyStatus();
			}
		};
		const onFileRenamed = (f: TAbstractFile, oldPath: string) => {
			this.idMap = null;
			if (this.effectiveMode() === "builtin" && f instanceof TFile && f.extension === "md") {
				this.pendingUpdates.delete(oldPath);
				this.localEngine?.removePath(oldPath);
				this.pendingUpdates.add(f.path);
				this.flushUpdates();
			}
		};

		this.registerEvent(this.app.vault.on("create", onFileChanged));
		this.registerEvent(this.app.vault.on("modify", onFileChanged));
		this.registerEvent(this.app.vault.on("delete", onFileDeleted));
		this.registerEvent(this.app.vault.on("rename", onFileRenamed));
		this.registerEvent(this.app.metadataCache.on("changed", () => (this.idMap = null)));

		// Obsidian may quit without awaiting onunload: do not leave a desktop server running.
		if (Platform.isDesktopApp) {
			this.registerDomEvent(window, "beforeunload", () => this.server?.kill());
		}

		this.app.workspace.onLayoutReady(() => {
			void this.startEngine();
		});
	}

	onunload() {
		this.bootEpoch++;
		this.localEngine?.cancelPendingSave();
		void this.stopServer();
	}

	async loadSettings() {
		const saved = (await this.loadData()) as Partial<TephroSettings> | null;
		this.settings = { ...DEFAULTS, ...saved };
		// Seamless upgrade for existing 0.1.x users who already configured tephro-server:
		// keep them on server mode automatically; all fresh installs default to built-in.
		if (saved && saved.engineMode === undefined) {
			const hadServerConfig = Boolean(saved.binaryPath?.trim()) || saved.autoStart === false;
			this.settings.engineMode = hadServerConfig ? "server" : "builtin";
		}
	}

	async saveSettings() {
		await this.saveData(this.settings);
	}

	setStatus(s: Status, detail = "") {
		this.status = s;
		this.statusDetail = detail;
		this.lastError = s === "error" ? detail : "";
		const shortLabel: Record<Status, string> = {
			off: "off",
			starting: detail || "setting up…",
			ready: "ready",
			"keyword-only": "ready (keyword mode)",
			error: "needs attention",
		};
		this.statusEl?.setText(`Tephro: ${shortLabel[s]}`);
		this.statusEl?.setAttr("title", detail || `Tephro ${shortLabel[s]}`);
	}

	private updateReadyStatus() {
		if (this.effectiveMode() !== "builtin" || !this.localEngine) return;
		const n = this.localEngine.noteCount;
		const noun = n === 1 ? "note" : "notes";
		if (this.localEngine.hasSemanticModel) {
			this.setStatus("ready", `${n} ${noun} searchable (built-in)`);
		} else {
			this.setStatus("keyword-only", `${n} ${noun} searchable by keywords (offline — meaning model not downloaded yet)`);
		}
	}

	vaultPath(): string | null {
		const adapter = this.app.vault.adapter;
		return adapter instanceof FileSystemAdapter ? adapter.getBasePath() : null;
	}

	async startEngine(): Promise<void> {
		if (this.effectiveMode() === "builtin") {
			await this.startBuiltin(false);
		} else if (this.settings.autoStart) {
			await this.startServer();
		} else {
			this.setStatus("ready", `Connected to your server on port ${this.settings.port}`);
		}
	}

	async restartEngine(): Promise<void> {
		this.bootEpoch++;
		this.localEngine?.cancelPendingSave();
		await this.stopServer();
		this.localEngine = null;
		this.builtinBoot = null;
		await this.startEngine();
	}

	async refreshIndex(): Promise<void> {
		if (this.effectiveMode() === "builtin") {
			await this.startBuiltin(true);
			new Notice(`Tephro: refreshed ${this.localEngine?.noteCount ?? 0} notes.`);
		} else {
			await this.restartServer();
		}
	}

	/** Start (or rebuild) the zero-setup built-in engine. Works on Desktop, iOS, and Android. */
	async startBuiltin(forceRebuild = false): Promise<void> {
		if (this.builtinBoot && !forceRebuild) return this.builtinBoot;
		const myEpoch = ++this.bootEpoch;
		const boot = (async () => {
			await this.stopServer();
			if (myEpoch !== this.bootEpoch) return;

			const engine = this.localEngine ?? new LocalTephroEngine();
			this.localEngine = engine;
			const store = this.vaultStore();

			// Step 1: Ensure the one-time 8 MB local search model is cached (non-executable data, SHA-256 verified).
			if (!engine.hasSemanticModel) {
				this.setStatus("starting", "setting up local model…");
				try {
					const bundle = await ensureModelBundle(
						store,
						async (url) => {
							const res = await requestUrl({ url, method: "GET" });
							if (res.status >= 400) throw new Error(`HTTP ${res.status}`);
							return res.arrayBuffer;
						},
						(msg) => {
							if (myEpoch === this.bootEpoch) this.setStatus("starting", msg);
						},
					);
					if (myEpoch !== this.bootEpoch) return;
					const embedder = StaticEmbedder.fromBytes(bundle.safetensors, bundle.tokenizerJson);
					const cross = bundle.crossWeights ? EmberCross.fromBytes(bundle.crossWeights, embedder.vocab) : null;
					engine.setModels(embedder, cross);
					if (bundle.downloaded) {
						new Notice("Tephro: local search model downloaded (8 MB). Everything stays on your device.", 6000);
					}
				} catch (e) {
					if (myEpoch !== this.bootEpoch) return;
					// Never fail completely when offline: keyword search still works immediately.
					new Notice(
						`Tephro couldn't download the meaning model right now (${(e as Error).message}). Keyword search still works — retry anytime in Settings → Tephro.`,
						9000,
					);
				}
			}

			// Step 2: Index vault notes (incremental cache makes subsequent starts near-instant).
			const mdFiles = this.app.vault.getMarkdownFiles();
			const inputs: VaultNoteInput[] = mdFiles.map((f) => ({
				path: f.path,
				basename: f.basename,
				mtime: f.stat.mtime,
				read: () => this.app.vault.cachedRead(f),
			}));

			this.setStatus("starting", `reading notes (0/${inputs.length})…`);
			await engine.syncVault(
				inputs,
				store,
				(done, total) => {
					if (myEpoch === this.bootEpoch && done < total) {
						this.setStatus("starting", `reading notes (${done}/${total})…`);
					}
				},
				forceRebuild,
			);
			if (myEpoch !== this.bootEpoch) return;
			this.updateReadyStatus();
			this.refreshRelatedViews();
		})();

		this.builtinBoot = boot;
		try {
			await boot;
		} finally {
			if (this.builtinBoot === boot) this.builtinBoot = null;
		}
	}

	private async processPendingUpdates(): Promise<void> {
		if (!this.localEngine || this.effectiveMode() !== "builtin") return;
		const paths = Array.from(this.pendingUpdates);
		this.pendingUpdates.clear();
		for (const p of paths) {
			const af = this.app.vault.getAbstractFileByPath(p);
			if (af instanceof TFile && af.extension === "md") {
				try {
					const raw = await this.app.vault.cachedRead(af);
					this.localEngine.upsertRaw(af.path, af.basename, af.stat.mtime, raw);
				} catch {
					// Ignore transient read errors while a file is being saved.
				}
			}
		}
		this.localEngine.scheduleCacheSave(this.vaultStore());
		this.updateReadyStatus();
	}

	/** Start an external desktop tephro-server (only used in External Server mode). */
	async startServer(): Promise<void> {
		if (!Platform.isDesktopApp) return;
		if (this.server) return this.server.ready.catch(() => {});
		const vault = this.vaultPath();
		if (!vault) {
			this.setStatus("error", "This vault is not on the local file system.");
			return;
		}
		this.setStatus("starting", "starting desktop server…");
		const sp = ServerProcess.launch({
			binary: this.settings.binaryPath,
			vault,
			port: this.settings.port,
			model: this.settings.modelPath,
			neuralCross: this.settings.neuralCrossPath,
			readyTimeoutMs: 180_000,
		});
		this.server = sp;
		try {
			await sp.ready;
			if (this.server !== sp) return;
			this.setStatus("ready", `Desktop server running on port ${this.settings.port}`);
			for (const w of sp.warnings) new Notice(`Tephro: ${w}`, 10000);
			this.refreshRelatedViews();
		} catch (e) {
			if (this.server !== sp) return;
			this.server = null;
			const msg = (e as Error).message;
			this.setStatus("error", msg);
			this.refreshRelatedViews();
			if (e instanceof LaunchError && e.kind === "missing-binary") {
				new Notice(
					`Tephro: ${msg}\nSwitch back to Built-in mode in Settings → Tephro (no setup needed), or download tephro-server from ${RELEASES_URL}.`,
					15000,
				);
			} else {
				new Notice(`Tephro: ${msg}`, 10000);
			}
		}
	}

	async stopServer() {
		const s = this.server;
		this.server = null;
		if (s) await s.stop();
		if (this.effectiveMode() === "server") this.setStatus("off");
	}

	async restartServer() {
		if (this.effectiveMode() === "builtin") {
			await this.refreshIndex();
			return;
		}
		await this.stopServer();
		if (this.settings.autoStart) await this.startServer();
		else new Notice("Tephro: auto-start is off; the plugin connects to a server you run yourself.");
	}

	/** Unified search backend for SearchModal and RelatedView (Built-in or External Server). */
	async backend(silent = false): Promise<SearchBackend | null> {
		if (this.effectiveMode() === "builtin") {
			if (this.builtinBoot) await this.builtinBoot.catch(() => {});
			if (this.localEngine) {
				const eng = this.localEngine;
				return { recall: async (q, opts) => eng.recall(q, opts) };
			}
			if (!silent) new Notice("Tephro is still getting ready. Try again in a moment.");
			return null;
		}
		if (!this.settings.autoStart) {
			return new TephroClient(this.settings.port, this.settings.token || null);
		}
		const sp = this.server;
		if (sp) await sp.ready.catch(() => {});
		if (sp && sp === this.server && sp.running) return sp.client;
		if (!silent) {
			new Notice(
				this.status === "error"
					? `Tephro server isn't running: ${this.lastError}`
					: "Tephro server isn't running. Open Settings → Tephro to restart it or switch to Built-in mode.",
			);
		}
		return null;
	}

	/** Map a Tephro note id to its file: frontmatter `id`, else the hash of its path. */
	fileFor(item: { id: string; title: string }): TFile | null {
		if (!this.idMap) {
			const map = new Map<string, TFile>();
			for (const f of this.app.vault.getMarkdownFiles()) map.set(this.idOf(f), f);
			this.idMap = map;
		}
		return this.idMap.get(item.id) ?? this.app.metadataCache.getFirstLinkpathDest(item.title, "");
	}

	idOf(file: TFile): string {
		const fmId: unknown = this.app.metadataCache.getFileCache(file)?.frontmatter?.id;
		return typeof fmId === "string" && fmId.trim() ? fmId.trim() : fallbackId(file.path);
	}

	async openItem(item: RecallItem, newLeaf = false) {
		const file = this.fileFor(item);
		if (!file) {
			new Notice(`Tephro: no file found for "${item.title}".`);
			return;
		}
		await this.app.workspace.getLeaf(newLeaf).openFile(file);
	}

	async activateRelatedView() {
		const existing = this.app.workspace.getLeavesOfType(VIEW_RELATED);
		if (existing.length) {
			await this.app.workspace.revealLeaf(existing[0]);
			return;
		}
		const leaf = this.app.workspace.getRightLeaf(false);
		if (!leaf) return;
		await leaf.setViewState({ type: VIEW_RELATED, active: true });
		await this.app.workspace.revealLeaf(leaf);
	}

	refreshRelatedViews() {
		for (const leaf of this.app.workspace.getLeavesOfType(VIEW_RELATED)) {
			void (leaf.view as RelatedView).refresh();
		}
	}
}

/** The matched passage without the title Tephro prefixes it with (or a `# Title` heading). */
function snippetOf(item: RecallItem): string {
	let s = item.text.replace(/\s+/g, " ").trim();
	const title = item.title.trim().toLowerCase();
	for (const prefix of [title, `# ${title}`]) {
		if (title && s.toLowerCase().startsWith(prefix)) s = s.slice(prefix.length).trim();
	}
	return s;
}

function renderItem(el: HTMLElement, item: RecallItem, file: TFile | null) {
	el.addClass("tephro-result");
	const head = el.createDiv({ cls: "tephro-result-head" });
	head.createSpan({ cls: "tephro-result-title", text: file?.basename ?? item.title });
	const pct = Math.round(item.p * 100);
	if (pct < 1) el.addClass("tephro-weak");
	head.createSpan({ cls: "tephro-result-score", text: pct < 1 ? "<1%" : `${pct}%` });
	if (file && file.parent && file.parent.path !== "/") {
		el.createDiv({ cls: "tephro-result-path", text: file.parent.path });
	}
	const snippet = snippetOf(item);
	if (snippet) el.createDiv({ cls: "tephro-result-snippet", text: snippet.length > 220 ? snippet.slice(0, 220) + "…" : snippet });
}

class SearchModal extends SuggestModal<RecallItem> {
	private seq = 0;
	private last: RecallItem[] = [];

	constructor(app: App, private plugin: TephroPlugin) {
		super(app);
		this.setPlaceholder("Search your notes by meaning…");
		this.emptyStateText = "No matching notes.";
		this.setInstructions([
			{ command: "↵", purpose: "open" },
			{ command: "ctrl ↵", purpose: "open in new tab" },
			{ command: "esc", purpose: "close" },
		]);
	}

	async getSuggestions(query: string): Promise<RecallItem[]> {
		const q = query.trim();
		const my = ++this.seq;
		if (!q) return (this.last = []);
		await new Promise((r) => window.setTimeout(r, 140));
		if (my !== this.seq) return this.last;
		if (this.plugin.status === "starting") {
			this.emptyStateText = `Tephro is still getting ready (${this.plugin.statusDetail || "setting up"})…`;
		}
		const backend = await this.plugin.backend();
		if (!backend) return [];
		try {
			const res = await backend.recall(q, { k: 20 });
			this.emptyStateText = "No matching notes.";
			if (my === this.seq) this.last = res.items;
			return this.last;
		} catch (e) {
			this.emptyStateText = `Tephro: ${(e as Error).message}`;
			return [];
		}
	}

	renderSuggestion(item: RecallItem, el: HTMLElement) {
		renderItem(el, item, this.plugin.fileFor(item));
	}

	onChooseSuggestion(item: RecallItem, evt: MouseEvent | KeyboardEvent) {
		void this.plugin.openItem(item, evt.ctrlKey || evt.metaKey);
	}
}

class RelatedView extends ItemView {
	private seq = 0;
	private forPath: string | null = null;
	private scheduleRefresh = debounce(() => this.refresh(), 600, true);

	constructor(leaf: WorkspaceLeaf, private plugin: TephroPlugin) {
		super(leaf);
	}

	getViewType() {
		return VIEW_RELATED;
	}
	getDisplayText() {
		return "Related notes";
	}
	getIcon() {
		return "network";
	}

	async onOpen() {
		this.registerEvent(this.app.workspace.on("file-open", () => this.scheduleRefresh()));
		this.registerEvent(
			this.app.vault.on("modify", (f) => {
				if (f.path === this.forPath) this.scheduleRefresh();
			}),
		);
		await this.refresh();
	}

	async refresh() {
		const root = this.containerEl.children[1] as HTMLElement;
		const file = this.app.workspace.getActiveFile();
		const my = ++this.seq;
		if (!file || file.extension !== "md") {
			this.forPath = null;
			root.empty();
			root.createDiv({ cls: "tephro-empty", text: "Open a note to see related notes." });
			return;
		}
		this.forPath = file.path;
		const body = await this.app.vault.cachedRead(file);
		const text = body.replace(/^---\r?\n[\s\S]*?\r?\n---\r?\n?/, "").slice(0, 1500);
		const query = `${file.basename}\n${text}`;

		// Do not pop a notice on every file switch while setting up or while the server is down.
		const notReady =
			this.plugin.status === "starting" ||
			(this.plugin.effectiveMode() === "server" && this.plugin.settings.autoStart && !this.plugin.server?.running);
		const backend = notReady ? null : await this.plugin.backend(true);
		if (my !== this.seq) return;
		root.empty();
		root.addClass("tephro-related");
		const header = root.createDiv({ cls: "tephro-related-header" });
		header.createSpan({ text: file.basename });
		const btn = header.createEl("button", { cls: "clickable-icon", attr: { "aria-label": "Refresh" }, text: "↻" });
		btn.onclick = () => this.refresh();
		if (!backend) {
			root.createDiv({
				cls: "tephro-empty",
				text:
					this.plugin.status === "starting"
						? `Tephro is getting ready (${this.plugin.statusDetail || "setting up"})…`
						: `Tephro is not running. ${this.plugin.lastError}`,
			});
			return;
		}
		try {
			const res = await backend.recall(query, { k: 10, exclude: [this.plugin.idOf(file)] });
			if (my !== this.seq) return;
			const items = res.items.filter((it) => this.plugin.fileFor(it)?.path !== file.path);
			if (!items.length) {
				root.createDiv({ cls: "tephro-empty", text: "No related notes found." });
				return;
			}
			const list = root.createDiv({ cls: "tephro-list" });
			for (const item of items) {
				const el = list.createDiv();
				renderItem(el, item, this.plugin.fileFor(item));
				el.onclick = (evt) => void this.plugin.openItem(item, evt.ctrlKey || evt.metaKey);
			}
		} catch (e) {
			if (my !== this.seq) return;
			root.createDiv({ cls: "tephro-empty", text: `Tephro: ${(e as Error).message}` });
		}
	}
}

const BINARY_PLACEHOLDER = "C:\\Tools\\tephro\\tephro-server.exe";

function portError(n: number): string | void {
	if (!Number.isInteger(n) || n < 1 || n > 65535) return "Enter a port from 1 to 65535.";
}

class TephroSettingTab extends PluginSettingTab {
	constructor(app: App, private plugin: TephroPlugin) {
		super(app, plugin);
	}

	private friendlyStatus(): { badge: string; detail: string; cls: string } {
		const p = this.plugin;
		if (p.status === "ready") {
			return {
				badge: "Ready",
				detail: p.statusDetail || "Tephro is ready to search your notes.",
				cls: "is-ready",
			};
		}
		if (p.status === "keyword-only") {
			return {
				badge: "Ready (keyword mode)",
				detail: p.statusDetail || "Offline right now — keyword search works, and meaning search will activate once you download the 8 MB model.",
				cls: "is-warn",
			};
		}
		if (p.status === "starting") {
			return {
				badge: "Setting up…",
				detail: p.statusDetail || "Preparing your notes for search…",
				cls: "is-busy",
			};
		}
		if (p.status === "error") {
			return {
				badge: "Needs attention",
				detail: p.lastError || "Something went wrong starting Tephro.",
				cls: "is-error",
			};
		}
		return { badge: "Off", detail: "Tephro is currently paused.", cls: "" };
	}

	display() {
		const { containerEl } = this;
		containerEl.empty();
		const s = this.plugin.settings;
		const mode = this.plugin.effectiveMode();

		// 1. Friendly, plain-English status card — all most users ever need to see.
		const st = this.friendlyStatus();
		const card = containerEl.createDiv({ cls: `tephro-status-card ${st.cls}` });
		const titleRow = card.createDiv({ cls: "tephro-status-row" });
		titleRow.createSpan({ cls: "tephro-status-dot" });
		titleRow.createSpan({ cls: "tephro-status-badge", text: st.badge });
		card.createDiv({ cls: "tephro-status-detail", text: st.detail });
		card.createDiv({
			cls: "tephro-status-privacy",
			text: "Everything runs locally on your device. Your notes are never uploaded, and Tephro never edits your files.",
		});

		// 2. Simple primary controls for Built-in mode.
		if (mode === "builtin") {
			const refreshSetting = new Setting(containerEl)
				.setName("Refresh search index")
				.setDesc("Tephro updates automatically as you write. Click this only if you want to re-read every note from scratch.");
			if (this.plugin.status === "keyword-only") {
				refreshSetting.addButton((b) =>
					b
						.setButtonText("Download meaning model")
						.setCta()
						.onClick(async () => {
							b.setDisabled(true);
							await this.plugin.startBuiltin(true);
							this.display();
						}),
				);
			}
			refreshSetting.addButton((b) =>
				b.setButtonText("Refresh").onClick(async () => {
					b.setDisabled(true);
					await this.plugin.refreshIndex();
					this.display();
				}),
			);
		}

		// 3. Optional power-user mode switcher — visible everywhere, with a clear note on mobile.
		new Setting(containerEl).setName("Power users (optional)").setHeading();

		const isDesktop = Platform.isDesktopApp;
		new Setting(containerEl)
			.setName("How Tephro runs")
			.setDesc(
				isDesktop
					? "Leave this on Built-in — it works right away with no extra setup. Only switch to External desktop server if you have 10,000+ notes, want Tephro's heaviest neural reranker, or share this vault with AI tools like Claude or Cursor."
					: "On phones and tablets, Tephro always runs in Built-in mode. External desktop server is only available on Windows, macOS, and Linux.",
			)
			.addDropdown((d) => {
				d.addOption("builtin", "Built-in (Recommended — works right away)")
					.addOption("server", "External desktop server (Desktop only)")
					.setValue(isDesktop ? s.engineMode : "builtin")
					.setDisabled(!isDesktop)
					.onChange(async (val) => {
						s.engineMode = val === "server" ? "server" : "builtin";
						await this.plugin.saveSettings();
						await this.plugin.restartEngine();
						this.display();
					});
			});

		// Only show server controls on desktop when the user intentionally picks External desktop server.
		if (isDesktop && s.engineMode === "server") {
				const serverNote = containerEl.createDiv({ cls: "setting-item-description tephro-server-note" });
				serverNote.appendText("External server mode needs the separate tephro-server program from ");
				serverNote.createEl("a", { text: "Tephro's GitHub releases", href: RELEASES_URL });
				serverNote.appendText(". Not sure? Switch back to Built-in above — no extra download needed.");

				new Setting(containerEl)
					.setName("Server program path")
					.setDesc("Full path to tephro-server on your computer. Leave empty if tephro-server is already on your PATH.")
					.addText((t) =>
						t
							.setPlaceholder(BINARY_PLACEHOLDER)
							.setValue(s.binaryPath)
							.onChange(async (v) => {
								s.binaryPath = v.trim();
								await this.plugin.saveSettings();
							}),
					);

				new Setting(containerEl)
					.setName("Start server automatically")
					.setDesc("Start tephro-server when this vault opens and close it when Obsidian quits. Turn off only if you run tephro-server yourself.")
					.addToggle((t) =>
						t.setValue(s.autoStart).onChange(async (v) => {
							s.autoStart = v;
							await this.plugin.saveSettings();
							this.display();
						}),
					);

				new Setting(containerEl)
					.setName("Local port")
					.setDesc("Port on your own computer (127.0.0.1). Pick a different number if you open two vaults at once.")
					.addText((t) =>
						t.setValue(String(s.port)).onChange(async (v) => {
							const n = Number(v);
							if (!portError(n)) {
								s.port = n;
								await this.plugin.saveSettings();
							}
						}),
					);

				if (s.autoStart) {
					new Setting(containerEl)
						.setName("Custom model folder (optional)")
						.setDesc("Leave empty to use Tephro's default local model automatically.")
						.addText((t) =>
							t.setValue(s.modelPath).onChange(async (v) => {
								s.modelPath = v.trim();
								await this.plugin.saveSettings();
							}),
						);

					new Setting(containerEl)
						.setName("Extra accuracy reranker (optional)")
						.setDesc("Leave empty for default speed, or enter l2 (fast, 16 MB), l6 (highest accuracy, 23 MB), or a local model path.")
						.addText((t) =>
							t.setValue(s.neuralCrossPath).onChange(async (v) => {
								s.neuralCrossPath = v.trim();
								await this.plugin.saveSettings();
							}),
						);
				} else {
					new Setting(containerEl)
						.setName("Access token (optional)")
						.setDesc("Only needed if you started tephro-server with a TEPHRO_TOKEN password.")
						.addText((t) =>
							t.setValue(s.token).onChange(async (v) => {
								s.token = v.trim();
								await this.plugin.saveSettings();
							}),
						);
				}

				new Setting(containerEl)
					.setName("Apply and restart server")
					.setDesc("Restart tephro-server with the settings above.")
					.addButton((b) =>
						b
							.setButtonText("Restart")
							.setCta()
							.onClick(async () => {
								b.setDisabled(true);
								await this.plugin.restartServer();
								b.setDisabled(false);
								this.display();
							}),
					);
		}
	}
}
