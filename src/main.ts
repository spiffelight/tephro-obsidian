import {
	App,
	FileSystemAdapter,
	ItemView,
	Notice,
	Plugin,
	PluginSettingTab,
	Setting,
	SuggestModal,
	TFile,
	WorkspaceLeaf,
	debounce,
} from "obsidian";
import { RecallItem, TephroClient } from "./client";
import { fallbackId } from "./ids";
import { LaunchError, ServerProcess } from "./server";

const RELEASES_URL = "https://github.com/spiffelight/tephro/releases";
const VIEW_RELATED = "tephro-related";

interface TephroSettings {
	binaryPath: string;
	port: number;
	autoStart: boolean;
	modelPath: string;
	token: string; // only for a server you start yourself (auto-start off)
}

const DEFAULTS: TephroSettings = {
	binaryPath: "",
	port: 7711,
	autoStart: true,
	modelPath: "",
	token: "",
};

type Status = "off" | "starting" | "ready" | "error";

export default class TephroPlugin extends Plugin {
	settings: TephroSettings = { ...DEFAULTS };
	server: ServerProcess | null = null;
	status: Status = "off";
	lastError = "";
	private statusEl: HTMLElement | null = null;
	private idMap: Map<string, TFile> | null = null;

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
			id: "restart-server",
			name: "Restart server",
			callback: () => this.restartServer(),
		});
		this.addRibbonIcon("search", "Tephro: search memory", () => new SearchModal(this.app, this).open());

		// Any change to the vault's files can change the id -> file map.
		const invalidate = () => (this.idMap = null);
		this.registerEvent(this.app.vault.on("create", invalidate));
		this.registerEvent(this.app.vault.on("delete", invalidate));
		this.registerEvent(this.app.vault.on("rename", invalidate));
		this.registerEvent(this.app.metadataCache.on("changed", invalidate));

		// Obsidian may quit without awaiting onunload: do not leave the server running.
		this.registerDomEvent(window, "beforeunload", () => this.server?.kill());

		this.app.workspace.onLayoutReady(() => {
			if (this.settings.autoStart) void this.startServer();
		});
	}

	async onunload() {
		await this.stopServer();
	}

	async loadSettings() {
		this.settings = { ...DEFAULTS, ...(await this.loadData()) };
	}

	async saveSettings() {
		await this.saveData(this.settings);
	}

	setStatus(s: Status, detail = "") {
		this.status = s;
		this.lastError = s === "error" ? detail : "";
		const label = { off: "off", starting: "starting…", ready: "ready", error: "error" }[s];
		this.statusEl?.setText(`Tephro: ${label}`);
		this.statusEl?.setAttr("title", detail || `Tephro server ${label}`);
	}

	vaultPath(): string | null {
		const adapter = this.app.vault.adapter;
		return adapter instanceof FileSystemAdapter ? adapter.getBasePath() : null;
	}

	/** Start a server unless one is running or starting; resolves when that launch settles. */
	async startServer(): Promise<void> {
		if (this.server) return this.server.ready.catch(() => {});
		const vault = this.vaultPath();
		if (!vault) {
			this.setStatus("error", "This vault is not on the local file system.");
			return;
		}
		this.setStatus("starting");
		// Keep the launch in `this.server` from the start, so stop, restart and unload reach it
		// even while it is still indexing.
		const sp = ServerProcess.launch({
			binary: this.settings.binaryPath,
			vault,
			port: this.settings.port,
			model: this.settings.modelPath,
			// The first run may download the embedding model and index every note.
			readyTimeoutMs: 180_000,
		});
		this.server = sp;
		try {
			await sp.ready;
			if (this.server !== sp) return; // stopped or replaced meanwhile
			this.setStatus("ready");
			for (const w of sp.warnings) new Notice(`Tephro: ${w}`, 10000);
			this.refreshRelatedViews();
		} catch (e) {
			if (this.server !== sp) return; // a stopped launch is not an error
			this.server = null;
			const msg = (e as Error).message;
			this.setStatus("error", msg);
			this.refreshRelatedViews();
			if (e instanceof LaunchError && e.kind === "missing-binary") {
				new Notice(
					`Tephro: ${msg}\nDownload tephro-server from ${RELEASES_URL} and set its path in Settings → Tephro.`,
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
		this.setStatus("off");
	}

	async restartServer() {
		await this.stopServer();
		if (this.settings.autoStart) await this.startServer();
		else new Notice("Tephro: auto-start is off; the plugin connects to a server you run yourself.");
	}

	/** The client to use, or null (with a notice) when no server is reachable. */
	async client(): Promise<TephroClient | null> {
		if (!this.settings.autoStart) {
			return new TephroClient(this.settings.port, this.settings.token || null);
		}
		const sp = this.server;
		if (sp) await sp.ready.catch(() => {});
		if (sp && sp === this.server && sp.running) return sp.client;
		new Notice(
			this.status === "error"
				? `Tephro is not running: ${this.lastError}`
				: "Tephro is not running. Use the command 'Tephro: Restart server'.",
		);
		return null;
	}

	/** Map a Tephro note id to its file: frontmatter `id`, else the hash of its path. */
	fileFor(item: { id: string; title: string }): TFile | null {
		if (!this.idMap) {
			const map = new Map<string, TFile>();
			for (const f of this.app.vault.getMarkdownFiles()) {
				const fmId = this.app.metadataCache.getFileCache(f)?.frontmatter?.id;
				map.set(typeof fmId === "string" && fmId.trim() ? fmId.trim() : fallbackId(f.path), f);
			}
			this.idMap = map;
		}
		return this.idMap.get(item.id) ?? this.app.metadataCache.getFirstLinkpathDest(item.title, "");
	}

	idOf(file: TFile): string {
		const fmId = this.app.metadataCache.getFileCache(file)?.frontmatter?.id;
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
			this.app.workspace.revealLeaf(existing[0]);
			return;
		}
		const leaf = this.app.workspace.getRightLeaf(false);
		if (!leaf) return;
		await leaf.setViewState({ type: VIEW_RELATED, active: true });
		this.app.workspace.revealLeaf(leaf);
	}

	refreshRelatedViews() {
		for (const leaf of this.app.workspace.getLeavesOfType(VIEW_RELATED)) {
			(leaf.view as RelatedView).refresh();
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
		this.setPlaceholder("Search your vault by meaning…");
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
		await new Promise((r) => setTimeout(r, 200));
		if (my !== this.seq) return this.last;
		const client = await this.plugin.client();
		if (!client) return [];
		try {
			const res = await client.recall(q, { k: 20 });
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
		// Do not pop a notice on every file switch while the managed server is down.
		const managedDown = this.plugin.settings.autoStart && !this.plugin.server?.running;
		const client = managedDown ? null : await this.plugin.client();
		if (my !== this.seq) return;
		root.empty();
		root.addClass("tephro-related");
		const header = root.createDiv({ cls: "tephro-related-header" });
		header.createSpan({ text: file.basename });
		const btn = header.createEl("button", { cls: "clickable-icon", attr: { "aria-label": "Refresh" }, text: "↻" });
		btn.onclick = () => this.refresh();
		if (!client) {
			root.createDiv({
				cls: "tephro-empty",
				text: this.plugin.status === "starting" ? "Tephro is starting…" : `Tephro is not running. ${this.plugin.lastError}`,
			});
			return;
		}
		try {
			const res = await client.recall(query, { k: 10, exclude: [this.plugin.idOf(file)] });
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

class TephroSettingTab extends PluginSettingTab {
	constructor(app: App, private plugin: TephroPlugin) {
		super(app, plugin);
	}

	display() {
		const { containerEl } = this;
		containerEl.empty();
		const s = this.plugin.settings;

		const status = containerEl.createDiv({ cls: "tephro-settings-status" });
		status.createSpan({ text: `Server: ${this.plugin.status}` });
		if (this.plugin.status === "error") status.createDiv({ cls: "tephro-error", text: this.plugin.lastError });

		const help = containerEl.createDiv({ cls: "setting-item-description" });
		help.appendText("Tephro needs the tephro-server program on this computer. Download it from ");
		help.createEl("a", { text: "Tephro's GitHub releases", href: RELEASES_URL });
		help.appendText(". It indexes this vault locally; nothing leaves your computer. Its index lives in the hidden .tephro folder in the vault.");

		new Setting(containerEl)
			.setName("tephro-server path")
			.setDesc("Full path to the tephro-server program. Leave empty to use tephro-server from your PATH.")
			.addText((t) =>
				t
					.setPlaceholder("C:\\Tools\\tephro\\tephro-server.exe")
					.setValue(s.binaryPath)
					.onChange(async (v) => {
						s.binaryPath = v.trim();
						await this.plugin.saveSettings();
					}),
			);

		new Setting(containerEl)
			.setName("Start server automatically")
			.setDesc("Start tephro-server for this vault when Obsidian opens, and stop it on close. Turn off to connect to a server you run yourself.")
			.addToggle((t) =>
				t.setValue(s.autoStart).onChange(async (v) => {
					s.autoStart = v;
					await this.plugin.saveSettings();
					this.display();
				}),
			);

		new Setting(containerEl)
			.setName("Port")
			.setDesc("Local port on 127.0.0.1. Use a different port for each open vault.")
			.addText((t) =>
				t.setValue(String(s.port)).onChange(async (v) => {
					const n = Number(v);
					if (Number.isInteger(n) && n > 0 && n < 65536) {
						s.port = n;
						await this.plugin.saveSettings();
					}
				}),
			);

		if (s.autoStart) {
			new Setting(containerEl)
				.setName("Embedding model folder")
				.setDesc("Optional. Leave empty for Tephro's default model location.")
				.addText((t) =>
					t.setValue(s.modelPath).onChange(async (v) => {
						s.modelPath = v.trim();
						await this.plugin.saveSettings();
					}),
				);
		} else {
			new Setting(containerEl)
				.setName("Token")
				.setDesc("Only if your server was started with TEPHRO_TOKEN set.")
				.addText((t) =>
					t.setValue(s.token).onChange(async (v) => {
						s.token = v.trim();
						await this.plugin.saveSettings();
					}),
				);
		}

		new Setting(containerEl)
			.setName("Apply")
			.setDesc("Restart the server with these settings.")
			.addButton((b) =>
				b.setButtonText("Restart server").onClick(async () => {
					b.setDisabled(true);
					await this.plugin.restartServer();
					this.display();
				}),
			);
	}
}
