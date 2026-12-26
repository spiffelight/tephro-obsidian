# Tephro for Obsidian

**Find notes by what they mean — not just the exact words you typed.**

Search for *"why is my laptop slow"* and immediately find *"Speeding up my PC"*. Open any note and see its most closely related notes live in the sidebar. Everything runs privately on your own device with zero setup.

![Tephro for Obsidian: search by meaning and live related notes](docs/tephro-obsidian-overview.svg)

---

## Why Tephro?

| | **Tephro** | Typical Obsidian AI Search Plugins |
|---|---|---|
| **Setup** | **Install → Enable → Done** | API keys, billing, Ollama, or Docker |
| **Devices** | **Windows, macOS, Linux, iOS & Android** | Often desktop-only |
| **Model size** | **~8 MB** (one-time download) | 100 MB – 4 GB+ |
| **Speed** | **~13 ms** search · instant reloads | Seconds per query or cloud latency |
| **Privacy** | **100% on-device · read-only on your notes** | Notes sent to third-party APIs |
| **Cost** | **Free forever · no accounts or limits** | Subscription or per-token fees |

---

## Get Started (30 Seconds)

1. Open Obsidian → **Settings → Community plugins → Browse**.
2. Search for **Tephro**, then click **Install** and **Enable**.
3. Wait a few seconds while Tephro downloads its small local search model (~8 MB, one-time) and reads your vault.
4. Click the **magnifier icon** in the left ribbon — you're ready!

Next time you open Obsidian, Tephro loads from its local cache and starts almost instantly.

---

## How to Use It

- **Search by meaning**: Click the magnifier icon in the left ribbon, or run **Tephro: Search memory** from the command palette (`Ctrl+P` / `Cmd+P`). Press `Enter` to open a note, or `Ctrl+Enter` (`Cmd+Enter`) to open it in a new tab.
- **Related notes**: Run **Tephro: Show related notes** to open the side panel. It automatically updates as you switch notes or edit.
- **Status bar**: Shows `Tephro: ready` once indexing finishes (hover to see how many notes are searchable).
- **Offline friendly**: If you enable Tephro while offline, fast keyword search still works immediately. Tap **Download meaning model** in **Settings → Tephro** once you're back online.

---

## Privacy, Network Use & Vault Files

- **Your notes never leave your device.** Tephro has no account, no cloud server, no telemetry, and no paid tiers.
- **Read-only on your notes.** Tephro never creates, modifies, or deletes any of your markdown files.
- **One-time model data download (non-executable).** On first enable, Tephro downloads three static data files (~8.1 MB total) from [Tephro's GitHub release](https://github.com/spiffelight/tephro/releases/tag/v0.6.0):
  - `model.safetensors` (`7.3 MB` quantized word-embedding table)
  - `tokenizer.json` (`668 KB` vocabulary)
  - `ember-cross-v2.bin` (`104 KB` reranker weights)

  Every file is verified against a pinned SHA-256 checksum before saving. The plugin **never** downloads or runs external executables or remote code.
- **Stored cleanly in `.tephro/`.** The cached model and local search index live in a hidden `.tephro/` folder inside your vault (invisible in Obsidian's file explorer). Delete `.tephro/` anytime to rebuild cleanly, and feel free to exclude `.tephro/` from sync tools.

---

## Power Users: Optional External Desktop Server

Most people should leave **Settings → Tephro → How Tephro runs** on **Built-in (Recommended)**.

On desktop (Windows, macOS, Linux), you can optionally switch to **External desktop server** if you:
- have a massive vault (**10,000+ notes**) and want native Rust sub-millisecond speed,
- want Tephro's heavier neural rerankers (`l2` / `l6`), or
- already share your vault with AI tools like Claude Desktop or Cursor via [Tephro MCP](https://github.com/spiffelight/tephro).

To use external server mode: download `tephro-server` from [Tephro's releases](https://github.com/spiffelight/tephro/releases), switch **How Tephro runs** to **External desktop server**, paste the path to `tephro-server`, and click **Restart**. It listens only on `127.0.0.1` with a fresh random access token per launch.

---

## Manual Install

1. Download `main.js`, `manifest.json`, and `styles.css` from [Releases](https://github.com/spiffelight/tephro-obsidian/releases).
2. Place them in `<your vault>/.obsidian/plugins/tephro/`.
3. Open **Settings → Community plugins** and enable **Tephro**.

## Development

```sh
npm install
npm run build        # type-check and bundle to main.js
npm test             # run standalone + mobile-sandbox tests
```

## License

Apache-2.0 — powered by [Tephro](https://github.com/spiffelight/tephro).
