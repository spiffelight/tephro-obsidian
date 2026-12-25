# Tephro for Obsidian

Find notes by what they mean, not just the exact words you typed. Search for *"why is my laptop slow"*
and find your note *"Speeding up my PC"*.

- **Works right out of the box** — install, enable, and start searching. No terminal, no extra programs, no accounts, no API keys.
- **Desktop and mobile** — runs natively inside Obsidian on Windows, macOS, Linux, iOS, and Android.
- **100% private** — everything runs locally on your device. Your notes are never uploaded, and Tephro never edits or deletes them.
- **Search by meaning** — click the magnifier icon in the left ribbon (or run **Tephro: Search memory**).
- **Related notes** — open the **Related notes** side panel to see notes about the same topic as the one you are reading.

## Get started

1. In Obsidian, open **Settings → Community plugins → Browse**, search for **Tephro**, and click **Install** then **Enable**.
2. Wait a few seconds while Tephro downloads its small local search model (~8 MB, one-time only) and reads your notes.
3. Click the magnifier icon in the left ribbon — you're ready!

That's it. Next time you open Obsidian, Tephro reuses its local cache and starts almost instantly.

## Use it

- **Search**: click the magnifier icon, or run **Tephro: Search memory** from the command palette (`Ctrl+P` / `Cmd+P`). Press `Enter` to open a note, or `Ctrl+Enter` (`Cmd+Enter`) to open it in a new tab.
- **Related notes**: run **Tephro: Show related notes**. The side panel updates automatically as you switch notes or write.
- **Status bar**: shows `Tephro: ready` once indexing finishes. Hover over it to see how many notes are searchable.
- **Offline**: if you install Tephro while offline, keyword search still works right away. Once you're online, open **Settings → Tephro** and click **Download meaning model**.

---

## Privacy, network use, and files

- **Your notes never leave your device.** Tephro only searches locally; it has no telemetry, no account, no cloud server, and no paid features.
- **One-time model data download (non-executable).** On first enable in the default Built-in mode, Tephro downloads three static data files (~8.1 MB total) from [Tephro's GitHub release](https://github.com/spiffelight/tephro/releases/tag/v0.6.0):
  - `model.safetensors` (`ember-v4-q8`, 7.3 MB quantized word-embedding table)
  - `tokenizer.json` (668 KB vocabulary)
  - `ember-cross-v2.bin` (104 KB reranker weights)
  Every file is verified against a pinned SHA-256 checksum before saving. The plugin **never** downloads or executes programs or remote code.
- **Files stored in your vault.** Tephro stores its local model cache and search index inside a hidden `.tephro/` folder at the root of your vault. Obsidian hides dot-folders automatically, and you can safely delete `.tephro/` at any time to rebuild from scratch. If you use a sync service, you can exclude `.tephro/`.
- **Read-only on your notes.** Tephro never creates, modifies, or deletes any of your markdown notes.

---

## Power users: optional external desktop server

Most users should leave **Settings → Tephro → How Tephro runs** on **Built-in (Recommended)**.

On desktop (Windows, macOS, Linux), you can optionally switch to **External desktop server** if you:
- have a very large vault (10,000+ notes) and want native Rust AVX2 / memory-mapped speed,
- want Tephro's heavier neural rerankers (`Ember-Neural-Cross-L2` / `L6`), or
- already share your vault with AI assistants like Claude or Cursor via `tephro-mcp`.

### Setting up the external desktop server

1. Download the `tephro` bundle for your OS from [Tephro's releases](https://github.com/spiffelight/tephro/releases) and unzip it (for example `C:\Tools\tephro`). On macOS/Linux, run `chmod +x tephro-server`.
2. In Obsidian, open **Settings → Tephro**, change **How Tephro runs** to **External desktop server (Power users)**, paste the full path to `tephro-server`, and click **Restart**.

When running in external server mode, the plugin talks only to `127.0.0.1` with a fresh random `TEPHRO_TOKEN` per launch so no other local program can query your vault. If you open two vaults at the same time in server mode, give each vault its own **Local port**.

---

## Manual install

1. Download `main.js`, `manifest.json`, and `styles.css` from this repository's [releases](https://github.com/spiffelight/tephro-obsidian/releases).
2. Place them in `<your vault>/.obsidian/plugins/tephro/`.
3. Open **Settings → Community plugins** and enable **Tephro**.

## Development

```sh
npm install
npm run build        # type-check and bundle to main.js
npm run dev          # rebuild on change
npm test             # run standalone + mobile-sandbox unit tests
```

To also run the full semantic parity and live `tephro-server` integration tests:

```sh
TEPHRO_MODEL=/path/to/ember-v4-q8 TEPHRO_SERVER=/path/to/tephro-server npm test
```

## License

Apache-2.0, the same as Tephro.
