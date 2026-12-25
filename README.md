# Tephro for Obsidian

Find notes by what they mean, not only by the words in them. Search for "why is my laptop slow"
and find your note "Speeding up my PC".

- **Search by meaning**: click the magnifier icon in the left ribbon.
- **Related notes**: a side panel shows the notes about the same topic as the note you read.

Everything stays on your computer. No account, no API key, no cloud.

## Get started

1. **Download Tephro.** Get the file for your system from
   [Tephro's releases](https://github.com/spiffelight/tephro/releases) and unzip it to a folder
   that you keep, for example `C:\Tools\tephro`.
2. **Install this plugin.** In Obsidian, open **Settings → Community plugins → Browse**, search for
   **Tephro**, then select **Install** and **Enable**.
3. **Connect them.** Open **Settings → Tephro**. In **tephro-server path**, paste the full path to
   the `tephro-server` file that you unzipped, for example `C:\Tools\tephro\tephro-server.exe`.
   Then select **Restart**.

That is all. The first start reads all your notes once, which takes some time in a large vault.
After that, Tephro starts quickly.

## Use it

- **Search**: click the magnifier icon, or run **Tephro: Search memory** from the command palette
  (Ctrl+P). Press Enter to open a note, or Ctrl+Enter to open it in a new tab.
- **Related notes**: run **Tephro: Show related notes**. The panel updates when you open another
  note or edit the note.
- The status bar shows `Tephro: ready` when Tephro works. If it shows `error`, hover over it to see
  why.

Tephro works only in Obsidian for desktop (Windows, macOS, Linux). The plugin only reads your notes.
It does not create, change or delete them.

---

## More details

The sections below are for troubleshooting and advanced use. You do not need them to get started.

### Troubleshooting

- **"tephro-server not found"**: check the path in **Settings → Tephro**. It must point to the
  program file, not to the folder. If `tephro-server` is on your `PATH`, you can leave it empty.
- **macOS and Linux**: make the program executable once: `chmod +x tephro-server`.
- **Two vaults open at the same time**: give each vault its own **Port** in **Settings → Tephro**.
- You can also build `tephro-server` from source with Rust: `cargo install tephro`.

### Settings

| Setting | Default | Meaning |
| --- | --- | --- |
| tephro-server path | empty (use `PATH`) | Full path to the `tephro-server` program. |
| Start server automatically | on | Start the server when the vault opens and stop it when Obsidian closes. Turn off to use a server you run yourself. |
| Port | `7711` | Local port on `127.0.0.1`. Give each vault that you open at the same time its own port. |
| Embedding model folder | empty | Optional model folder, passed as `--model`. Auto-detects `models/ember-v4-q8` and `ember-cross-v2.bin` when bundled next to `tephro-server`. |
| Neural cross-encoder | empty | Optional. Enter `l2` (fast 16 MB), `l6` (flagship 23 MB), or a local `EMBX0003` `.bin` path, passed as `--neural-cross`. |
| Token | empty | Shown only when auto-start is off: the `TEPHRO_TOKEN` of your own server, if you set one. |

To run the server yourself (auto-start off):

```sh
tephro-server "/path/to/vault" --port 7711
```

### Privacy, network use and files

**Network use.** The plugin talks only to the `tephro-server` program on your own computer, at
`127.0.0.1` (localhost). Your notes are never sent anywhere. The one remote service involved is
Hugging Face: on its first start, `tephro-server` downloads the free
[`minishlab/potion-base-8M`](https://huggingface.co/minishlab/potion-base-8M) embedding model
(about 30 MB) from `huggingface.co`, once, because Tephro needs it to compare meanings. To avoid
that download — or to use Tephro `v0.3.1`'s quantized `7.3 MiB` `ember-v4-q8` bundle (~22 MiB RAM,
with automatic `ember-cross.bin` reranking) — put the model folder on disk yourself and set
**Embedding model folder**, or place it in `models/ember-v4-q8` (or `models/potion-base-8M`) next to
`tephro-server`. The plugin has no telemetry, no account and no payment.

**Files outside the vault.** The plugin runs the `tephro-server` program from the path you set
(you download it yourself; the plugin never downloads or updates programs). `tephro-server` reads
the embedding model from its cache folder (`%LOCALAPPDATA%\tephro` on Windows, `~/.cache/tephro`
elsewhere) or from the folder you set. Nothing else outside the vault is read or written.

**Files inside the vault.**

- Tephro keeps its index in a hidden `.tephro/` folder inside the vault. Obsidian does not show
  dot-folders. Delete the folder to rebuild the index from scratch. If you sync the vault, you can
  exclude `.tephro/`.
- The plugin only searches. It does not create, change or delete notes.

**Local access.** The server listens only on `127.0.0.1`. When the plugin starts it, it gives the
server a new random access token each time, so other programs on your computer cannot query your
vault through it.

### Manual install

1. Download `main.js`, `manifest.json` and `styles.css` from this repository's
   [releases](https://github.com/spiffelight/tephro-obsidian/releases).
2. Put them in `<your vault>/.obsidian/plugins/tephro/`.
3. In Obsidian, open **Settings → Community plugins** and enable **Tephro**.

### How results map to notes

Tephro identifies a note by its frontmatter `id`, or else by a hash of its path in the vault. The
plugin computes the same hash, so each result opens the exact file, also for notes with the same
name in different folders.

### Development

```sh
npm install
npm run build        # type-check and bundle to main.js
npm run dev          # rebuild on change
```

The integration tests start a real `tephro-server` on a temporary vault and test search, related
notes, file watching, the access token, port handling and shutdown:

```sh
TEPHRO_SERVER=/path/to/tephro-server npm test
```

On Windows PowerShell: `$env:TEPHRO_SERVER="C:\path\to\tephro-server.exe"; npm test`.
Without `TEPHRO_SERVER`, the tests that need the server are skipped.

## License

Apache-2.0, the same as Tephro.
