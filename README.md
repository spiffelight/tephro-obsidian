# Tephro for Obsidian

Search your vault by meaning, and see related notes for the note you are reading. Everything runs
on your own computer: the plugin starts [Tephro](https://github.com/spiffelight/tephro), a small
CPU-only memory engine, for the open vault and talks to it on `127.0.0.1`. No account, no cloud and
no GPU are needed.

This plugin is optional. Tephro works without it, and the plugin only reads your notes.

## Features

- **Tephro: Search memory**: a search box with ranked results. Press Enter to open a note, or
  Ctrl+Enter to open it in a new tab. Also on the ribbon (magnifier icon).
- **Tephro: Show related notes**: a side panel that lists the notes closest in meaning to the
  active note. It updates when you switch notes or edit the note.
- **Tephro: Restart server**: restart after you change settings.
- A status bar item shows the server state (`Tephro: ready`, `starting…`, `error`). Hover over it
  to see the error.

Desktop only (Windows, macOS, Linux), because it runs a local program.

## Install

### 1. Get `tephro-server`

Download the archive for your system from
[Tephro's GitHub releases](https://github.com/spiffelight/tephro/releases) and unpack it anywhere,
for example `C:\Tools\tephro\` or `~/bin/`. You need only the `tephro-server` program
(`tephro-server.exe` on Windows). On macOS and Linux, make it executable (`chmod +x tephro-server`).

Or build it from source with Rust: `cargo install tephro` or, from a Tephro checkout,
`cargo build --release --bins`.

The first start downloads the embedding model (about 30 MB) once, into Tephro's cache folder
(`%LOCALAPPDATA%\tephro` on Windows, `~/.cache/tephro` elsewhere). For offline use, put the
`potion-base-8M` model folder anywhere and set it in **Embedding model folder** (see below). A
`models/potion-base-8M` folder next to `tephro-server` is also found.

### 2. Install the plugin

Until the plugin is in Obsidian's community list:

1. Download `main.js`, `manifest.json` and `styles.css` from this repository's
   [releases](https://github.com/spiffelight/tephro-obsidian/releases).
2. Put them in `<your vault>/.obsidian/plugins/tephro/`.
3. In Obsidian, open **Settings → Community plugins**, turn off restricted mode if needed, and
   enable **Tephro**.

With the [BRAT](https://github.com/TfTHacker/obsidian42-brat) plugin you can instead add
`spiffelight/tephro-obsidian` as a beta plugin.

### 3. Point it at `tephro-server`

Open **Settings → Tephro** and set **tephro-server path** to the full path of the program, for
example `C:\Tools\tephro\tephro-server.exe`. Leave it empty if `tephro-server` is on your `PATH`.
Then press **Restart server**. If the program is missing, Obsidian shows a notice with a link to
the releases page.

The first start indexes every note, so it takes longer on a large vault. Later starts reuse the
index and only re-read changed notes.

## Settings

| Setting | Default | Meaning |
| --- | --- | --- |
| tephro-server path | empty (use `PATH`) | Full path to the `tephro-server` program. |
| Start server automatically | on | Start the server when the vault opens and stop it when Obsidian closes. Turn off to use a server you run yourself. |
| Port | `7711` | Local port on `127.0.0.1`. Give each vault that you open at the same time its own port. |
| Embedding model folder | empty | Optional model folder, passed as `--model`. |
| Token | empty | Shown only when auto-start is off: the `TEPHRO_TOKEN` of your own server, if you set one. |

To run the server yourself (auto-start off):

```sh
tephro-server "/path/to/vault" --port 7711
```

## Privacy, network use and files

**Network use.** The plugin talks only to the `tephro-server` program on your own computer, at
`127.0.0.1` (localhost). Your notes are never sent anywhere. The one remote service involved is
Hugging Face: on its first start, `tephro-server` downloads the free
[`minishlab/potion-base-8M`](https://huggingface.co/minishlab/potion-base-8M) embedding model
(about 30 MB) from `huggingface.co`, once, because Tephro needs it to compare meanings. To avoid
that download, put the model folder on disk yourself and set **Embedding model folder**. The plugin
has no telemetry, no account and no payment.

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

## How results map to notes

Tephro identifies a note by its frontmatter `id`, or else by a hash of its path in the vault. The
plugin computes the same hash, so each result opens the exact file, also for notes with the same
name in different folders.

## Development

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
