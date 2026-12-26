# Tephro for Obsidian Agent Navigation

- **Plugin entry & UI**: [src/main.ts](src/main.ts) (unified Built-in default + optional Desktop External Server mode, plain-English settings, sentence-case UI).
- **Standalone zero-setup engine (Desktop + Mobile)**: [src/local_engine.ts](src/local_engine.ts), [src/embedder.ts](src/embedder.ts) (`ember-v4-q8` INT8), [src/ember_cross.ts](src/ember_cross.ts) (`EMBX0002`), [src/text.ts](src/text.ts), [src/model_store.ts](src/model_store.ts) (pinned SHA-256 non-executable model data download into `.tephro/model/`).
- **Desktop server mode**: [src/client.ts](src/client.ts) and [src/server.ts](src/server.ts) — keep all Node built-in `require()` calls lazy and gated behind `Platform.isDesktopApp` so `isDesktopOnly: false` never breaks mobile.
- **Verification**: `npm run build && npm run lint && npm test` (includes the mobile VM sandbox test in [test/standalone.test.ts](test/standalone.test.ts)). Pass explicit test files to `node --test` for Node 22 compatibility.
- **Releasing**: Activate the `tephro-release` skill before cutting tags or updating the Obsidian Community Directory (`https://community.obsidian.md`).
