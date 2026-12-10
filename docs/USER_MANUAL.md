# Cortex user manual

Quick reference for using Cortex. Updated whenever commands or settings change (last update: 2026-12-10).
For design details see [ARCHITECTURE.md](ARCHITECTURE.md); for history see [DEV_LOG.md](DEV_LOG.md).

## 1. Install (bash)

```bash
python -m venv .venv
source .venv/Scripts/activate          # Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu134   # NVIDIA GPU; skip for CPU-only
pip install -e ".[dense,dev]"
```

The embedding model (`all-MiniLM-L6-v2`, ~90 MB) downloads from Hugging Face on first use and is cached. After that,
Cortex loads it from the cache with network access disabled (`embedding.offline = "auto"`), so nothing contacts the
internet. Your documents and queries are never sent anywhere: embedding runs on your machine.

## 2. Quick start

```bash
cortex ingest ~/notes --scope notes                  # add or sync a folder
cortex search "how does rank fusion work" --scope notes
cortex context "how does rank fusion work" --scope notes   # cited package to paste into any LLM
```

## 3. Commands

| Command | What it does | Useful options |
|---|---|---|
| `cortex ingest <folder> --scope <name>` | Add a folder of `.md`, `.txt` and `.pdf` files; re-running syncs it (adds, updates, removes) | `--no-sync` keep deleted files, `-v` progress |
| `cortex search "<query>"` | Ranked passages with file and section | `--scope` (repeatable), `-k 10`, `--no-rerank`, `--json` |
| `cortex context "<query>"` | Cited, deduplicated package within a token budget | `--scope`, `--budget 3000`, `--json` |
| `cortex docs list` | Scopes and document counts | `--scope <name>` lists that scope's documents |
| `cortex docs remove` | Delete documents or a whole scope | `<document_id> ...` or `--scope <name>` |
| `cortex mcp` | Serve Cortex to an LLM client (MCP over stdio) | `--config <abs path>`, `--scope` allowlist, `--check` |
| `cortex prepare`, `cortex benchmark`, `cortex rerank`, `cortex ablate` | SciFact research experiments (section 9) | `--help` on each |

Every command accepts `--config <path>` (default `configs/cortex.toml`) and `--help`.

## 4. How it works

1. **Ingest.** Each file is split into *chunks*: Markdown by heading; PDFs by page (short pages such as slides are
   packed together, long pages split); then about 220 words per chunk with a 30-word overlap. Chunk text, file path
   and heading (or page range, e.g. `pp. 4–6`) are stored in SQLite (`data/local/cortex.db`). PDFs are read from
   their text layer; scanned PDFs without one are skipped and listed (OCR is not supported yet).
2. **Embed (once per chunk).** The embedding model turns each chunk into a 384-number vector. This runs on the GPU in
   batches, the first time a chunk is seen; vectors are saved in the database. Unchanged chunks are never re-embedded.
3. **Search.** On the first search, Cortex loads all chunk texts and vectors into RAM and builds the keyword indexes
   (BM25, TF-IDF). For each query it embeds the query (one quick GPU pass), scores **every** chunk in scope with all
   three methods on the CPU, fuses the rankings (RRF), and reranks the top 100 with the trained model.
4. **Context.** Only the top passages, typically 3–8 chunks fitting the token budget, are sent to the LLM. The model
   never sees the rest of your documents.

The GPU holds the embedding model (well under 1 GB), not your documents. Scoring every chunk is fast up to roughly
100,000 chunks; larger collections (for example all of Wikipedia) need an on-disk index, which is on the roadmap.

## 5. Scopes and safety

- A **scope** is a named collection (`notes`, `cs4320`, `papers`). Searches can be limited to scopes; filtering happens
  inside retrieval, so other scopes cannot leak into results.
- `cortex mcp --scope notes` lets a connected model search **only** `notes`; it cannot widen that list.
- Context packages label retrieved text as untrusted and neutralize attempts to break out of a source block.
  Retrieved documents can still contain misleading text: treat answers as drafts and check citations.
- Saved models are pickle files: only load models you trained.

## 6. Connect a local LLM

**LM Studio (0.3.17 or later)** supports MCP servers. In the right sidebar open **Program → Install → Edit mcp.json**
and add a `cortex` entry (absolute paths; forward slashes work):

```json
{
  "mcpServers": {
    "cortex": {
      "command": "C:/path/to/cortex/.venv/Scripts/cortex.exe",
      "args": ["mcp", "--config", "C:/path/to/cortex/configs/cortex.toml", "--scope", "notes"]
    }
  }
}
```

`command` must point at `cortex.exe` itself, not the `Scripts` folder. The MCP server runs on the machine where the
LM Studio *app* runs and uses that machine's documents and database.

The `--scope` value must match a scope you ingested **exactly** (check with `cortex docs list`). Verify the setup
before starting LM Studio:

```bash
cortex mcp --check --config C:/path/to/cortex/configs/cortex.toml --scope notes
```

Then load a model that supports tool calling (for example a Qwen instruct model) and ask questions about your notes.
How it connects: LM Studio starts `cortex mcp` as a child process and exchanges messages with it over stdin/stdout;
it shows Cortex's tools to the model and runs the calls the model makes. Cortex never contacts the model server.
Tips:

- Prefer `build_context` for questions; it returns a compact, cited package that fits small context windows.
- Keep `token_budget` modest (1,000–2,000) with 8–9B models; large tool results crowd out the conversation.
- If the tools don't appear, run the same `command` and `args` in a terminal: it should start silently and wait for
  input (press Ctrl+C to stop). Errors print to the terminal.

- Suggested system prompt: *"When asked about my notes, call build_context first. Answer only from the returned
  sources and cite them as [S1], [S2]. If no sources are returned, say so. Never invent file names."*

### Check that answers come from your documents

Small local models sometimes claim to have searched, or invent sources. To verify an answer:

1. **Look for the tool call in the chat.** No tool call shown means nothing was retrieved.
2. **Read the audit log.** Every MCP tool call is appended to `data/local/mcp_calls.jsonl`: the query, scopes,
   the chunk IDs returned, and a preview of the result. `tail -n 3 data/local/mcp_calls.jsonl`
3. **Compare with the terminal.** `cortex search "<same query>" --scope <name>` shows exactly what the model could see.
4. **Check citations.** Real sources are files in your ingested folder, with paths shown in the results (PDF
   results carry page ranges). A cited file that `cortex docs list --scope <name>` doesn't show is invented.

**Ollama** serves models but is not itself an MCP client. Use an MCP-capable client or bridge in front of it, or use
`cortex context` and paste the package into your chat. A direct Ollama/LM Studio integration in Cortex is planned.

## 7. Configuration (`configs/cortex.toml`)

| Setting | Default | Meaning |
|---|---|---|
| `engine.db_path` | `data/local/cortex.db` | SQLite store (git-ignored) |
| `engine.retrievers` | bm25, tfidf, dense | Drop `dense` for keyword-only search (no GPU or model needed) |
| `engine.reranker` | `latest` | Newest compatible model in `models/scifact/`; `none` = RRF only |
| `engine.max_words`, `overlap_words` | 220, 30 | Chunk size when ingesting (re-ingest to apply) |
| `engine.mcp_log` | `data/local/mcp_calls.jsonl` | Audit log of MCP tool calls; `none` disables |
| `context.token_budget` | 1500 | Default budget for context packages (~4 characters per token) |
| `context.mmr_lambda` | 0.7 | 1.0 = pure relevance; lower = more diverse sources |
| `embedding.model`, `device` | MiniLM-L6-v2, `auto` | Changing the model re-embeds everything on next search |
| `embedding.offline` | `auto` | `auto`: no network once the model is cached; `true`: never; `false`: allow update checks |

## 8. Troubleshooting

| Symptom | Fix |
|---|---|
| `No results.` | Check `cortex docs list`; scope names are case-sensitive |
| LM Studio log: `'...\\Scripts' is not recognized as an internal or external command` | `command` points at the folder: end it with `/cortex.exe` |
| Model answers but cites files you don't have | It skipped the tool or the tool found nothing: see "Check that answers come from your documents"; run `cortex mcp --check` |
| First search is slow | Loading the embedding model and building indexes; later searches take milliseconds |
| `No compatible reranker found` | Run `cortex rerank` once, or set `engine.reranker = "none"` |
| GPU not used | `python -c "import torch; print(torch.cuda.is_available())"` should print `True` |
| Changed chunk settings have no effect | Re-ingest: `cortex docs remove --scope <name>` then `cortex ingest ...` |
| `skipped file.pdf: no text layer (scanned PDF?)` | The PDF is an image scan; export it with text, or wait for OCR support |
| `skipped file.pdf: encrypted PDF` | Remove the password (save an unprotected copy) and re-ingest |
| Start over completely | Delete `data/local/cortex.db` |
| `sending unauthenticated requests to the HF Hub` | Update checks for a cached model; set `embedding.offline = "auto"` or `true`. Only the model name and library version are sent, never your data |
| Error loading the model in offline mode | The model isn't fully cached: run once with `embedding.offline = false` |

## 9. Research experiments (SciFact)

```bash
cortex prepare                           # download and validate the dataset
cortex benchmark --splits test train     # BM25, TF-IDF, dense, RRF baselines
cortex rerank                            # train rerankers (also produces the model used by search)
cortex ablate --seeds 1 2 3 4 5          # feature ablation across seeds
```

Results go to `experiments/results/scifact/`; committed summaries are in [results/](results/).
