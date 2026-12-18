/**
 * Embedding pipeline — standard RAG flow.
 *
 *   1. chunkMarkdown(content)        (src/lib/text-chunker.ts)
 *   2. for each chunk:
 *        fetchEmbedding(title + heading_path + chunk_text)
 *        with auto-halve retry on "input too long" errors
 *   3. vector_upsert_chunks(page_id, [{chunk_index, chunk_text,
 *      heading_path, embedding}, …])
 *
 * Search:
 *   1. fetchEmbedding(query)
 *   2. vector_search_chunks(query_emb, topK × 3)
 *   3. group by page_id, max-pool primary score + weighted tail sum
 *   4. return top-K pages, outer API-compatible with the old per-page
 *      `{id, score}[]` shape; matched chunks available on the
 *      optional `matchedChunks` field for future UI surfacing.
 *
 * Provider HTTP is executed by the Rust `embedding_fetch` command so
 * CORS-unfriendly endpoints keep working while the core embedding
 * transport is shared by UI and backend callers.
 */

import { readFile, listDirectory, writeFileAtomic, deleteFile } from "@/commands/fs"
import { invoke } from "@tauri-apps/api/core"
import type { EmbeddingConfig } from "@/stores/wiki-store"
import type { FileNode } from "@/types/wiki"
import { normalizePath } from "@/lib/path-utils"
import { chunkMarkdown, type Chunk } from "@/lib/text-chunker"
import { parseFrontmatter } from "@/lib/frontmatter"
import { clampUserConcurrency } from "@/lib/concurrency-limits"

// ── Error surfacing ──────────────────────────────────────────────────────

/**
 * Most recent embedding failure description, so Settings → Embedding
 * can show the user WHY vector search fell back to BM25 instead of
 * silently dropping to keyword match. Cleared on any successful
 * embed.
 */
let lastEmbeddingError: string | null = null
let embeddingFailureVersion = 0
const INCREMENTAL_OPTIMIZE_PAGE_THRESHOLD = 20
const incrementalOptimizeCounts = new Map<string, number>()

export function getLastEmbeddingError(): string | null {
  return lastEmbeddingError
}

export function resetEmbeddingOptimizeAccountingForTests(): void {
  incrementalOptimizeCounts.clear()
  attemptedLegacyVectorCleanup.clear()
  legacyStemOwnerCounts.clear()
  embeddingFailureVersion = 0
  lastEmbeddingError = null
}

// ── fetchEmbedding with auto-halve retry ────────────────────────────────

/**
 * Heuristic: does this error response look like an "input too long /
 * exceeds model context / payload too large" rejection? True for all
 * the phrasings we've seen from OpenAI, LM Studio, llama.cpp,
 * Ollama, and Azure. Safer to over-match than under-match — a false
 * positive just means a retry at half size, which will still succeed
 * on a real auth/model-id error (it won't) or just log the same error.
 */
export function looksLikeOversizeError(httpStatus: number, body: string): boolean {
  if (httpStatus === 413) return true
  const lower = body.toLowerCase()
  return (
    lower.includes("too long") ||
    lower.includes("maximum context") ||
    lower.includes("max_tokens") ||
    lower.includes("max tokens") ||
    lower.includes("context length") ||
    lower.includes("token limit") ||
    lower.includes("exceeds") ||
    lower.includes("input length")
  )
}

/**
 * POST one embedding request; on an oversize rejection, halve the text
 * and retry up to `maxRetries` times. Returns null on definitive
 * failure (auth, network, dim mismatch, retries exhausted) with a
 * human-readable reason left in `lastEmbeddingError`.
 *
 * The returned vector represents the (possibly truncated) text that
 * actually got through. Chunker config should be tuned to minimise
 * truncation — this is a safety net, not the main line of defence.
 */
export async function fetchEmbedding(
  text: string,
  cfg: EmbeddingConfig,
  maxRetries = 3,
): Promise<number[] | null> {
  if (!cfg.endpoint) return null
  const failureVersionAtStart = embeddingFailureVersion
  try {
    const embedding = await invoke<number[]>("embedding_fetch", {
      text,
      cfg,
      maxRetries,
    })
    // Do not let a concurrent success erase an error that completed after
    // this request began. A later sequential success still clears it.
    if (embeddingFailureVersion === failureVersionAtStart) lastEmbeddingError = null
    return embedding
  } catch (err) {
    embeddingFailureVersion++
    lastEmbeddingError = err instanceof Error ? err.message : String(err)
    console.warn(`[Embedding] ${lastEmbeddingError}`)
    return null
  }
}

async function fetchBatchEmbeddings(
  texts: string[],
  cfg: EmbeddingConfig,
): Promise<number[][] | null> {
  if (texts.length === 0) return []
  const failureVersionAtStart = embeddingFailureVersion
  try {
    const embeddings = await invoke<number[][]>("embedding_fetch_batch", { texts, cfg })
    if (embeddings.length !== texts.length) {
      throw new Error(`Embedding batch returned ${embeddings.length} vectors for ${texts.length} inputs`)
    }
    if (embeddingFailureVersion === failureVersionAtStart) lastEmbeddingError = null
    return embeddings
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err)
    console.warn(`[Embedding] Batch request failed; retrying inputs individually: ${message}`)
    return null
  }
}

function supportsOpenAiCompatibleBatch(cfg: EmbeddingConfig): boolean {
  const endpoint = cfg.endpoint.toLowerCase()
  const model = cfg.model.toLowerCase()
  return !endpoint.includes("generativelanguage.googleapis.com")
    && !endpoint.includes(":embedcontent")
    && !model.includes("doubao-embedding-vision")
}

type AsyncLimiter = <T>(task: () => Promise<T>) => Promise<T>

function createAsyncLimiter(rawLimit: number | undefined): AsyncLimiter {
  const limit = clampUserConcurrency(rawLimit ?? 1)
  let active = 0
  const waiters: Array<() => void> = []
  return async <T>(task: () => Promise<T>): Promise<T> => {
    if (active < limit) {
      active++
    } else {
      // A queued resolver owns the permit transferred by the completing task;
      // it must not increment active again when it resumes.
      await new Promise<void>((resolve) => waiters.push(resolve))
    }
    try {
      return await task()
    } finally {
      const next = waiters.shift()
      if (next) next()
      else active--
    }
  }
}

// ── LanceDB v2 operations (via Rust Tauri commands) ──────────────────────

interface ChunkUpsertInput {
  chunkIndex: number
  chunkText: string
  headingPath: string
  embedding: number[]
}

async function vectorUpsertChunks(
  projectPath: string,
  pageId: string,
  chunks: ChunkUpsertInput[],
): Promise<void> {
  await invoke("vector_upsert_chunks", {
    projectPath: normalizePath(projectPath),
    pageId,
    chunks: chunks.map((c) => ({
      chunk_index: c.chunkIndex,
      chunk_text: c.chunkText,
      heading_path: c.headingPath,
      embedding: c.embedding.map((v) => Math.fround(v)),
    })),
  })
}

interface ChunkSearchResult {
  chunk_id: string
  page_id: string
  chunk_index: number
  chunk_text: string
  heading_path: string
  score: number
}

async function vectorSearchChunks(
  projectPath: string,
  queryEmbedding: number[],
  topK: number,
): Promise<ChunkSearchResult[]> {
  return await invoke("vector_search_chunks", {
    projectPath: normalizePath(projectPath),
    queryEmbedding: queryEmbedding.map((v) => Math.fround(v)),
    topK,
  })
}

async function vectorDeletePage(projectPath: string, pageId: string): Promise<void> {
  await invoke("vector_delete_page", {
    projectPath: normalizePath(projectPath),
    pageId,
  })
}

const attemptedLegacyVectorCleanup = new Set<string>()
const legacyStemOwnerCounts = new Map<string, Promise<Map<string, number>>>()

function projectStemOwnerCounts(projectPath: string): Promise<Map<string, number>> {
  const pp = normalizePath(projectPath)
  const cached = legacyStemOwnerCounts.get(pp)
  if (cached) return cached
  const pending = Promise.resolve(listDirectory(`${pp}/wiki`)).then((tree) => {
    const counts = new Map<string, number>()
    const walk = (nodes: FileNode[]) => {
      for (const node of nodes) {
        if (node.is_dir && node.children) walk(node.children)
        else if (!node.is_dir && /\.md$/i.test(node.name)) {
          const stem = node.name.replace(/\.md$/i, "").toLowerCase()
          counts.set(stem, (counts.get(stem) ?? 0) + 1)
        }
      }
    }
    walk(tree)
    return counts
  }).catch(() => new Map<string, number>())
  legacyStemOwnerCounts.set(pp, pending)
  return pending
}

async function removeLegacyVectorIdIfSafe(projectPath: string, pageId: string): Promise<void> {
  if (!pageId.includes("/")) return
  const legacyId = pageId.split("/").pop() ?? ""
  if (!legacyId) return
  const cleanupKey = `${normalizePath(projectPath)}\0${legacyId}`
  if (attemptedLegacyVectorCleanup.has(cleanupKey)) return
  // A legacy basename can only be removed when exactly one wiki page owns the
  // stem. With siblings, the row may be the only vectors for another page.
  const ownerCounts = await projectStemOwnerCounts(projectPath)
  if ((ownerCounts.get(legacyId.toLowerCase()) ?? 0) !== 1) return
  attemptedLegacyVectorCleanup.add(cleanupKey)
  await vectorDeletePage(projectPath, legacyId).catch((error) => {
    attemptedLegacyVectorCleanup.delete(cleanupKey)
    console.warn(`[Embedding] Failed to remove legacy vector id "${legacyId}":`, error)
  })
}

async function vectorUpsertPageChunks(
  projectPath: string,
  pageId: string,
  rows: ChunkUpsertInput[],
): Promise<void> {
  await vectorUpsertChunks(projectPath, pageId, rows)
  await removeLegacyVectorIdIfSafe(projectPath, pageId)
}

async function vectorCountChunks(projectPath: string): Promise<number> {
  return await invoke("vector_count_chunks", {
    projectPath: normalizePath(projectPath),
  })
}

/**
 * Dimension of the existing v2 chunk table's `vector` column, or null
 * when the table doesn't exist yet (or the lookup fails). Used by the
 * forced rebuild to detect a stale index written with another model.
 */
async function vectorChunkTableDim(projectPath: string): Promise<number | null> {
  try {
    const dim = await invoke<number | null>("vector_chunk_table_dim", {
      projectPath: normalizePath(projectPath),
    })
    return typeof dim === "number" && Number.isFinite(dim) && dim > 0 ? dim : null
  } catch {
    return null
  }
}

async function vectorListChunkPages(projectPath: string): Promise<string[]> {
  const result: unknown = await invoke("vector_list_chunk_pages", {
    projectPath: normalizePath(projectPath),
  })
  return Array.isArray(result)
    ? result.filter((id): id is string => typeof id === "string")
    : []
}

async function vectorClearChunks(projectPath: string): Promise<void> {
  await invoke("vector_clear_chunks", {
    projectPath: normalizePath(projectPath),
  })
}

async function vectorOptimizeChunks(projectPath: string): Promise<void> {
  await invoke("vector_optimize_chunks", {
    projectPath: normalizePath(projectPath),
  })
}

export async function legacyVectorRowCount(projectPath: string): Promise<number> {
  try {
    return await invoke("vector_legacy_row_count", {
      projectPath: normalizePath(projectPath),
    })
  } catch {
    return 0
  }
}

export async function dropLegacyVectorTable(projectPath: string): Promise<void> {
  await invoke("vector_drop_legacy", {
    projectPath: normalizePath(projectPath),
  })
}

export async function clearChunkVectorTable(projectPath: string): Promise<void> {
  await vectorClearChunks(projectPath)
}

async function optimizeChunkVectorTableBestEffort(projectPath: string): Promise<void> {
  try {
    await vectorOptimizeChunks(projectPath)
  } catch (err) {
    console.warn(
      `[Embedding] LanceDB chunk optimization failed: ${err instanceof Error ? err.message : err}`,
    )
  }
}

async function dropLegacyVectorTableBestEffort(projectPath: string): Promise<void> {
  try {
    await dropLegacyVectorTable(projectPath)
  } catch (err) {
    console.warn(
      `[Embedding] Legacy vector table cleanup failed: ${err instanceof Error ? err.message : err}`,
    )
  }
}

async function noteIncrementalVectorWrite(projectPath: string): Promise<void> {
  const pp = normalizePath(projectPath)
  const count = (incrementalOptimizeCounts.get(pp) ?? 0) + 1
  if (count < INCREMENTAL_OPTIMIZE_PAGE_THRESHOLD) {
    incrementalOptimizeCounts.set(pp, count)
    return
  }
  incrementalOptimizeCounts.set(pp, 0)
  await optimizeChunkVectorTableBestEffort(pp)
}

// ── Chunk enrichment ─────────────────────────────────────────────────────

/**
 * Build the text we actually embed for a chunk: page title + heading
 * breadcrumb + chunk content. The breadcrumb is the most important
 * context for a short chunk — a 300-char excerpt about "Mixture of
 * Experts" is far more findable when the embedded text explicitly
 * names its containing sections.
 */
function enrichChunkForEmbedding(
  pageTitle: string,
  chunk: Chunk,
): string {
  const parts: string[] = []
  if (pageTitle.trim().length > 0) parts.push(pageTitle.trim())
  if (chunk.headingPath.trim().length > 0) parts.push(chunk.headingPath.trim())
  parts.push(chunk.text.trim())
  return parts.join("\n\n")
}

interface PreparedPageEmbedding {
  pageId: string
  rows: ChunkUpsertInput[]
  chunkCount: number
  failedChunks: number
}

type PageEmbeddingPreparation =
  | { status: "ready"; page: PreparedPageEmbedding }
  | { status: "empty" }
  | { status: "failed"; reason: string }

/** @internal Exported for unit tests only. */
export function extractEmbeddingTitle(content: string, fallbackId: string): string {
  const title = parseFrontmatter(content).frontmatter?.title
  return typeof title === "string" && title.trim() ? title.trim() : fallbackId
}

async function preparePageEmbeddingRows(
  pageId: string,
  title: string,
  content: string,
  cfg: EmbeddingConfig,
  schedule: AsyncLimiter = createAsyncLimiter(cfg.concurrency),
): Promise<PageEmbeddingPreparation> {
  if (!cfg.enabled || !cfg.model) return { status: "empty" }

  const chunks = chunkMarkdown(content, {
    targetChars: cfg.maxChunkChars ?? 1000,
    overlapChars: cfg.overlapChunkChars ?? 200,
  })
  if (chunks.length === 0) return { status: "empty" }

  const batchSize = Math.max(1, Math.min(64, Math.floor(cfg.batchSize ?? 1)))
  const tasks: Array<Promise<ChunkUpsertInput[]>> = []
  for (let offset = 0; offset < chunks.length; offset += batchSize) {
    const batch = chunks.slice(offset, offset + batchSize)
    const texts = batch.map((chunk) => enrichChunkForEmbedding(title, chunk))
    tasks.push((async () => {
      const vectors = batch.length > 1 && supportsOpenAiCompatibleBatch(cfg)
        ? await schedule(() => fetchBatchEmbeddings(texts, cfg))
        : null
      const resolved = vectors ?? await Promise.all(
        texts.map((text) => schedule(() => fetchEmbedding(text, cfg))),
      )
      return resolved.flatMap((embedding, index) => {
        if (!embedding) return []
        const chunk = batch[index]
        return [{
          chunkIndex: chunk.index,
          chunkText: chunk.text,
          headingPath: chunk.headingPath,
          embedding,
        }]
      })
    })())
  }
  const rows = (await Promise.all(tasks)).flat()
  rows.sort((a, b) => a.chunkIndex - b.chunkIndex)
  const failedChunks = chunks.length - rows.length

  if (rows.length === 0) {
    return {
      status: "failed",
      reason: getLastEmbeddingError() || "all chunks failed to embed",
    }
  }
  return {
    status: "ready",
    page: {
      pageId,
      rows,
      chunkCount: chunks.length,
      failedChunks,
    },
  }
}

// ── Public API: embedPage / embedAllPages / searchByEmbedding ────────────

/**
 * Stable vector identity for a wiki page. Directory-qualified ids prevent
 * pages such as `sources/topic.md` and `entities/topic.md` from replacing
 * each other's chunks. Plain slugs remain valid for compatibility with
 * callers that do not have a page path.
 */
export function wikiPageIdFromPath(projectPath: string, pagePath: string): string {
  const pp = normalizePath(projectPath).replace(/\/$/, "")
  let normalized = normalizePath(pagePath)
  const absoluteWikiPrefix = `${pp}/wiki/`
  if (normalized.startsWith(absoluteWikiPrefix)) {
    normalized = normalized.slice(absoluteWikiPrefix.length)
  } else if (normalized.startsWith("wiki/")) {
    normalized = normalized.slice("wiki/".length)
  } else if (normalized.includes("/")) {
    return ""
  }
  return normalized.replace(/^\/+/, "").replace(/\.md$/i, "")
}

/**
 * Embed a wiki page: chunk → per-chunk embed → replace the page's
 * vectors in LanceDB in one batch. Every transient failure leaves the
 * existing v2 rows intact (empty upsert is a no-op Rust-side).
 *
 * Called by ingest.ts after writing a page to disk.
 */
export async function embedPage(
  projectPath: string,
  pageId: string,
  title: string,
  content: string,
  cfg: EmbeddingConfig,
  options?: { deferOptimization?: boolean },
): Promise<boolean> {
  const t0 = performance.now()
  const prepared = await preparePageEmbeddingRows(pageId, title, content, cfg)

  if (prepared.status !== "ready") {
    if (prepared.status === "failed") {
      console.log(
        `[Embedding] Indexed nothing for "${pageId}" — no chunks could be embedded. See getLastEmbeddingError().`,
      )
    }
    return false
  }

  await vectorUpsertPageChunks(projectPath, pageId, prepared.page.rows)
  if (!options?.deferOptimization) {
    await noteIncrementalVectorWrite(projectPath)
  }
  const elapsed = Math.round(performance.now() - t0)
  console.log(
    `[Embedding] Indexed "${pageId}": ${prepared.page.rows.length}/${prepared.page.chunkCount} chunks (${prepared.page.failedChunks} skipped) in ${elapsed}ms`,
  )
  return true
}

export type EmbeddingReindexState =
  | { kind: "idle" }
  | {
      kind: "running"
      projectPath: string
      done: number
      total: number
      /** Pages that have failed so far in this run (still pending). */
      failed?: number
      /** Most recent failure description, shown while the run continues. */
      message?: string
    }
  | { kind: "done"; projectPath: string; count: number }
  | { kind: "error"; projectPath: string; message: string }

let embeddingReindexState: EmbeddingReindexState = { kind: "idle" }
const embeddingReindexListeners = new Set<() => void>()

export function getEmbeddingReindexState(): EmbeddingReindexState {
  return embeddingReindexState
}

export function subscribeEmbeddingReindexState(listener: () => void): () => void {
  embeddingReindexListeners.add(listener)
  return () => embeddingReindexListeners.delete(listener)
}

function setEmbeddingReindexState(state: EmbeddingReindexState): void {
  embeddingReindexState = state
  for (const listener of embeddingReindexListeners) listener()
}

function throwEmbeddingReindexError(projectPath: string, message: string): never {
  setEmbeddingReindexState({ kind: "error", projectPath, message })
  throw new Error(message)
}

async function parallelForEach<T>(
  items: T[],
  rawLimit: number | undefined,
  visit: (item: T) => Promise<void>,
): Promise<void> {
  const workerCount = Math.min(
    items.length,
    clampUserConcurrency(rawLimit ?? 1),
  )
  let next = 0
  await Promise.all(Array.from({ length: workerCount }, async () => {
    while (next < items.length) {
      const index = next++
      await visit(items[index])
    }
  }))
}

async function preparePageEmbeddingRowsWithRetry(
  pageId: string,
  title: string,
  content: string,
  cfg: EmbeddingConfig,
  attempts = 3,
  schedule: AsyncLimiter = createAsyncLimiter(cfg.concurrency),
): Promise<PageEmbeddingPreparation> {
  let best = await preparePageEmbeddingRows(pageId, title, content, cfg, schedule)
  for (let attempt = 1; attempt < attempts; attempt += 1) {
    if (best.status === "empty") return best
    if (best.status === "ready" && best.page.failedChunks === 0) return best
    await new Promise((resolve) => setTimeout(resolve, attempt * 250))
    const candidate = await preparePageEmbeddingRows(pageId, title, content, cfg, schedule)
    if (
      candidate.status === "ready"
      && (best.status !== "ready" || candidate.page.failedChunks < best.page.failedChunks)
    ) {
      best = candidate
    }
  }
  return best
}

// ── Forced-rebuild checkpoint (resume after failures) ────────────────────

const EMBEDDING_REINDEX_MANIFEST_VERSION = 1
const EMBEDDING_REINDEX_MANIFEST_RELATIVE_PATH = ".llm-wiki/embedding-reindex.json"
const REINDEX_MANIFEST_SAVE_PAGE_INTERVAL = 5
const REINDEX_MANIFEST_SAVE_INTERVAL_MS = 3000

/**
 * Checkpoint for a forced re-index. `done` lists pages whose vectors were
 * written in this rebuild session, `empty` lists pages whose Markdown has
 * no chunks, and `pending` lists pages that are still waiting. The
 * fingerprint pins the embedding configuration: changing the model,
 * endpoint, dimension or chunking invalidates the checkpoint so a resumed
 * rebuild never mixes vectors from two incompatible configurations.
 */
export interface EmbeddingReindexManifest {
  version: number
  fingerprint: string
  startedAt: string
  done: string[]
  empty: string[]
  pending: string[]
}

export interface EmbeddingReindexResumeInfo {
  pending: number
  total: number
  startedAt: string
}

function embeddingReindexManifestPath(projectPath: string): string {
  return `${normalizePath(projectPath).replace(/\/+$/, "")}/${EMBEDDING_REINDEX_MANIFEST_RELATIVE_PATH}`
}

function embeddingReindexFingerprint(cfg: EmbeddingConfig): string {
  return JSON.stringify([
    cfg.model,
    normalizePath(cfg.endpoint ?? ""),
    cfg.outputDimensionality ?? null,
    cfg.maxChunkChars ?? 1000,
    cfg.overlapChunkChars ?? 200,
  ])
}

function stringArray(value: unknown): string[] {
  return Array.isArray(value)
    ? value.filter((item): item is string => typeof item === "string" && item.length > 0)
    : []
}

async function readEmbeddingReindexManifest(
  projectPath: string,
): Promise<EmbeddingReindexManifest | null> {
  try {
    const raw = await readFile(embeddingReindexManifestPath(projectPath))
    const parsed = JSON.parse(raw) as Record<string, unknown> | null
    if (!parsed || typeof parsed !== "object" || parsed.version !== EMBEDDING_REINDEX_MANIFEST_VERSION) {
      return null
    }
    if (typeof parsed.fingerprint !== "string" || !parsed.fingerprint) return null
    return {
      version: EMBEDDING_REINDEX_MANIFEST_VERSION,
      fingerprint: parsed.fingerprint,
      startedAt: typeof parsed.startedAt === "string" ? parsed.startedAt : "",
      done: stringArray(parsed.done),
      empty: stringArray(parsed.empty),
      pending: stringArray(parsed.pending),
    }
  } catch {
    return null
  }
}

async function writeEmbeddingReindexManifest(
  projectPath: string,
  manifest: EmbeddingReindexManifest,
): Promise<void> {
  await writeFileAtomic(
    embeddingReindexManifestPath(projectPath),
    JSON.stringify(manifest, null, 2),
  )
}

async function deleteEmbeddingReindexManifestBestEffort(projectPath: string): Promise<void> {
  try {
    await deleteFile(embeddingReindexManifestPath(projectPath))
  } catch (err) {
    console.warn(
      `[Embedding] Failed to remove embedding re-index checkpoint: ${err instanceof Error ? err.message : String(err)}`,
    )
  }
}

/**
 * Pending page count of an interrupted forced rebuild, for Settings →
 * Embedding. Returns null when no checkpoint exists or it belongs to a
 * different embedding configuration.
 */
export async function getEmbeddingReindexResumeInfo(
  projectPath: string,
  cfg: EmbeddingConfig,
): Promise<EmbeddingReindexResumeInfo | null> {
  const manifest = await readEmbeddingReindexManifest(projectPath)
  if (!manifest || manifest.fingerprint !== embeddingReindexFingerprint(cfg)) return null
  if (manifest.pending.length === 0) return null
  return {
    pending: manifest.pending.length,
    total: manifest.done.length + manifest.empty.length + manifest.pending.length,
    startedAt: manifest.startedAt,
  }
}

/**
 * Embed every wiki content page that isn't already indexed (or re-embed
 * all when `force === true`). Driven from Settings → Embedding or on
 * first enable. Skips structural pages (index / log / overview /
 * purpose / schema) — they're aggregate views, not retrieval targets.
 */
export async function embedAllPages(
  projectPath: string,
  cfg: EmbeddingConfig,
  onProgress?: (done: number, total: number) => void,
  options?: { clearExisting?: boolean },
): Promise<number> {
  if (!cfg.enabled || !cfg.model) return 0
  lastEmbeddingError = null

  const pp = normalizePath(projectPath)
  setEmbeddingReindexState({ kind: "running", projectPath: pp, done: 0, total: 0 })

  let tree: FileNode[]
  try {
    tree = await listDirectory(`${pp}/wiki`)
  } catch {
    if (options?.clearExisting) {
      const message = "Could not read wiki tree; existing index was left unchanged."
      setEmbeddingReindexState({ kind: "error", projectPath: pp, message })
      throw new Error(message)
    }
    setEmbeddingReindexState({ kind: "done", projectPath: pp, count: 0 })
    return 0
  }

  const mdFiles: { id: string; path: string }[] = []
  function walk(nodes: FileNode[]) {
    for (const node of nodes) {
      if (node.is_dir && node.children) {
        walk(node.children)
      } else if (!node.is_dir && /\.md$/i.test(node.name)) {
        const stem = node.name.replace(/\.md$/i, "")
        if (!["index", "log", "overview", "purpose", "schema"].includes(stem)) {
          mdFiles.push({ id: wikiPageIdFromPath(pp, node.path), path: node.path })
        }
      }
    }
  }
  walk(tree)
  const scheduleEmbedding = createAsyncLimiter(cfg.concurrency)
  // LanceDB page replacement is intentionally serialized. The configured
  // concurrency applies to outbound embedding HTTP, not database writers.
  const scheduleVectorWrite = createAsyncLimiter(1)

  if (options?.clearExisting) {
    if (mdFiles.length === 0) {
      const existingChunks = await vectorCountChunks(pp).catch(() => 0)
      if (existingChunks > 0) {
        throwEmbeddingReindexError(
          pp,
          `Wiki tree returned no content pages, but ${existingChunks} chunks are currently indexed. Existing index was left unchanged.`,
        )
      }
      await clearChunkVectorTable(pp)
      await dropLegacyVectorTableBestEffort(pp)
      setEmbeddingReindexState({ kind: "done", projectPath: pp, count: 0 })
      return 0
    }

    // Forced rebuild. Never clear the whole chunk table up front: replacing
    // each page's vectors individually and checkpointing progress in a
    // manifest means a transient failure (e.g. HTTP 429) or a killed app
    // resumes from the pages that are still pending instead of restarting
    // a multi-thousand-page rebuild from scratch.
    const fingerprint = embeddingReindexFingerprint(cfg)
    const currentIds = new Set(mdFiles.map((f) => f.id))
    const fileById = new Map<string, { id: string; path: string }>()
    for (const file of mdFiles) fileById.set(file.id, file)

    let manifest: EmbeddingReindexManifest
    const stored = await readEmbeddingReindexManifest(pp)
    if (stored && stored.fingerprint === fingerprint) {
      const done = stored.done.filter((id) => currentIds.has(id))
      const doneSet = new Set(done)
      const empty = stored.empty.filter((id) => currentIds.has(id) && !doneSet.has(id))
      const emptySet = new Set(empty)
      const pending = mdFiles
        .map((f) => f.id)
        .filter((id) => !doneSet.has(id) && !emptySet.has(id))
      manifest = {
        version: EMBEDDING_REINDEX_MANIFEST_VERSION,
        fingerprint,
        startedAt: stored.startedAt || new Date().toISOString(),
        done,
        empty,
        pending,
      }
      console.log(
        `[Embedding] Resuming re-index: ${done.length + empty.length} page(s) already done, ${pending.length} pending`,
      )
    } else {
      manifest = {
        version: EMBEDDING_REINDEX_MANIFEST_VERSION,
        fingerprint,
        startedAt: new Date().toISOString(),
        done: [],
        empty: [],
        pending: mdFiles.map((f) => f.id),
      }
    }

    try {
      await writeEmbeddingReindexManifest(pp, manifest)
    } catch (err) {
      throwEmbeddingReindexError(
        pp,
        `Could not write the embedding re-index checkpoint (${err instanceof Error ? err.message : String(err)}). Existing index was left unchanged.`,
      )
    }

    let pendingFiles = manifest.pending
      .map((id) => fileById.get(id))
      .filter((file): file is { id: string; path: string } => Boolean(file))
    const total = mdFiles.length

    // A stale chunk table created by an embedding model with another
    // dimension (e.g. an old 1024-dim index vs a 2048-dim model) cannot
    // accept new vectors: LanceDB rejects every append with "Append with
    // different schema", so all pages would fail and progress would stay
    // at 0/N. Probe the current model's dimension and, on mismatch, drop
    // the incompatible table and restart the checkpoint with every page
    // pending. A matching table is left untouched so failed pages keep
    // their previous vectors for resume.
    if (pendingFiles.length > 0) {
      const existingDim = await vectorChunkTableDim(pp)
      if (existingDim !== null) {
        const sample = await fetchEmbedding("embedding dimension probe", cfg)
        const modelDim = sample && sample.length > 0 ? sample.length : null
        if (modelDim !== null && modelDim !== existingDim) {
          console.warn(
            `[Embedding] Existing index stores ${existingDim}-dim vectors but the embedding model returns ${modelDim}-dim vectors; rebuilding the chunk table from scratch.`,
          )
          try {
            await clearChunkVectorTable(pp)
            manifest.done = []
            manifest.empty = []
            manifest.pending = mdFiles.map((f) => f.id)
            pendingFiles = manifest.pending
              .map((id) => fileById.get(id))
              .filter((file): file is { id: string; path: string } => Boolean(file))
            await writeEmbeddingReindexManifest(pp, manifest)
          } catch (err) {
            throwEmbeddingReindexError(
              pp,
              `Could not reset the index after an embedding dimension change (${err instanceof Error ? err.message : String(err)}). Existing index was left unchanged.`,
            )
          }
        }
      }
    }

    const failures: string[] = []
    let written = 0
    let dirtyPages = 0
    let lastSaveAt = Date.now()
    let saveChain: Promise<boolean> = Promise.resolve(true)

    const persistManifest = (): Promise<boolean> => {
      saveChain = saveChain.then(async () => {
        try {
          await writeEmbeddingReindexManifest(pp, manifest)
          dirtyPages = 0
          lastSaveAt = Date.now()
          return true
        } catch (err) {
          console.warn(
            `[Embedding] Failed to save embedding re-index checkpoint: ${err instanceof Error ? err.message : String(err)}`,
          )
          return false
        }
      })
      return saveChain
    }

    setEmbeddingReindexState({
      kind: "running",
      projectPath: pp,
      done: manifest.done.length + manifest.empty.length,
      total,
      failed: 0,
    })

    await parallelForEach(pendingFiles, cfg.concurrency, async (file) => {
      try {
        const content = await readFile(file.path)
        const title = extractEmbeddingTitle(content, file.id)
        const prepared = await preparePageEmbeddingRowsWithRetry(
          file.id,
          title,
          content,
          cfg,
          3,
          scheduleEmbedding,
        )
        if (prepared.status === "ready") {
          if (prepared.page.failedChunks > 0) {
            const reason = getLastEmbeddingError()
            failures.push(
              `${file.id}: ${prepared.page.failedChunks} of ${prepared.page.chunkCount} chunks failed to embed${reason ? ` (${reason})` : ""}`,
            )
          } else {
            // A failure here leaves the page's previous vectors untouched:
            // vector_upsert_chunks replaces a page atomically, so a failed
            // chunk or write never loses what was already indexed.
            await scheduleVectorWrite(() => vectorUpsertPageChunks(pp, file.id, prepared.page.rows))
            manifest.done.push(file.id)
            manifest.pending = manifest.pending.filter((id) => id !== file.id)
            written++
            console.log(
              `[Embedding] Rebuilt "${file.id}": ${prepared.page.rows.length}/${prepared.page.chunkCount} chunks (${prepared.page.failedChunks} skipped)`,
            )
          }
        } else if (prepared.status === "empty") {
          manifest.empty.push(file.id)
          manifest.pending = manifest.pending.filter((id) => id !== file.id)
        } else if (prepared.status === "failed") {
          failures.push(`${file.id}: ${prepared.reason}`)
        }
      } catch (err) {
        failures.push(`${file.id}: ${err instanceof Error ? err.message : String(err)}`)
      }
      const done = manifest.done.length + manifest.empty.length
      setEmbeddingReindexState({
        kind: "running",
        projectPath: pp,
        done,
        total,
        failed: failures.length,
        message: failures[0],
      })
      if (onProgress) onProgress(done, total)
      dirtyPages++
      if (
        dirtyPages >= REINDEX_MANIFEST_SAVE_PAGE_INTERVAL
        || Date.now() - lastSaveAt >= REINDEX_MANIFEST_SAVE_INTERVAL_MS
      ) {
        await persistManifest()
      }
    })
    await saveChain

    if (failures.length > 0) {
      const saved = await persistManifest()
      if (written > 0) await optimizeChunkVectorTableBestEffort(pp)
      const resumeHint = saved
        ? "progress was saved; re-index again to retry only the failed pages"
        : "the progress checkpoint could not be saved, so re-indexing will restart from scratch"
      const error = `${failures.length} of ${total} pages could not be embedded (${failures[0]}). ${written} successful page(s) were updated; failed pages kept their previous vectors and can be retried; ${resumeHint}.`
      setEmbeddingReindexState({ kind: "error", projectPath: pp, message: error })
      throw new Error(error)
    }

    if (manifest.done.length === 0) {
      const existingChunks = await vectorCountChunks(pp).catch(() => 0)
      if (existingChunks > 0) {
        throwEmbeddingReindexError(
          pp,
          `Wiki tree has only empty content pages, but ${existingChunks} chunks are currently indexed. Existing index was left unchanged.`,
        )
      }
    }

    // Drop vectors for pages whose Markdown has no chunks and for pages
    // that disappeared from the wiki tree since they were indexed.
    const idsToDelete = new Set<string>(manifest.empty)
    try {
      const indexedPages = await vectorListChunkPages(pp)
      for (const id of indexedPages) {
        if (!currentIds.has(id)) idsToDelete.add(id)
      }
    } catch (err) {
      console.warn(
        `[Embedding] Could not list indexed pages for stale-vector cleanup: ${err instanceof Error ? err.message : String(err)}`,
      )
    }
    for (const id of idsToDelete) {
      try {
        await vectorDeletePage(pp, id)
      } catch (err) {
        console.warn(
          `[Embedding] Failed to remove vectors for "${id}": ${err instanceof Error ? err.message : String(err)}`,
        )
      }
    }

    if (written > 0) {
      await optimizeChunkVectorTableBestEffort(pp)
    }
    // Forced rebuild succeeded, so the legacy v1 per-page table is obsolete
    // even when every readable content page was empty and no v2 rows were
    // written. Keep this outside the `written > 0` optimization guard.
    await dropLegacyVectorTableBestEffort(pp)
    await deleteEmbeddingReindexManifestBestEffort(pp)

    setEmbeddingReindexState({ kind: "done", projectPath: pp, count: written })
    return written
  }

  let done = 0
  let indexed = 0
  await parallelForEach(mdFiles, cfg.concurrency, async (file) => {
    try {
      const content = await readFile(file.path)
      const title = extractEmbeddingTitle(content, file.id)
      const prepared = await preparePageEmbeddingRows(file.id, title, content, cfg, scheduleEmbedding)
      if (prepared.status === "ready") {
        await scheduleVectorWrite(() => vectorUpsertPageChunks(pp, file.id, prepared.page.rows))
        indexed++
      }
    } catch {
      // skip — individual file failure doesn't halt the batch
    }
    done++
    setEmbeddingReindexState({ kind: "running", projectPath: pp, done, total: mdFiles.length })
    if (onProgress) onProgress(done, mdFiles.length)
  })

  if (indexed > 0) {
    await optimizeChunkVectorTableBestEffort(pp)
  }

  setEmbeddingReindexState({ kind: "done", projectPath: pp, count: indexed })
  return indexed
}

/**
 * Vector search over the v2 chunk store, shaped to stay API-compatible
 * with the pre-0.3.11 per-page interface. Under the hood:
 *   1. Embed the query.
 *   2. Over-fetch top-K × 3 chunks.
 *   3. Group by page_id; score each page as max(chunk_scores) plus
 *      0.3 × sum of the other chunks' scores (bounded — capped at
 *      1.0 - max_score), so a page with two good chunks outranks a
 *      page with one equally-good chunk and a weaker one.
 *   4. Sort pages by score, return top-K.
 *
 * The optional `matchedChunks` field gives callers the raw chunk
 * context when they want to surface "matched in this section" in
 * the UI. Existing callers can ignore it.
 */
export interface PageSearchResult {
  id: string
  score: number
  matchedChunks?: Array<{ text: string; headingPath: string; score: number }>
}

export async function searchByEmbedding(
  projectPath: string,
  query: string,
  cfg: EmbeddingConfig,
  topK: number = 10,
): Promise<PageSearchResult[]> {
  if (!cfg.enabled || !cfg.model) return []

  const queryEmb = await fetchEmbedding(query, cfg)
  if (!queryEmb) return []

  const t0 = performance.now()
  let rawChunks: ChunkSearchResult[] = []
  try {
    rawChunks = await vectorSearchChunks(projectPath, queryEmb, Math.max(topK * 3, 30))
  } catch (err) {
    console.log(`[Embedding] LanceDB chunk search failed: ${err instanceof Error ? err.message : err}`)
    return []
  }
  if (rawChunks.length === 0) return []

  // Group by page; keep every matched chunk's score so we can compute
  // a blended per-page score.
  const byPage = new Map<string, ChunkSearchResult[]>()
  for (const c of rawChunks) {
    const bucket = byPage.get(c.page_id)
    if (bucket) bucket.push(c)
    else byPage.set(c.page_id, [c])
  }

  const ranked: PageSearchResult[] = []
  for (const [pageId, chunks] of byPage.entries()) {
    chunks.sort((a, b) => b.score - a.score)
    const top = chunks[0].score
    const tail = chunks.slice(1).reduce((sum, c) => sum + c.score, 0)
    // Cap the tail contribution so many-weak-chunks can't drown a
    // single-strong-chunk page. 0.3 weight is empirical; adjust later
    // with real data.
    const blended = top + Math.min(tail * 0.3, Math.max(0, 1 - top))
    ranked.push({
      id: pageId,
      score: blended,
      matchedChunks: chunks.slice(0, 3).map((c) => ({
        text: c.chunk_text,
        headingPath: c.heading_path,
        score: c.score,
      })),
    })
  }
  ranked.sort((a, b) => b.score - a.score)

  const elapsed = Math.round(performance.now() - t0)
  console.log(
    `[Embedding] LanceDB chunk search: ${rawChunks.length} chunks → ${ranked.length} pages in ${elapsed}ms`,
  )

  return ranked.slice(0, topK)
}

/**
 * Remove a page's embeddings from the v2 index. Called from the
 * source-delete flow so orphaned chunks don't pollute future searches.
 */
export async function removePageEmbedding(
  projectPath: string,
  pageId: string,
): Promise<void> {
  try {
    await vectorDeletePage(projectPath, pageId)
    await removeLegacyVectorIdIfSafe(projectPath, pageId)
  } catch {
    // non-critical
  }
}

/**
 * Total chunks in the v2 index. Surfaces "N chunks indexed" status
 * in Settings.
 */
export async function getEmbeddingCount(projectPath: string): Promise<number> {
  try {
    return await vectorCountChunks(projectPath)
  } catch {
    return 0
  }
}
