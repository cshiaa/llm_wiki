import { diffLines } from "diff"

export type FileDiffLineKind = "context" | "added" | "removed"

export interface FileDiffLine {
  kind: FileDiffLineKind
  /** Line text without the trailing newline. */
  content: string
  /** 1-based line number in the older version, or null for added lines. */
  oldLine: number | null
  /** 1-based line number in the newer version, or null for removed lines. */
  newLine: number | null
}

export interface FileDiffHunk {
  /** Unified-diff style range header, e.g. `@@ -8,4 +8,5 @@`. */
  header: string
  lines: FileDiffLine[]
}

export interface FileDiffOptions {
  contextLines?: number
  maxLines?: number
  maxChars?: number
}

export interface FileDiffResult {
  hunks: FileDiffHunk[]
  additions: number
  deletions: number
  /** True when the bounded rendering stopped before every hunk was emitted. */
  truncated: boolean
  identical: boolean
}

const DEFAULT_CONTEXT_LINES = 3
const DEFAULT_MAX_LINES = 400
const DEFAULT_MAX_CHARS = 48_000

function normalizeText(value: string): string {
  return value.replace(/\r\n/g, "\n").replace(/\r/g, "\n")
}

function splitPartLines(value: string): string[] {
  if (!value) return []
  const lines = value.split("\n")
  // jsdiff keeps the trailing newline on each line; drop the empty tail it
  // produces when splitting a multi-line part.
  if (lines.length > 0 && lines[lines.length - 1] === "") lines.pop()
  return lines
}

/**
 * Line-based diff for the file history panel. Unlike
 * `summarizeAgentFileChange` (a single prefix/suffix hunk sized for chat
 * previews), this emits real line hunks with line numbers so unrelated edits
 * far apart in a long page stay readable. Output is bounded by `maxLines` /
 * `maxChars`; `additions` and `deletions` always count the whole diff.
 */
export function buildFileDiff(
  before: string,
  after: string,
  options: FileDiffOptions = {},
): FileDiffResult {
  const contextLines = Math.max(0, options.contextLines ?? DEFAULT_CONTEXT_LINES)
  const maxLines = options.maxLines ?? DEFAULT_MAX_LINES
  const maxChars = options.maxChars ?? DEFAULT_MAX_CHARS
  const oldText = normalizeText(before)
  const newText = normalizeText(after)

  const parts = diffLines(oldText, newText, { ignoreNewlineAtEof: true })
  const all: FileDiffLine[] = []
  let oldLine = 1
  let newLine = 1
  let additions = 0
  let deletions = 0

  for (const part of parts) {
    for (const content of splitPartLines(part.value)) {
      if (part.added) {
        all.push({ kind: "added", content, oldLine: null, newLine: newLine++ })
        additions += 1
      } else if (part.removed) {
        all.push({ kind: "removed", content, oldLine: oldLine++, newLine: null })
        deletions += 1
      } else {
        all.push({ kind: "context", content, oldLine: oldLine++, newLine: newLine++ })
      }
    }
  }

  if (additions === 0 && deletions === 0) {
    return { hunks: [], additions: 0, deletions: 0, truncated: false, identical: true }
  }

  // Expand every changed line by the requested context and merge overlapping
  // ranges into hunks.
  const ranges: Array<[number, number]> = []
  all.forEach((line, index) => {
    if (line.kind === "context") return
    const start = Math.max(0, index - contextLines)
    const end = Math.min(all.length - 1, index + contextLines)
    const last = ranges[ranges.length - 1]
    if (last && start <= last[1] + 1) {
      last[1] = Math.max(last[1], end)
    } else {
      ranges.push([start, end])
    }
  })

  // Line counters before each entry let each hunk compute its start/count
  // without rescanning the file.
  const oldBefore = new Array<number>(all.length + 1).fill(0)
  const newBefore = new Array<number>(all.length + 1).fill(0)
  for (let index = 0; index < all.length; index += 1) {
    oldBefore[index + 1] = oldBefore[index] + (all[index].kind === "added" ? 0 : 1)
    newBefore[index + 1] = newBefore[index] + (all[index].kind === "removed" ? 0 : 1)
  }

  const hunks: FileDiffHunk[] = []
  let renderedLines = 0
  let renderedChars = 0
  let truncated = false

  for (const [start, end] of ranges) {
    const oldCount = oldBefore[end + 1] - oldBefore[start]
    const newCount = newBefore[end + 1] - newBefore[start]
    const header = `@@ -${oldBefore[start] + 1},${oldCount} +${newBefore[start] + 1},${newCount} @@`
    const hunk: FileDiffHunk = { header, lines: [] }

    for (const line of all.slice(start, end + 1)) {
      renderedLines += 1
      renderedChars += line.content.length + 1
      if (renderedLines > maxLines || renderedChars > maxChars) {
        truncated = true
        break
      }
      hunk.lines.push(line)
    }

    if (hunk.lines.length > 0) hunks.push(hunk)
    if (truncated) break
  }

  return { hunks, additions, deletions, truncated, identical: false }
}
