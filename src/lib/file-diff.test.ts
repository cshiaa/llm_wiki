import { describe, expect, it } from "vitest"
import { buildFileDiff } from "@/lib/file-diff"

describe("buildFileDiff", () => {
  it("reports identical content without hunks", () => {
    const result = buildFileDiff("# Title\n\nBody\n", "# Title\n\nBody\n")
    expect(result.identical).toBe(true)
    expect(result.hunks).toEqual([])
    expect(result.additions).toBe(0)
    expect(result.deletions).toBe(0)
  })

  it("ignores a missing trailing newline at end of file", () => {
    const result = buildFileDiff("# Title\nBody", "# Title\nBody\n")
    expect(result.identical).toBe(true)
  })

  it("produces one hunk with line numbers for a single line replacement", () => {
    const before = ["line 1", "line 2", "line 3", "line 4", "line 5", "line 6", "line 7", "line 8", "line 9"].join("\n")
    const after = ["line 1", "line 2", "line 3", "line 4", "line 5", "line 6", "line 7", "line 8", "line 9 (edited)"].join("\n")
    const result = buildFileDiff(before, after)
    expect(result.identical).toBe(false)
    expect(result.additions).toBe(1)
    expect(result.deletions).toBe(1)
    expect(result.hunks).toHaveLength(1)
    expect(result.hunks[0].header).toBe("@@ -6,4 +6,4 @@")
    expect(result.hunks[0].lines.map((line) => `${line.kind}:${line.content}`)).toEqual([
      "context:line 6",
      "context:line 7",
      "context:line 8",
      "removed:line 9",
      "added:line 9 (edited)",
    ])
    const removed = result.hunks[0].lines.find((line) => line.kind === "removed")!
    const added = result.hunks[0].lines.find((line) => line.kind === "added")!
    expect(removed.oldLine).toBe(9)
    expect(removed.newLine).toBeNull()
    expect(added.oldLine).toBeNull()
    expect(added.newLine).toBe(9)
  })

  it("splits distant changes into separate hunks", () => {
    const before = Array.from({ length: 40 }, (_, index) => `line ${index + 1}`).join("\n")
    const afterLines = before.split("\n")
    afterLines[0] = "changed first"
    afterLines[39] = "changed last"
    const result = buildFileDiff(before, afterLines.join("\n"))
    expect(result.hunks).toHaveLength(2)
    expect(result.hunks[0].header).toBe("@@ -1,4 +1,4 @@")
    expect(result.hunks[1].header).toBe("@@ -37,4 +37,4 @@")
    expect(result.hunks[0].lines[0]).toMatchObject({ kind: "removed", content: "line 1", oldLine: 1 })
    expect(result.hunks[1].lines[result.hunks[1].lines.length - 1]).toMatchObject({
      kind: "added",
      content: "changed last",
      newLine: 40,
    })
  })

  it("merges changes separated by narrow context gaps into one hunk", () => {
    const before = ["a1", "a2", "a3", "a4", "a5", "a6", "a7", "a8"].join("\n")
    const after = ["a1", "X", "a3", "a4", "a5", "a6", "a7", "a8"].join("\n")
    const result = buildFileDiff(before, after)
    expect(result.hunks).toHaveLength(1)
    expect(result.hunks[0].lines.map((line) => line.kind)).toEqual([
      "context", "removed", "added", "context", "context", "context",
    ])
  })

  it("treats an empty older version as all additions", () => {
    const result = buildFileDiff("", "# New\n\nBody\n")
    expect(result.additions).toBe(3)
    expect(result.deletions).toBe(0)
    expect(result.hunks).toHaveLength(1)
    expect(result.hunks[0].header).toBe("@@ -1,0 +1,3 @@")
    expect(result.hunks[0].lines.every((line) => line.kind === "added")).toBe(true)
  })

  it("treats an empty newer version as all removals", () => {
    const result = buildFileDiff("# Old\n\nBody", "")
    expect(result.deletions).toBe(3)
    expect(result.additions).toBe(0)
    expect(result.hunks[0].lines.every((line) => line.kind === "removed")).toBe(true)
  })

  it("normalizes CRLF line endings before comparing", () => {
    const result = buildFileDiff("a\r\nb\r\n", "a\nb\n")
    expect(result.identical).toBe(true)
  })

  it("truncates long output but keeps full change counters", () => {
    const before = ""
    const after = Array.from({ length: 50 }, (_, index) => `line ${index + 1}`).join("\n")
    const result = buildFileDiff(before, after, { maxLines: 10 })
    expect(result.truncated).toBe(true)
    expect(result.additions).toBe(50)
    expect(result.hunks.reduce((sum, hunk) => sum + hunk.lines.length, 0)).toBe(10)
  })
})
