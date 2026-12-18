import { describe, expect, it } from "vitest"
import { defaultBaseEntryId } from "./file-history-defaults"

describe("defaultBaseEntryId", () => {
  it("returns null when there is no history", () => {
    expect(defaultBaseEntryId([], "current")).toBeNull()
  })

  it("skips the newest snapshot when it equals the current content", () => {
    const entries = [
      { id: "newest", content: "current" },
      { id: "previous", content: "before" },
      { id: "oldest", content: "origin" },
    ]
    expect(defaultBaseEntryId(entries, "current")).toBe("previous")
  })

  it("uses the newest snapshot when the current draft is unsaved", () => {
    const entries = [
      { id: "newest", content: "saved" },
      { id: "previous", content: "before" },
    ]
    expect(defaultBaseEntryId(entries, "unsaved draft")).toBe("newest")
  })

  it("falls back to the newest entry when every snapshot matches", () => {
    const entries = [
      { id: "newest", content: "same" },
      { id: "previous", content: "same" },
    ]
    expect(defaultBaseEntryId(entries, "same")).toBe("newest")
  })
})
