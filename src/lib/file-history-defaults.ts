/**
 * Pick the default "previous version" for the history comparison: the newest
 * snapshot whose content differs from what is on screen now. After a normal
 * write the newest entry equals the current content, so the entry before it is
 * the real previous version. When nothing differs (for example a file that was
 * only ever restored to older content) fall back to the newest entry.
 */
export function defaultBaseEntryId(
  entries: readonly { id: string; content: string }[],
  currentContent: string,
): string | null {
  const previous = entries.find((entry) => entry.content !== currentContent)
  return previous?.id ?? entries[0]?.id ?? null
}
