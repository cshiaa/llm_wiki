import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { createPortal } from "react-dom"
import { useTranslation } from "react-i18next"
import { Clock3, Loader2, RotateCcw, X } from "lucide-react"
import { listFileHistory, restoreFileHistory, type FileHistoryEntry } from "@/commands/fs"
import { buildFileDiff } from "@/lib/file-diff"
import { defaultBaseEntryId } from "@/lib/file-history-defaults"
import { getFileName } from "@/lib/path-utils"
import { useWikiStore } from "@/stores/wiki-store"

const ACTOR_LABEL_KEYS: Record<string, string> = {
  human: "historyActorHuman",
  agent: "historyActorAgent",
  system: "historyActorSystem",
  baseline: "historyActorBaseline",
}

const ACTOR_BADGE_CLASSES: Record<string, string> = {
  human: "border-sky-500/30 bg-sky-500/10 text-sky-700 dark:text-sky-300",
  agent: "border-violet-500/30 bg-violet-500/10 text-violet-700 dark:text-violet-300",
  system: "border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-300",
  baseline: "border-border bg-muted text-muted-foreground",
}

const TOOL_LABEL_KEYS: Record<string, string> = {
  "ui.write_file": "uiWriteFile",
  "ui.write_file_atomic": "uiWriteFileAtomic",
  "editor.save": "editorSave",
  "agent.selection_edit": "agentSelectionEdit",
  "wiki.write_page": "wikiWritePage",
  "workspace.write_file": "workspaceWriteFile",
  "workspace.append_file": "workspaceAppendFile",
  "before.ui.write_file": "beforeSnapshot",
  "before.ui.write_file_atomic": "beforeSnapshot",
  "before.agent.selection_edit": "beforeSnapshot",
  "before.wiki.write_page": "beforeSnapshot",
  "before.workspace.write_file": "beforeSnapshot",
  "before.workspace.append_file": "beforeSnapshot",
  "before.history.restore": "beforeRestore",
  "ingest.write_page": "ingestWritePage",
  "ingest.write_source_summary": "ingestSourceSummary",
  "ingest.write_index": "ingestIndex",
  "ingest.write_overview": "ingestOverview",
  "ingest.write_log": "ingestLog",
  "ingest.migrate_source_summary": "ingestMigrateSummary",
  "ingest.write_parsed_output": "ingestParsedOutput",
  "dedup.write_page": "dedupPage",
  "dedup.write_index": "dedupIndex",
  "deep_research.write_report": "deepResearchReport",
  "enrich_wikilinks.write_page": "enrichWikilinks",
  "lint.write_page": "lintFix",
  "wiki_page_delete.write_page": "wikiPageDelete",
  "source_lifecycle.migrate_source": "sourceMigrate",
  "source_lifecycle.update_sources": "sourceUpdateSources",
  "source_lifecycle.update_page": "sourceUpdatePage",
  "source_lifecycle.write_log": "sourceLog",
  "url_import.write_source": "urlImport",
}

export function FileHistoryButton({
  filePath,
  currentContent,
  onRestored,
  iconOnly = false,
}: {
  filePath: string
  currentContent: string
  onRestored?: (content: string) => void
  iconOnly?: boolean
}) {
  const { t } = useTranslation()
  const project = useWikiStore((state) => state.project)
  const [open, setOpen] = useState(false)
  if (!project) return null

  return (
    <>
      <button
        type="button"
        onClick={() => setOpen(true)}
        title={t("preview.history")}
        aria-label={t("preview.history")}
        className={iconOnly
          ? "rounded-md border border-border/60 bg-background/90 p-1.5 text-muted-foreground shadow-sm hover:bg-accent hover:text-foreground"
          : "inline-flex items-center gap-1 rounded-md border border-border/60 bg-background/90 px-2 py-1 text-xs text-muted-foreground shadow-sm hover:bg-accent hover:text-foreground"}
      >
        <Clock3 className="h-3.5 w-3.5" />
        {!iconOnly && t("preview.history")}
      </button>
      {open && createPortal(
        <FileHistoryPanel
          filePath={filePath}
          currentContent={currentContent}
          onRestored={onRestored}
          onClose={() => setOpen(false)}
        />,
        document.body,
      )}
    </>
  )
}

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

export function FileHistoryPanel({
  filePath,
  currentContent,
  onRestored,
  onClose,
}: {
  filePath: string
  currentContent: string
  onRestored?: (content: string) => void
  onClose: () => void
}) {
  const { t } = useTranslation()
  const project = useWikiStore((state) => state.project)
  const openFileInPreview = useWikiStore((state) => state.openFileInPreview)
  const [entries, setEntries] = useState<FileHistoryEntry[]>([])
  const [liveContent, setLiveContent] = useState(currentContent)
  const [baseKey, setBaseKey] = useState("")
  const [targetKey, setTargetKey] = useState<string>("current")
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState("")
  const [restoring, setRestoring] = useState(false)
  const [confirmRestore, setConfirmRestore] = useState(false)
  const liveContentRef = useRef(currentContent)

  useEffect(() => {
    liveContentRef.current = currentContent
    setLiveContent(currentContent)
  }, [currentContent])

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose()
    }
    window.addEventListener("keydown", onKeyDown)
    return () => window.removeEventListener("keydown", onKeyDown)
  }, [onClose])

  useEffect(() => {
    if (!project) return
    let cancelled = false
    setLoading(true)
    setError("")
    listFileHistory(project.path, filePath)
      .then((list) => {
        if (cancelled) return
        setEntries(list)
        setBaseKey(defaultBaseEntryId(list, liveContentRef.current) ?? "")
        setTargetKey("current")
      })
      .catch((err) => {
        if (!cancelled) setError(t("preview.historyLoadFailed", { error: errorText(err) }))
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [filePath, project, t])

  const entryById = useMemo(
    () => new Map(entries.map((entry) => [entry.id, entry])),
    [entries],
  )
  const baseEntry = baseKey ? entryById.get(baseKey) ?? null : null
  const targetEntry = targetKey !== "current" ? entryById.get(targetKey) ?? null : null
  const targetContent = targetEntry ? targetEntry.content : liveContent
  const diff = useMemo(
    () => (baseEntry ? buildFileDiff(baseEntry.content, targetContent) : null),
    [baseEntry, targetContent],
  )

  const actorLabel = useCallback((actor: string) => {
    const key = ACTOR_LABEL_KEYS[actor]
    return key ? t(`preview.${key}`) : actor || t("preview.historyActorUnknown")
  }, [t])

  const toolLabel = useCallback((tool: string) => {
    const key = TOOL_LABEL_KEYS[tool]
    return key ? t(`preview.historyTools.${key}`) : tool
  }, [t])

  const optionLabel = useCallback(
    (entry: FileHistoryEntry) => `${new Date(entry.timestamp).toLocaleString()} · ${actorLabel(entry.author)}`,
    [actorLabel],
  )

  const selectTarget = useCallback((value: string) => {
    setConfirmRestore(false)
    setTargetKey(value)
    if (value !== "current" && value === baseKey) {
      const index = entries.findIndex((entry) => entry.id === value)
      const fallback = entries[index + 1] ?? entries.find((entry) => entry.id !== value) ?? null
      setBaseKey(fallback?.id ?? "")
    }
    if (value === "current" && !baseKey) {
      setBaseKey(defaultBaseEntryId(entries, liveContentRef.current) ?? "")
    }
  }, [baseKey, entries])

  const handleRestore = useCallback(async () => {
    if (!project || !targetEntry || restoring) return
    setRestoring(true)
    setError("")
    try {
      const content = await restoreFileHistory(project.path, filePath, targetEntry.id)
      liveContentRef.current = content
      setLiveContent(content)
      if (onRestored) onRestored(content)
      else openFileInPreview(filePath, content)
      useWikiStore.getState().bumpDataVersion()
      const list = await listFileHistory(project.path, filePath)
      setEntries(list)
      setTargetKey("current")
      setBaseKey(defaultBaseEntryId(list, content) ?? "")
      setConfirmRestore(false)
    } catch (err) {
      setError(t("preview.historyRestoreFailed", { error: errorText(err) }))
    } finally {
      setRestoring(false)
    }
  }, [filePath, onRestored, openFileInPreview, project, restoring, t, targetEntry])

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end bg-black/30"
      role="dialog"
      aria-modal="true"
      aria-label={t("preview.history")}
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose()
      }}
    >
      <aside
        className="flex h-full w-[min(64rem,95vw)] flex-col border-l border-border bg-background shadow-xl"
        data-testid="file-history-panel"
      >
        <header className="flex h-11 shrink-0 items-center gap-2 border-b border-border px-3">
          <Clock3 className="h-4 w-4 text-muted-foreground" />
          <h2 className="shrink-0 text-sm font-medium">{t("preview.history")}</h2>
          <span className="min-w-0 flex-1 truncate text-xs text-muted-foreground" title={filePath}>
            {getFileName(filePath)}
          </span>
          <button
            type="button"
            onClick={onClose}
            aria-label={t("common.close")}
            title={t("common.close")}
            className="shrink-0 rounded p-1 text-muted-foreground hover:bg-accent hover:text-foreground"
          >
            <X className="h-4 w-4" />
          </button>
        </header>

        <div className="flex min-h-0 flex-1">
          <aside className="flex w-60 shrink-0 flex-col overflow-y-auto border-r border-border p-2">
            {loading ? (
              <div className="flex h-24 items-center justify-center text-muted-foreground">
                <Loader2 className="h-4 w-4 animate-spin" />
              </div>
            ) : (
              <>
                <button
                  type="button"
                  onClick={() => selectTarget("current")}
                  className={`w-full rounded border px-2 py-2 text-left text-xs ${targetKey === "current" ? "border-primary bg-primary/5" : "border-transparent hover:bg-muted"}`}
                >
                  <div className="flex items-center gap-1.5">
                    <span className="inline-flex shrink-0 items-center rounded border border-emerald-500/30 bg-emerald-500/10 px-1.5 py-0.5 text-[10px] text-emerald-700 dark:text-emerald-300">
                      {t("preview.historyCurrent")}
                    </span>
                  </div>
                </button>
                <div className="mt-2 px-1 pb-1 text-[10px] uppercase tracking-wide text-muted-foreground">
                  {t("preview.historyCount", { count: entries.length })}
                </div>
                {entries.length === 0 ? (
                  <p className="px-1 py-2 text-xs text-muted-foreground">{t("preview.historyEmpty")}</p>
                ) : entries.map((entry) => (
                  <button
                    key={entry.id}
                    type="button"
                    onClick={() => selectTarget(entry.id)}
                    className={`mb-1 w-full rounded border px-2 py-2 text-left text-xs ${targetKey === entry.id ? "border-primary bg-primary/5" : "border-transparent hover:bg-muted"}`}
                  >
                    <div className="flex items-center gap-1.5">
                      <span className={`inline-flex shrink-0 items-center rounded border px-1.5 py-0.5 text-[10px] ${ACTOR_BADGE_CLASSES[entry.author] ?? ACTOR_BADGE_CLASSES.baseline}`}>
                        {actorLabel(entry.author)}
                      </span>
                      <span className="truncate text-[11px] text-muted-foreground" title={entry.tool}>
                        {toolLabel(entry.tool)}
                      </span>
                    </div>
                    <div className="mt-1 text-[10px] text-muted-foreground">
                      {new Date(entry.timestamp).toLocaleString()}
                    </div>
                    {entry.id === baseKey && (
                      <div className="mt-1 text-[10px] text-primary">{t("preview.historyCompareFrom")}</div>
                    )}
                  </button>
                ))}
              </>
            )}
          </aside>

          <main className="flex min-w-0 flex-1 flex-col">
            <div className="flex flex-wrap items-center gap-2 border-b border-border px-3 py-2 text-xs">
              <label className="flex items-center gap-1 text-muted-foreground">
                {t("preview.historyCompareFrom")}
                <select
                  value={baseKey}
                  onChange={(event) => {
                    setBaseKey(event.target.value)
                    setConfirmRestore(false)
                  }}
                  disabled={loading || entries.length === 0}
                  className="max-w-52 rounded border border-input bg-background px-1.5 py-1 text-xs text-foreground"
                >
                  {entries.length === 0 && <option value="">—</option>}
                  {entries.map((entry) => (
                    <option key={entry.id} value={entry.id}>{optionLabel(entry)}</option>
                  ))}
                </select>
              </label>
              <span className="text-muted-foreground">→</span>
              <label className="flex items-center gap-1 text-muted-foreground">
                {t("preview.historyCompareTo")}
                <select
                  value={targetKey}
                  onChange={(event) => selectTarget(event.target.value)}
                  disabled={loading}
                  className="max-w-52 rounded border border-input bg-background px-1.5 py-1 text-xs text-foreground"
                >
                  <option value="current">{t("preview.historyCurrent")}</option>
                  {entries.map((entry) => (
                    <option key={entry.id} value={entry.id}>{optionLabel(entry)}</option>
                  ))}
                </select>
              </label>
              <div className="ml-auto flex items-center gap-2">
                {diff && !diff.identical && (
                  <span className="flex items-center gap-1.5 text-[11px] font-medium">
                    <span className="text-emerald-600 dark:text-emerald-400">
                      {t("preview.historyAdded", { count: diff.additions })}
                    </span>
                    <span className="text-rose-600 dark:text-rose-400">
                      {t("preview.historyRemoved", { count: diff.deletions })}
                    </span>
                  </span>
                )}
                {targetEntry && (
                  <button
                    type="button"
                    onClick={() => setConfirmRestore(true)}
                    disabled={restoring}
                    className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 text-xs hover:bg-accent disabled:opacity-50"
                  >
                    <RotateCcw className="h-3.5 w-3.5" />
                    {t("preview.historyRestore")}
                  </button>
                )}
              </div>
            </div>

            {confirmRestore && targetEntry && (
              <div className="flex flex-wrap items-center gap-2 border-b border-destructive/30 bg-destructive/5 px-3 py-2 text-xs">
                <span className="min-w-0 flex-1 text-destructive">{t("preview.historyRestoreConfirm")}</span>
                <button
                  type="button"
                  onClick={() => setConfirmRestore(false)}
                  disabled={restoring}
                  className="rounded-md border border-border bg-background px-2 py-1 hover:bg-accent disabled:opacity-50"
                >
                  {t("preview.historyRestoreCancel")}
                </button>
                <button
                  type="button"
                  onClick={() => void handleRestore()}
                  disabled={restoring}
                  className="inline-flex items-center gap-1 rounded-md bg-primary px-2 py-1 text-primary-foreground disabled:opacity-50"
                >
                  {restoring && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                  {restoring ? t("preview.historyRestoring") : t("preview.historyRestoreConfirmButton")}
                </button>
              </div>
            )}

            {error && (
              <p className="m-3 rounded-md border border-destructive/30 bg-destructive/5 p-2 text-xs text-destructive">{error}</p>
            )}

            <div className="min-h-0 flex-1 overflow-auto">
              {loading ? (
                <div className="flex h-full items-center justify-center text-muted-foreground">
                  <Loader2 className="h-5 w-5 animate-spin" />
                </div>
              ) : !baseEntry ? (
                <div className="grid h-full place-items-center px-6 text-center text-sm text-muted-foreground">
                  {entries.length === 0 ? t("preview.historyEmpty") : t("preview.historyNoPrevious")}
                </div>
              ) : diff?.identical ? (
                <div className="grid h-full place-items-center px-6 text-center text-sm text-muted-foreground">
                  {t("preview.historyIdentical")}
                </div>
              ) : diff ? (
                <div className="min-w-max font-mono text-xs leading-5">
                  {diff.hunks.map((hunk, hunkIndex) => (
                    <div key={`${hunkIndex}:${hunk.header}`} className="border-b border-border/50 last:border-b-0">
                      <div className="bg-muted/60 px-3 py-1 text-[11px] text-muted-foreground">{hunk.header}</div>
                      {hunk.lines.map((line, lineIndex) => (
                        <div
                          key={`${hunkIndex}:${lineIndex}`}
                          className={
                            line.kind === "added"
                              ? "flex bg-emerald-500/10 text-emerald-800 dark:text-emerald-300"
                              : line.kind === "removed"
                                ? "flex bg-rose-500/10 text-rose-800 dark:text-rose-300"
                                : "flex text-foreground/80"
                          }
                        >
                          <span className="w-10 shrink-0 select-none pr-1 text-right text-[10px] text-muted-foreground/70">
                            {line.oldLine ?? ""}
                          </span>
                          <span className="w-10 shrink-0 select-none pr-2 text-right text-[10px] text-muted-foreground/70">
                            {line.newLine ?? ""}
                          </span>
                          <span className="w-4 shrink-0 select-none text-center">
                            {line.kind === "added" ? "+" : line.kind === "removed" ? "−" : " "}
                          </span>
                          <span className="min-w-0 whitespace-pre-wrap break-words pr-3" dir="ltr">
                            {line.content || " "}
                          </span>
                        </div>
                      ))}
                    </div>
                  ))}
                  {diff.truncated && (
                    <p className="p-3 text-xs text-muted-foreground">{t("preview.historyTruncated")}</p>
                  )}
                </div>
              ) : null}
            </div>
          </main>
        </div>
      </aside>
    </div>
  )
}
