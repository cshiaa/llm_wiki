import { beforeEach, describe, expect, it, vi } from "vitest"
import { hasConfiguredDeepResearchSources, hasConfiguredSearchProvider, resolveSearchConfig, webFetch, webSearch } from "./web-search"

const invokeMock = vi.hoisted(() => vi.fn())

vi.mock("@tauri-apps/api/core", () => ({
  invoke: invokeMock,
}))

describe("webSearch", () => {
  beforeEach(() => {
    invokeMock.mockReset()
  })

  it("delegates provider search to the Rust backend command", async () => {
    invokeMock.mockResolvedValueOnce([
      { title: "A", url: "https://example.com/a", snippet: "Alpha", source: "web" },
    ])

    const out = await webSearch("alpha", { provider: "tavily", apiKey: "tvly" }, 3)

    expect(invokeMock).toHaveBeenCalledWith("web_search", {
      query: "alpha",
      maxResults: 3,
      config: expect.objectContaining({
        provider: "tavily",
        apiKey: "tvly",
      }),
    })
    expect(out).toEqual([
      { title: "A", url: "https://example.com/a", snippet: "Alpha", source: "web" },
    ])
  })

  it("passes provider-specific config to Rust", async () => {
    invokeMock.mockResolvedValueOnce([])

    await webSearch(
      "ai policy",
      {
        provider: "serpapi",
        apiKey: "",
        providerConfigs: {
          tavily: { apiKey: "tavily-key" },
          serpapi: { apiKey: "serp-key", serpApiEngine: "google_news" },
        },
      },
      5,
    )

    expect(invokeMock).toHaveBeenCalledWith("web_search", {
      query: "ai policy",
      maxResults: 5,
      config: expect.objectContaining({
        provider: "serpapi",
        apiKey: "serp-key",
        serpApiEngine: "google_news",
      }),
    })
  })

  it("requires a configured search provider and key", async () => {
    await expect(webSearch("x", { provider: "none", apiKey: "" }, 5))
      .rejects.toThrow("Web search not configured")
    await expect(webSearch("x", { provider: "serpapi", apiKey: "" }, 5))
      .rejects.toThrow("Add an API key for the selected search provider")
    await expect(webSearch("x", { provider: "bocha", apiKey: "" }, 5))
      .rejects.toThrow("Add an API key for the selected search provider")
    await expect(webSearch("x", { provider: "deepseek", apiKey: "" }, 5))
      .rejects.toThrow("Add an API key for the selected search provider")
    await expect(webSearch("x", { provider: "doubao", apiKey: "" }, 5))
      .rejects.toThrow("Add an API key for the selected search provider")
    await expect(webSearch("x", { provider: "searxng", apiKey: "" }, 5))
      .rejects.toThrow("Add a SearXNG instance URL")
    await expect(webSearch("x", { provider: "ollama", apiKey: "" }, 5))
      .rejects.toThrow("Ollama Web Search API requires an Ollama API key")
    expect(invokeMock).not.toHaveBeenCalled()
  })

  it("resolves and forwards a stored Bocha provider key", async () => {
    invokeMock.mockResolvedValueOnce([])

    await webSearch("阿里巴巴 ESG 报告", {
      provider: "bocha",
      apiKey: "",
      providerConfigs: {
        bocha: { apiKey: "bocha-key" },
      },
    }, 12)

    expect(invokeMock).toHaveBeenCalledWith("web_search", {
      query: "阿里巴巴 ESG 报告",
      maxResults: 12,
      config: expect.objectContaining({
        provider: "bocha",
        apiKey: "bocha-key",
      }),
    })
  })

  it("treats key-free providers as configured", () => {
    expect(hasConfiguredSearchProvider({ provider: "searxng", apiKey: "", searXngUrl: "http://localhost:8080" })).toBe(true)
    expect(hasConfiguredSearchProvider({ provider: "firecrawl", apiKey: "" })).toBe(true)
  })

  it("requires an API key for DeepSeek and Doubao providers", () => {
    expect(hasConfiguredSearchProvider({ provider: "deepseek", apiKey: "" })).toBe(false)
    expect(hasConfiguredSearchProvider({ provider: "doubao", apiKey: "" })).toBe(false)
    expect(hasConfiguredSearchProvider({
      provider: "deepseek",
      apiKey: "",
      providerConfigs: { deepseek: { apiKey: "sk-deepseek" } },
    })).toBe(true)
    expect(hasConfiguredSearchProvider({
      provider: "doubao",
      apiKey: "",
      providerConfigs: { doubao: { apiKey: "volc-key" } },
    })).toBe(true)
  })

  it("forwards DeepSeek and Doubao overrides including a custom base URL", async () => {
    invokeMock.mockResolvedValue([])

    await webSearch("q1", {
      provider: "deepseek",
      apiKey: "",
      providerConfigs: { deepseek: { apiKey: "sk-deepseek", baseUrl: "https://gw.example.com" } },
    }, 8)
    expect(invokeMock).toHaveBeenLastCalledWith("web_search", {
      query: "q1",
      maxResults: 8,
      config: expect.objectContaining({
        provider: "deepseek",
        apiKey: "sk-deepseek",
        providerConfigs: expect.objectContaining({
          deepseek: expect.objectContaining({ baseUrl: "https://gw.example.com" }),
        }),
      }),
    })

    await webSearch("q2", {
      provider: "doubao",
      apiKey: "",
      providerConfigs: { doubao: { apiKey: "volc-key" } },
    }, 8)
    expect(invokeMock).toHaveBeenLastCalledWith("web_search", {
      query: "q2",
      maxResults: 8,
      config: expect.objectContaining({
        provider: "doubao",
        apiKey: "volc-key",
      }),
    })
  })

  it("does not leak a stale top-level Ollama URL into non-Ollama providers", () => {
    const resolved = resolveSearchConfig({
      provider: "firecrawl",
      apiKey: "",
      ollamaUrl: "http://localhost:11434",
    })

    expect(resolved.provider).toBe("firecrawl")
    expect(resolved.ollamaUrl).toBe("https://ollama.com")
  })

  it("tracks Deep Research source configuration independently from the active web provider", () => {
    expect(hasConfiguredDeepResearchSources({
      provider: "none",
      apiKey: "",
      deepResearchSource: "anytxt",
      anyTxt: { enabled: true, endpoint: "http://127.0.0.1:9920" },
    })).toBe(true)
    expect(hasConfiguredDeepResearchSources({
      provider: "none",
      apiKey: "",
      deepResearchSource: "both",
      anyTxt: { enabled: false, endpoint: "" },
    })).toBe(false)
  })
})

describe("webFetch", () => {
  beforeEach(() => {
    invokeMock.mockReset()
  })

  it("delegates page reading to the Rust fetch command with the resolved DeepSeek config", async () => {
    invokeMock.mockResolvedValueOnce({ title: "Page", content: "# Markdown" })

    const result = await webFetch("https://example.com/page", {
      provider: "deepseek",
      apiKey: "",
      providerConfigs: { deepseek: { apiKey: "sk-deepseek", baseUrl: "https://gw.example.com" } },
    })

    expect(invokeMock).toHaveBeenCalledWith("web_fetch", {
      url: "https://example.com/page",
      config: expect.objectContaining({
        provider: "deepseek",
        apiKey: "sk-deepseek",
        providerConfigs: expect.objectContaining({
          deepseek: expect.objectContaining({ baseUrl: "https://gw.example.com" }),
        }),
      }),
    })
    expect(result).toEqual({ title: "Page", content: "# Markdown" })
  })

  it("rejects when the active provider is not DeepSeek or key is blank", async () => {
    await expect(webFetch("https://example.com", { provider: "tavily", apiKey: "tvly" }))
      .rejects.toThrow(/DeepSeek/)
    await expect(webFetch("https://example.com", { provider: "deepseek", apiKey: "" }))
      .rejects.toThrow(/API key/)
    expect(invokeMock).not.toHaveBeenCalled()
  })
})
