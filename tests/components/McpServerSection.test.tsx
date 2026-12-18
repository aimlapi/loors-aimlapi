import { describe, expect, it, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { McpServerSection } from "../../src/components/inspector/sections/McpServerSection";
import type { InspectorCtx } from "../../src/components/inspector/nodeView";

const renderSection = () => {
  const updateNodeConfig = vi.fn();
  const ctx = {
    locale: "en",
    L: (en: string) => en,
    updateNodeTitle: vi.fn(),
    updateNodeConfig,
    mcpTools: null,
    mcpTesting: false,
    mcpError: null,
    handleTestMcp: vi.fn(),
    cfg: {},
    node: { id: "n1" },
  } as unknown as InspectorCtx;
  render(<McpServerSection ctx={ctx} />);
  return updateNodeConfig;
};

describe("McpServerSection presets", () => {
  it("fills the hosted AI/ML API server with a key reference, never a literal key", async () => {
    const updateNodeConfig = renderSection();
    await userEvent.click(screen.getByRole("button", { name: "AI/ML API" }));
    const config = updateNodeConfig.mock.calls[0][1];
    expect(config).toMatchObject({ serverName: "aimlapi", command: "", url: "https://mcp.aimlapi.com/mcp" });
    expect(new URL(config.url).host).toBe("mcp.aimlapi.com");
    expect(JSON.parse(config.headersJson)).toEqual({ Authorization: "Bearer ${AIMLAPI_API_KEY}" });
  });

  it("clears the remote URL and headers when a stdio preset is picked", async () => {
    const updateNodeConfig = renderSection();
    await userEvent.click(screen.getByRole("button", { name: "GitHub" }));
    expect(updateNodeConfig.mock.calls[0][1]).toMatchObject({ command: "npx", url: "", headersJson: "{}" });
  });
});
