# Shared Conscious + SWI UI Design System & Integration Architecture

This document records what was extracted from **Conscious** (`Conscious-main`) and how SWI's frontend (`swi/web/`) has been modularized so both applications feel like sections of one product today and can converge seamlessly into a single UI shell later without merging their backends.

## 1. Visual Language Extracted from Conscious

- **Environment & Surfaces**: Dark navy-black void (`#04070E`), radial cobalt atmospheric depth (`rgba(37, 99, 235, 0.14–0.16)`), elevated dark modals (`#081022`), frosted backdrop control drawer (`rgba(4, 7, 14, 0.92)` + `backdrop-filter`), panel cards (`rgba(7, 12, 23, 0.82)`), and inset control wells (`#0A1120`).
- **Accent Spectrum**: Primary cobalt (`#2563EB` hover `#1D4ED8`), electric sky/cyan highlights (`#38BDF8`, `#60A5FA`, `#BAE6FD`, `#E0F2FE`), subtle sky hairline borders (`rgba(56, 189, 248, 0.14–0.42)`).
- **Typography Hierarchy**: `"Outfit"` for display headings (`text-balance`, tight tracking), `"Plus Jakarta Sans"` for UI copy, `"JetBrains Mono"` with `tabular-nums` for file paths, tokens, line ranges, and snapshot versions.
- **Companion Identity ("Cera") & Effects**:
  - Obsidian/cobalt armored bust (`#0B1220` / `#162238` / `#4B6587` trim; switchable `obsidian`, `cobalt`, `alloy` finishes).
  - Cursor-following optical irises clamped inside titanium sockets, natural periodic blinking, idle gentle scan, and mode-responsive eyelid aperture/pupil scale (`standby`, `analyzing`, `focused`, `sleep`).
  - Dual tilted orbital neural halos with telemetry node markers, floating chest Control Core button (`Click core for Cera controls`), detached hover shadow/repulsor projection rings, and deep cobalt starfield + orbital arc backdrop.

## 2. Modular Frontend Boundaries (`swi/web/`)

| Directory | Responsibility | Future Shared-Suite Extraction Target |
| :--- | :--- | :--- |
| `swi/web/shared/tokens.css` | Color palette, typography, radii, elevation, dark-mode `color-scheme` tokens | Shared CSS token package (`@conscious/tokens`) matching `Conscious/src/index.css` |
| `swi/web/shared/components.css` | Topbar, glass cards, segmented controls, tabs, badges, native `<dialog>` styles | Shared primitive UI components across Conscious + SWI |
| `swi/web/shared/dom.js` | Safe XSS-free DOM helpers (`el`, `clearAndSet`, `statusBadge`, `createStore`) | Shared framework-agnostic DOM/state helpers |
| `swi/web/shared/markdown.js` | Pure-DOM Markdown renderer (`headings`, `strong`, lists, tables, code fences, safe links, inline file citations) | Shared XSS-proof Markdown renderer (zero `innerHTML`) across Conscious/SWI |
| `swi/web/shared/space-canvas.js` | Low-overhead 2D `<canvas>` starfield, cobalt aura, and orbital telemetry arcs | Unified ambient stage backdrop (replaces heavy always-on GPU loops when lighter mode is desired) |
| `swi/web/shared/cera-stage.js` | Lightweight vector-lit Cera companion rig with cursor-tracking eyes & core button | Shared lightweight Cera component fallback/companion alongside Conscious's Three.js `AgentStage3D` |
| `swi/web/shared/cera-control-drawer.js` | Reusable `Cera Control Centre` overlay drawer parameterized by host callbacks | Shared control drawer housing Atlassian actions in Conscious or workspace actions in SWI |
| `swi/web/services/swi-api.js` | Decoupled HTTP adapter for SWI REST endpoints (`/api/workspaces/*`, `/api/settings/providers`, `/api/fs/browse`) | SWI-only domain service (kept separate from Conscious's `consciousApi.ts` / `@forge/bridge`) |
| `swi/web/features/*.js` | SWI domain panels (`explorer.js`, `strategist.js`, `architecture.js`, `search.js`, `snapshots.js`, `diagnostics.js`, `dialogs.js`) | SWI vertical feature module mounted inside a unified suite shell later |

## 3. Conscious-to-SWI Adaptation Choices

- **Zero Build Step & Zero Heavy GPU Dependencies**: Instead of bundling React + Vite + Three.js (~600 KB+ + PMREM shader compilation) inside SWI's FastAPI-served static UI, SWI implements native ES modules and CSS `@layer` stylesheets plus a vector-lit SVG/2D-Canvas Cera & Space Stage. This runs instantaneously with zero Node runtime dependencies and low GPU usage while preserving Conscious's visual identity.
- **High-Density Workbench Preservation**: Conscious's 100vh hero layout was adapted into a compact, collapsible Presence Hero Band above SWI's persistent 3-pane workbench (`File Explorer | Tabbed Intelligence Views | Evidence Inspector`) so file browsing, Strategist Q&A, architecture inspection, and source verification remain immediately usable above the fold.
- **Accessibility & Reduced Motion**: Honors `prefers-reduced-motion: reduce`, includes both an explicit header `Pause Motion` toggle and a `Motion: Normal / Reduced` setting in the Cera Control Drawer, preserves `Sleep` mode pause semantics, locks `color-scheme: dark` for consistent native controls, and enforces XSS-safe DOM updates (`textContent` / `replaceChildren`) across all renderers.
