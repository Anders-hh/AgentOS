# Design System Master: AgentOS (v2 · Obsidian Swiss)

> Approved & persisted Source of Truth following `ui-ux-pro-max`, `design-system` (3-layer tokens), and `ui-styling`.

## 1. Aesthetic & Layout Direction
- **Style:** Minimalism & Swiss Style (Vercel / Linear monochrome engineering precision)
- **Primary Brand Color:** Pure Obsidian `#09090B` — **no default bright blue anywhere**
- **Signal Colors Only:** Emerald `#059669` (passed/approved), Amber `#D97706` (warning/circuit-breaker), Rose `#DC2626` (high-risk/error)
- **Builder Layout (Plan B):** Full-width centered main stage (`max-width: 1200px`) + lightweight topbar Build History selector + `+ 新建构建` right slide-over configuration drawer
- **Signature Visual Element:** 5-step pipeline canvas with subtle Dot Grid (`18px` pitch) and hairline node connectors
- **No AI Slop:** Zero gratuitous helper captions, zero decorative pills, zero radial background glows, zero gradient buttons, zero inline hardcoded hex in JS

## 2. Three-Layer Color Tokens (WCAG AA >= 4.5:1)
- **Primitives:** `--zinc-50: #FAFAFA`, `--zinc-100: #F4F4F5`, `--zinc-200: #E4E4E7`, `--zinc-300: #D4D4D8`, `--zinc-500: #71717A`, `--zinc-700: #3F3F46`, `--zinc-950: #09090B`
- **Semantics:** `--bg-canvas`, `--bg-surface`, `--bg-subtle`, `--text-primary`, `--text-secondary`, `--text-muted`, `--border-subtle`, `--border-strong`, `--color-primary` (`#09090B`), `--color-success`, `--color-warning`, `--color-danger`
- **Components:** `--btn-primary-bg`, `--card-bg`, `--card-border`, `--card-radius: 12px`, `--control-radius: 8px`

## 3. Typography
- **UI & Headings:** `Plus Jakarta Sans`, `PingFang SC`, `Microsoft YaHei`, `system-ui`, sans-serif
- **Metrics & Code:** `JetBrains Mono`, `Fira Code`, monospace (`tabular-nums`)
- **Minimum font size:** `12px` across all UI elements
