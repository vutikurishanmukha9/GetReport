# GetReport frontend foundation audit

December 21, 2026

## Verdict

**The product foundation is sound, with blocking gaps in reliability.** GetReport has a clear primary task, reusable navigation, and a browser-tested path from CSV upload to PDF. The active audit can still be overwritten by a late response, an unresponsive status stream can leave users waiting, and blocked browser storage can stop a route from loading. Fix those before adding more workflows to the same foundation.

## Scope and evidence

Reviewed the current local frontend across all 13 rendered routes, including the home and product pages, Workspace, report and export flows, BI and SQL Studio, Audit History, Contact, legal pages, and the not-found route. The deeper interaction review concentrated on the upload-to-report journey and analytics. Evidence comes from source review, the production build, the local test suite, three targeted probes, and the GitHub browser run for the merged CI baseline.

- `npm test` passed all 45 tests across eight files. `npm run typecheck` passed. `npm run lint` exited successfully with 0 errors and 47 warnings.
- The production build passed. Its manifest was used to measure static route dependencies. The two largest individual chunks were flagged by Vite.
- Three temporary controlled tests reproduced the late audit response, silent initial event stream, and unavailable session storage behaviors. The probes were removed after the checks.
- The [post-merge Chromium smoke run](https://github.com/vutikurishanmukha9/GetReport/actions/runs/50617532917) passed CSV upload, issue approval, BI chart and table display, and PDF download on the merged baseline. Local changes were checked separately.
- Current full-route browser rendering, keyboard and screen-reader walkthroughs, and measured production performance remain verification gaps.

## First principles scorecard

Scores use 0 for broken, 1 for weak, 2 for mixed, 3 for strong, and 4 for excellent and verified. Unverified coverage is marked separately.

| Principle | Score | Evidence |
|---|---:|---|
| Clear purpose and next action | 3 | The homepage names the job and gives users a workspace CTA and sample-data entry. Features, How it works, Examples, and Docs support discovery. |
| Hierarchy and readability | 3 | The home opening has a clear heading and CTA hierarchy. Product and application routes use semantic page regions, headings, and named controls. A full rendered typography review remains open. |
| Task flow and user control | 3 | The main flow connects staging, explicit approval, analysis, BI, and export. Audit History offers search and separates loading, empty, and error states. |
| Accessibility | 2 | Shared skip links, Radix controls, focus styles, status announcements, and reduced-motion handling are present. Route and workflow focus handoff is incomplete. Seven sampled light and dark token pairs measured 6.9:1 or higher. |
| Responsive reflow | 2 | The hero uses width and height, and BI has mobile chart and controls views. The latest user screenshot shows the hero actions and note fitting in a normal browser window. Dense tools and dialogs still need a 320 CSS pixel and zoom check. |
| Data correctness and recovery | 1 | Late status updates cross audit boundaries in the hook. A silent stream can stall progress. Browser storage failure can stop route loading. |
| Performance and delivery | 2 | Routes and BI chart code are split. The homepage still loads a substantial shared bundle, and the repository has no first-load performance budget. Build sizes are available, real-user timing is unverified. |
| Design-system consistency | 2 | Shared components and base tokens exist alongside separate home and navigation token sets. Core application behaviors still concentrate in large components and one API module. |
| User trust and data handling | 2 | Explicit approval and audit history support trust. Browser-persisted SQL worksheets and history are absent from the privacy page’s description of storage. |
| Verification and regression prevention | 2 | Type checks, lint, component tests, a build, and a Chromium smoke test are established. Error paths, mobile layouts, keyboard journeys, and performance have limited automated coverage. |

## Findings

| ID | Severity | Evidence and impact | Correction |
|---|---|---|---|
| F01 | High | `Frontend/src/hooks/useTaskStatus.ts:92`, `:109`, `:151`, and `:223`. A controlled test switches from audit A to audit B and then resolves A’s outstanding request. The hook replaces B’s status with A’s completed status. `Frontend/src/components/FileUpload.tsx:77` consumes these events using the active task ID, which creates a risk of applying a previous result to the current audit flow. | Cancel in-flight polling on disconnect and task changes. Guard all status sources against the active task and run generation before changing state or invoking callbacks. Add a regression for late responses. |
| F02 | High | `Frontend/src/hooks/useTaskStatus.ts:140`, `:229`, and `:232`. The initial request runs once. The SSE watchdog is armed after a frame arrives. With a silent initial stream and no error callback, the controlled test showed one request and unchanged progress after 60 seconds. | Start a first-frame timeout when the subscription begins. Keep polling single-flight, show an explicit reconnecting state, and preserve the staged input so users can recover. |
| F03 | High | `Frontend/src/lib/lazyWithRetry.ts:14`, `:18`, and `:40`. A throwing `sessionStorage.getItem` makes an otherwise valid route fail before its import executes. The same assumption exists in the preload handler at `Frontend/src/main.tsx:9`. | Make storage access optional and consolidate reload handling so ordinary navigation can load when browser storage is unavailable. |
| F04 | Medium | `Frontend/src/components/ScrollToTop.tsx:6` and `Frontend/src/pages/Workspace.tsx:130` reposition the viewport without an explicit focus handoff. `Frontend/src/components/FileUpload.tsx:307` and `:395` explicitly request smooth scrolling for review links. | Move focus to the new heading or main region on navigation and key workflow transitions. Respect reduced motion for JavaScript scrolling. Verify focus and announcements with a keyboard and screen reader. |
| F05 | Medium | `Frontend/vite.config.ts:31` groups most dependencies into a shared vendor chunk. The homepage’s static dependency graph totals about **253 KiB gzip JavaScript** and **27 KiB gzip CSS**, before fonts. The ECharts chunk is separately lazy-loaded and is about **370 KiB gzip**. These are startup and feature-loading costs, with user timing still to measure. | Profile first paint and chart opening on a constrained phone. Slim initial shared imports and measure selective chart registration. Set route-appropriate bundle budgets and track Core Web Vitals. |
| F06 | Medium | `Frontend/tsconfig.app.json:19` disables strict mode. ESLint allows the 47 current warnings. `Frontend/src/services/api.ts:137` casts response shape through generic typing, while `Frontend/src/components/FileUpload.tsx:77` keeps a separate phase state. The most sensitive workflow crosses these loose boundaries. | Introduce discriminated status payloads and validate critical responses at the API boundary. Add stricter TypeScript coverage to the audit state and API modules first. |
| F07 | Medium | `Frontend/src/index.css:6` and `:88` define base and header theme roles. `Frontend/src/styles/home.css:6` and `:195` define home and hero equivalents. Shared controls can pick up different role values across surfaces. | Consolidate spacing, control sizes, focus, and semantic colors into shared tokens. Retain the reference hero’s typography and background as scoped treatments. |
| F08 | Medium | `Frontend/src/components/sql-studio/persistence.ts:40` and `:69` write SQL text to browser local storage by audit ID. `Frontend/src/pages/PrivacyPolicy.tsx:58` describes server-side lifecycle without explaining this client-side persistence. | Describe what SQL Studio saves and for how long. Give users a clear way to clear local worksheets and history. Keep browser build variables public by design, including any `VITE_API_KEY` value used by `Frontend/src/services/api.ts:130`. Production secret configuration was not inspected. |
| F09 | Medium | `Frontend/e2e/playwright.config.mjs:20` uses one desktop Chromium configuration. `Frontend/e2e/audit-flow.spec.mjs:7` covers one successful audit journey. The three reproduced failures fall outside that scenario. | Add failure and recovery coverage for stale jobs, a dropped or silent stream, invalid or expired inputs, and blocked storage. Add narrow-viewport and keyboard browser tests before treating the suite as a release gate for those journeys. |
| F10 | Low | `Frontend/src/App.tsx:40` updates the page title for client routes. `Frontend/index.html:29` supplies one general description and social preview for all entry routes. | Provide route-specific metadata for public pages where indexing and sharing matter. |

## Priority order

1. **Now** Fix audit state ownership and recovery, then make routing work without session storage. Make the three reproductions fail on the old implementation and pass with the fixes.
2. **Next** Complete the keyboard and accessibility pass through upload, issue review, BI or SQL, and export. Cover key workflows at a 320 CSS pixel width, with browser zoom, in both themes, and on at least one additional browser engine. Establish and measure a first-load performance baseline.
3. **Later** Consolidate shared tokens and tighten the audited TypeScript boundaries. Improve public-page metadata once reliability and usability checks are established.

## References

- [WCAG 2.2 reflow](https://www.w3.org/WAI/WCAG22/Understanding/reflow) and [focus visibility with sticky content](https://www.w3.org/WAI/WCAG22/Understanding/focus-not-obscured-minimum.html)
- [Core Web Vitals and thresholds](https://web.dev/articles/vitals)
- [Vite’s browser environment-variable behavior](https://vite.dev/guide/env-and-mode#env-variables)
