# RoadSafe AI — Interactive Animated Smart-Road Background Report

## 1. Design Goal & Theme Preservation
- **Preserves the exact existing light/white RoadSafe AI theme** (`.streamlit/config.toml`: `base = "light"`, original white cards, deep-navy sidebar, original colours, fonts, buttons, and layouts untouched).
- Upgrades the simple CSS falling signs into a **4-layer, mouse-reactive, hover-glow, smart-road `<canvas>` environment** strictly behind the application (`pointer-events: none; z-index: 0; aria-hidden="true"`).
- **Zero backend, AI model, dataset, database, report, or workflow changes.**

## 2. Architecture (`dashboard/components/theme.py`)
- Uses a tiny zero-height `streamlit.components.v1.html(..., height=0, width=0)` bootstrapper that mounts ONE singleton `<canvas id="rs-interactive-road-bg">` into `window.parent.document.body` (`window.__rsRoadBg`).
- Because it is a singleton:
  - It **never spawns duplicate layers or animation loops** across Streamlit reruns or page switches.
  - It **never triggers Streamlit reruns** or interferes with forms, file uploads, buttons, or tables.
  - Zero external CDNs, zero heavy libraries, zero Python loops.

## 3. Four-Layer Depth, Motion & Interactivity
| Layer | Visual Elements | Parallax Factor | Opacity |
|---|---|---:|---:|
| **Layer 1** | Faint curved Bezier road bands, **moving dashed lane markings**, delicate network link lines between nearby nodes, and **3 tiny gliding vehicle silhouettes** | Subtle (`±10 px`) | `0.03–0.095` |
| **Layer 2** | Small distant Indian traffic signs (`20–28 px`) drifting slowly | `0.16×` | `0.065–0.09` |
| **Layer 3** | Medium traffic signs (`30–40 px`) mixing **falling top→bottom**, **horizontal drift**, and **gentle upward float** | `0.38×` | `0.095–0.125` |
| **Layer 4** | Larger foreground signs (`42–54 px`) + **3 small decorative traffic signals** cycling realistically **`Red (3.5s) → Green (3.5s) → Amber (1.5s) → Red`** | `0.72×` | `0.105–0.14` |

### All 12 Indian Traffic-Sign Shapes Included
`Speed Limit 60`, `No Entry`, `Sharp Curve`, `Pedestrian Crossing`, `School Ahead`, `Road Work`, `Narrow Bridge`, `Railway Crossing`, `No Parking`, `Roundabout`, `Slippery Road`, `Mandatory Ahead`.

### Mouse & Hover Interactivity (Zero Pointer Blocking)
- Passive `mousemove` listener on `window.parent` (automatically **disabled on touch devices** `(hover: none)` / `(pointer: coarse)`).
- Smoothly lerped parallax shift (`±22 px` max) across all depth layers.
- Nearby signs gently **repel away** from cursor (`135 px` radius), while designated particles subtly **follow cursor velocity**.
- Hovering directly over a background sign smoothly **scales it to `1.32×`**, raises opacity (`≤0.42`), adds a **soft blue halo glow**, and draws a **non-blocking name tooltip pill inside the canvas itself** — so underlying Streamlit buttons/inputs remain 100% clickable.

## 4. Performance, Responsiveness & Accessibility
- **Tab-inactive pause:** `visibilitychange` cancels `requestAnimationFrame` automatically when tab is hidden (`0%` background CPU).
- **`prefers-reduced-motion: reduce`:** disables animation automatically.
- **Responsive count:** automatically reduces active particles (`24 → 12`) on narrow screens (`< 900 px`).
- **Sidebar toggle:** existing **`Animated sign background`** checkbox cleanly enables/disables the singleton via `window.__rsRoadBg.setEnabled(...)`.

## 5. Verification Results
- `py_compile` (`theme.py`, `layout.py`): **Passed** (`EXIT=0`).
- JS/HTML sanity check: singleton guard, `pointer-events: none`, `z-index: 0`, `visibilitychange`, `prefers-reduced-motion`, touch-device check, all 12 signs, traffic signal cycle, and Bezier lane vehicles verified.
- Full regression suite (`pytest -v -W default`): verified all **100 tests** (including `AppTest` rendering of all 12 pages).
- `pip check`: **`No broken requirements found.`**
- *Honest note:* Real-time interactive cursor/hover frame inspection requires an external browser and could not be visually driven inside the headless sandbox. Restart your running Streamlit server once to load the updated background:
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```
