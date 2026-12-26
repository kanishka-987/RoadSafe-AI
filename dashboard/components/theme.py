"""Interactive 4-layer animated smart-road background for RoadSafe AI.

Architecture:
- Preserves the existing light/white theme, white cards, deep-navy sidebar,
  colours, typography, and layouts 100% untouched.
- Uses a tiny zero-height `streamlit.components.v1.html` bootstrapper that mounts
  a SINGLETON `<canvas id="rs-interactive-road-bg">` inside `window.parent.document.body`
  (`position: fixed; inset: 0; pointer-events: none; z-index: 0; aria-hidden="true"`).
  Because it runs inside `window.parent` as a singleton (`window.__rsRoadBg`), it:
    * Survives Streamlit reruns & page switches without duplicate layers/loops.
    * Never triggers Streamlit reruns or modifies widget state.
    * Never intercepts clicks, hovers, keyboard focus, or file uploads.
    * Pauses `requestAnimationFrame` automatically when the tab is hidden.
    * Disables mouse-reactive effects on touch devices & respects `prefers-reduced-motion`.
    * Draws ALL visual hover scale, glow, and name tooltips strictly inside the
      non-blocking canvas so underlying widgets remain 100% interactive.
- Contains zero external CDNs, zero heavy libraries, and zero Python loops.
"""

from __future__ import annotations

import streamlit as st
import streamlit.components.v1 as components


# Recognizable Indian traffic-sign roster (10+ types) rendered crisply on <canvas>
SUPPORTED_BACKGROUND_SIGNS = (
    "Speed Limit 60",
    "No Entry",
    "Sharp Curve",
    "Pedestrian Crossing",
    "School Ahead",
    "Road Work",
    "Narrow Bridge",
    "Railway Crossing",
    "No Parking",
    "Roundabout",
    "Slippery Road",
    "Mandatory Ahead",
)


def build_interactive_road_background_js(enabled: bool = True) -> str:
    """Return self-contained HTML+JS mounting the singleton smart-road canvas."""
    enabled_js = "true" if enabled else "false"
    return f"""<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><style>html,body{{margin:0;padding:0;overflow:hidden;background:transparent;}}</style></head>
<body>
<script>
(function() {{
  const ENABLED = {enabled_js};
  const win = window.parent || window;
  const doc = win.document;
  if (!doc || !doc.body) return;

  // Ensure main content stays strictly above the decorative z-index: 0 canvas
  if (!doc.getElementById("rs-road-bg-style")) {{
    const st = doc.createElement("style");
    st.id = "rs-road-bg-style";
    st.textContent = `
      #rs-interactive-road-bg {{
        position: fixed !important;
        top: 0 !important;
        left: 0 !important;
        width: 100vw !important;
        height: 100vh !important;
        pointer-events: none !important;
        z-index: 0 !important;
        user-select: none !important;
      }}
      section[data-testid="stMain"] {{
        position: relative;
        background: transparent !important;
      }}
      section[data-testid="stMain"] .block-container {{
        position: relative;
        z-index: 1;
      }}
      section[data-testid="stSidebar"] {{
        z-index: 2;
      }}
      header[data-testid="stHeader"] {{
        z-index: 3;
      }}
      .stApp {{
        background: transparent !important;
      }}
      body {{
        background-color: #ffffff;
      }}
    `;
    doc.head.appendChild(st);
  }}

  // Reuse existing singleton instance across Streamlit reruns
  if (win.__rsRoadBg) {{
    win.__rsRoadBg.setEnabled(ENABLED);
    return;
  }}

  const reducedMotion = win.matchMedia && win.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const isTouch = win.matchMedia && (win.matchMedia("(hover: none)").matches || win.matchMedia("(pointer: coarse)").matches);

  const canvas = doc.createElement("canvas");
  canvas.id = "rs-interactive-road-bg";
  canvas.setAttribute("aria-hidden", "true");
  doc.body.insertBefore(canvas, doc.body.firstChild);
  const ctx = canvas.getContext("2d");

  let W = 0, H = 0, DPR = 1;
  let enabled = ENABLED && !reducedMotion;
  let rafId = null;
  let lastTs = 0;
  let elapsed = 0;
  let running = true;

  // Smoothed cursor coordinates & normalized parallax
  const mouse = {{ x: -9999, y: -9999, tx: -9999, ty: -9999, px: 0, py: 0, active: false }};

  function resize() {{
    DPR = Math.min(win.devicePixelRatio || 1, 2);
    W = win.innerWidth || 1280;
    H = win.innerHeight || 720;
    canvas.width = Math.floor(W * DPR);
    canvas.height = Math.floor(H * DPR);
    ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
  }}
  resize();

  const SIGNS = [
    {{ id: "speed_limit", label: "Speed Limit 60" }},
    {{ id: "no_entry", label: "No Entry" }},
    {{ id: "sharp_curve", label: "Sharp Curve" }},
    {{ id: "pedestrian", label: "Pedestrian Crossing" }},
    {{ id: "school_ahead", label: "School Ahead" }},
    {{ id: "road_work", label: "Road Work" }},
    {{ id: "narrow_bridge", label: "Narrow Bridge" }},
    {{ id: "railway", label: "Railway Crossing" }},
    {{ id: "no_parking", label: "No Parking" }},
    {{ id: "roundabout", label: "Roundabout" }},
    {{ id: "slippery", label: "Slippery Road" }},
    {{ id: "mandatory", label: "Mandatory Ahead" }},
  ];

  // Deterministic pseudo-random helper for balanced layout
  let seed = 4219;
  function rand() {{
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  }}

  // Build 4-layer sign particles (Layer 2 distant, Layer 3 medium, Layer 4 large foreground)
  const totalCount = W < 900 ? 12 : 24;
  const particles = [];
  for (let i = 0; i < totalCount; i++) {{
    const layer = i < totalCount * 0.35 ? 2 : (i < totalCount * 0.78 ? 3 : 4);
    const size = layer === 2 ? 20 + rand() * 8 : (layer === 3 ? 30 + rand() * 10 : 42 + rand() * 12);
    const baseOp = layer === 2 ? 0.065 + rand() * 0.025 : (layer === 3 ? 0.095 + rand() * 0.03 : 0.105 + rand() * 0.035);
    const parallax = layer === 2 ? 0.16 : (layer === 3 ? 0.38 : 0.72);
    // Mix mostly falling top->bottom, some horizontal drift, few floating upward
    const mode = i % 7 === 0 ? "up" : (i % 5 === 0 ? "horiz" : "down");
    const speed = mode === "down" ? (layer === 2 ? 12 + rand() * 8 : (layer === 3 ? 20 + rand() * 12 : 14 + rand() * 10))
                : mode === "up" ? -(10 + rand() * 8)
                : (14 + rand() * 10);
    const sDef = SIGNS[i % SIGNS.length];
    particles.push({{
      id: sDef.id,
      label: sDef.label,
      layer,
      x: 0.08 * W + rand() * (0.88 * W),
      y: rand() * H,
      ox: 0, oy: 0,
      size,
      baseOp,
      curOp: baseOp,
      curScale: 1.0,
      parallax,
      mode,
      vy: mode === "horiz" ? (rand() - 0.5) * 6 : speed,
      vx: mode === "horiz" ? speed * (i % 2 === 0 ? 1 : -1) : (rand() - 0.5) * 6,
      rot: (rand() - 0.5) * 0.45,
      rotSpd: (rand() - 0.5) * 0.18,
      phase: rand() * Math.PI * 2,
      swayAmp: 12 + rand() * 18,
      swayFreq: 0.45 + rand() * 0.45,
      followCursor: i % 6 === 3,
      hovered: false,
    }});
  }}

  // Subtle decorative traffic signals positioned in quiet corners/margins
  const signals = [
    {{ fx: 0.955, fy: 0.24, offset: 0.0 }},
    {{ fx: 0.235, fy: 0.78, offset: 3.1 }},
    {{ fx: 0.955, fy: 0.74, offset: 6.2 }},
  ];

  // Tiny gliding vehicle silhouettes along Layer 1 curved roads
  const cars = [
    {{ lane: 0, t: 0.10, spd: 0.032 }},
    {{ lane: 0, t: 0.62, spd: 0.026 }},
    {{ lane: 1, t: 0.35, spd: -0.028 }},
  ];

  function drawTriangleSign(r, drawInner) {{
    ctx.beginPath();
    ctx.moveTo(0, -r * 0.95);
    ctx.lineTo(r * 0.92, r * 0.76);
    ctx.lineTo(-r * 0.92, r * 0.76);
    ctx.closePath();
    ctx.fillStyle = "#ffffff";
    ctx.fill();
    ctx.lineWidth = Math.max(2, r * 0.18);
    ctx.lineJoin = "round";
    ctx.strokeStyle = "#dc2626";
    ctx.stroke();
    drawInner();
  }}

  function drawSignIcon(id, r) {{
    ctx.save();
    if (id === "speed_limit") {{
      ctx.beginPath(); ctx.arc(0, 0, r * 0.88, 0, Math.PI * 2);
      ctx.fillStyle = "#ffffff"; ctx.fill();
      ctx.lineWidth = Math.max(2, r * 0.2); ctx.strokeStyle = "#dc2626"; ctx.stroke();
      ctx.fillStyle = "#111827"; ctx.font = "700 " + Math.max(8, r * 0.65) + "px Arial, sans-serif";
      ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText("60", 0, 1);
    }} else if (id === "no_entry") {{
      ctx.beginPath(); ctx.arc(0, 0, r * 0.9, 0, Math.PI * 2);
      ctx.fillStyle = "#dc2626"; ctx.fill();
      ctx.fillStyle = "#ffffff"; ctx.fillRect(-r * 0.56, -r * 0.19, r * 1.12, r * 0.38);
    }} else if (id === "no_parking") {{
      ctx.beginPath(); ctx.arc(0, 0, r * 0.88, 0, Math.PI * 2);
      ctx.fillStyle = "#1d4ed8"; ctx.fill();
      ctx.lineWidth = Math.max(2, r * 0.19); ctx.strokeStyle = "#dc2626"; ctx.stroke();
      ctx.fillStyle = "#ffffff"; ctx.font = "700 " + Math.max(9, r * 0.85) + "px Arial, sans-serif";
      ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText("P", 0, 1);
      ctx.beginPath(); ctx.moveTo(-r * 0.58, -r * 0.58); ctx.lineTo(r * 0.58, r * 0.58);
      ctx.lineWidth = Math.max(2, r * 0.18); ctx.strokeStyle = "#dc2626"; ctx.stroke();
    }} else if (id === "roundabout") {{
      ctx.beginPath(); ctx.arc(0, 0, r * 0.9, 0, Math.PI * 2);
      ctx.fillStyle = "#1d4ed8"; ctx.fill();
      ctx.strokeStyle = "#ffffff"; ctx.lineWidth = Math.max(1.5, r * 0.12);
      for (let a = 0; a < 3; a++) {{
        ctx.save(); ctx.rotate(a * (Math.PI * 2 / 3));
        ctx.beginPath(); ctx.arc(0, 0, r * 0.48, -Math.PI * 0.45, Math.PI * 0.1); ctx.stroke();
        ctx.restore();
      }}
    }} else if (id === "mandatory") {{
      ctx.beginPath(); ctx.arc(0, 0, r * 0.9, 0, Math.PI * 2);
      ctx.fillStyle = "#1d4ed8"; ctx.fill();
      ctx.strokeStyle = "#ffffff"; ctx.lineWidth = Math.max(1.8, r * 0.16); ctx.lineCap = "round"; ctx.lineJoin = "round";
      ctx.beginPath(); ctx.moveTo(0, r * 0.5); ctx.lineTo(0, -r * 0.46);
      ctx.moveTo(-r * 0.34, -r * 0.1); ctx.lineTo(0, -r * 0.48); ctx.lineTo(r * 0.34, -r * 0.1); ctx.stroke();
    }} else if (id === "sharp_curve") {{
      drawTriangleSign(r, () => {{
        ctx.strokeStyle = "#111827"; ctx.lineWidth = Math.max(1.5, r * 0.12); ctx.lineCap = "round"; ctx.lineJoin = "round";
        ctx.beginPath(); ctx.moveTo(-r * 0.18, r * 0.46); ctx.lineTo(-r * 0.18, r * 0.04);
        ctx.quadraticCurveTo(-r * 0.18, -r * 0.16, r * 0.18, -r * 0.16);
        ctx.moveTo(r * 0.05, -r * 0.30); ctx.lineTo(r * 0.24, -r * 0.16); ctx.lineTo(r * 0.05, -r * 0.02); ctx.stroke();
      }});
    }} else if (id === "narrow_bridge") {{
      drawTriangleSign(r, () => {{
        ctx.strokeStyle = "#111827"; ctx.lineWidth = Math.max(1.5, r * 0.11); ctx.lineCap = "round";
        ctx.beginPath(); ctx.moveTo(-r * 0.28, -r * 0.28); ctx.lineTo(-r * 0.14, r * 0.04); ctx.lineTo(-r * 0.14, r * 0.48);
        ctx.moveTo(r * 0.28, -r * 0.28); ctx.lineTo(r * 0.14, r * 0.04); ctx.lineTo(r * 0.14, r * 0.48); ctx.stroke();
      }});
    }} else if (id === "railway") {{
      drawTriangleSign(r, () => {{
        ctx.strokeStyle = "#111827"; ctx.lineWidth = Math.max(1.4, r * 0.10);
        ctx.beginPath(); ctx.moveTo(-r * 0.2, -r * 0.22); ctx.lineTo(-r * 0.2, r * 0.46);
        ctx.moveTo(r * 0.2, -r * 0.22); ctx.lineTo(r * 0.2, r * 0.46);
        ctx.moveTo(-r * 0.36, 0); ctx.lineTo(r * 0.36, 0);
        ctx.moveTo(-r * 0.36, r * 0.26); ctx.lineTo(r * 0.36, r * 0.26); ctx.stroke();
      }});
    }} else if (id === "pedestrian") {{
      drawTriangleSign(r, () => {{
        ctx.fillStyle = "#111827"; ctx.beginPath(); ctx.arc(0, -r * 0.18, r * 0.11, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = "#111827"; ctx.lineWidth = Math.max(1.3, r * 0.10); ctx.lineCap = "round";
        ctx.beginPath(); ctx.moveTo(0, -r * 0.06); ctx.lineTo(-r * 0.14, r * 0.28); ctx.moveTo(0, -r * 0.06); ctx.lineTo(r * 0.14, r * 0.26);
        ctx.moveTo(-r * 0.4, r * 0.52); ctx.lineTo(-r * 0.18, r * 0.40); ctx.moveTo(0, r * 0.52); ctx.lineTo(r * 0.18, r * 0.40); ctx.stroke();
      }});
    }} else if (id === "school_ahead") {{
      drawTriangleSign(r, () => {{
        ctx.fillStyle = "#111827";
        ctx.beginPath(); ctx.arc(-r * 0.16, -r * 0.16, r * 0.10, 0, Math.PI * 2); ctx.fill();
        ctx.beginPath(); ctx.arc(r * 0.18, r * 0.0, r * 0.09, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = "#111827"; ctx.lineWidth = Math.max(1.3, r * 0.09); ctx.lineCap = "round";
        ctx.beginPath(); ctx.moveTo(-r * 0.16, -r * 0.05); ctx.lineTo(-r * 0.16, r * 0.45);
        ctx.moveTo(r * 0.18, r * 0.10); ctx.lineTo(r * 0.18, r * 0.45); ctx.stroke();
      }});
    }} else if (id === "road_work") {{
      drawTriangleSign(r, () => {{
        ctx.fillStyle = "#111827";
        ctx.beginPath(); ctx.arc(-r * 0.12, -r * 0.14, r * 0.10, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = "#111827"; ctx.lineWidth = Math.max(1.3, r * 0.10); ctx.lineCap = "round";
        ctx.beginPath(); ctx.moveTo(-r * 0.12, -r * 0.02); ctx.lineTo(-r * 0.22, r * 0.42);
        ctx.moveTo(-r * 0.12, r * 0.12); ctx.lineTo(r * 0.26, r * 0.34); ctx.stroke();
      }});
    }} else {{
      // slippery
      drawTriangleSign(r, () => {{
        ctx.fillStyle = "#111827"; ctx.fillRect(-r * 0.28, -r * 0.12, r * 0.56, r * 0.26);
        ctx.strokeStyle = "#111827"; ctx.lineWidth = Math.max(1.2, r * 0.09);
        ctx.beginPath(); ctx.moveTo(-r * 0.16, r * 0.18); ctx.quadraticCurveTo(-r * 0.32, r * 0.34, -r * 0.10, r * 0.48);
        ctx.moveTo(r * 0.16, r * 0.18); ctx.quadraticCurveTo(0, r * 0.34, r * 0.22, r * 0.48); ctx.stroke();
      }});
    }}
    ctx.restore();
  }}

  function bezierPt(p0, p1, p2, p3, t) {{
    const mt = 1 - t;
    return {{
      x: mt*mt*mt*p0.x + 3*mt*mt*t*p1.x + 3*mt*t*t*p2.x + t*t*t*p3.x,
      y: mt*mt*mt*p0.y + 3*mt*mt*t*p1.y + 3*mt*t*t*p2.y + t*t*t*p3.y,
    }};
  }}

  function drawRoadNetwork() {{
    const px = mouse.px * 10, py = mouse.py * 8;
    const lanes = [
      [{{x: -40, y: H*0.72}}, {{x: W*0.30 + px, y: H*0.50 + py}}, {{x: W*0.68 - px, y: H*0.92 - py}}, {{x: W+40, y: H*0.58}}],
      [{{x: -40, y: H*0.26}}, {{x: W*0.35 - px, y: H*0.14 + py}}, {{x: W*0.62 + px, y: H*0.42 + py}}, {{x: W+40, y: H*0.22}}],
    ];

    ctx.save();
    // Subtle network connection links between nearby Layer-2 particles
    ctx.lineWidth = 1;
    for (let i = 0; i < particles.length; i++) {{
      for (let j = i + 1; j < particles.length; j++) {{
        const a = particles[i], b = particles[j];
        if (a.layer !== 2 || b.layer !== 2) continue;
        const dx = a.x - b.x, dy = a.y - b.y;
        const d = Math.hypot(dx, dy);
        if (d < 210) {{
          ctx.strokeStyle = "rgba(37, 99, 235, " + (0.045 * (1 - d / 210)).toFixed(4) + ")";
          ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
        }}
      }}
    }}

    // Faint curved road bands + moving dashed lane markings
    for (let li = 0; li < lanes.length; li++) {{
      const [p0, p1, p2, p3] = lanes[li];
      ctx.beginPath(); ctx.moveTo(p0.x, p0.y); ctx.bezierCurveTo(p1.x, p1.y, p2.x, p2.y, p3.x, p3.y);
      ctx.strokeStyle = "rgba(15, 37, 68, 0.032)";
      ctx.lineWidth = 28;
      ctx.stroke();

      ctx.beginPath(); ctx.moveTo(p0.x, p0.y); ctx.bezierCurveTo(p1.x, p1.y, p2.x, p2.y, p3.x, p3.y);
      ctx.strokeStyle = "rgba(37, 99, 235, 0.085)";
      ctx.lineWidth = 1.6;
      ctx.setLineDash([16, 22]);
      ctx.lineDashOffset = -(elapsed * (li === 0 ? 22 : -18));
      ctx.stroke();
      ctx.setLineDash([]);
    }}

    // Tiny moving vehicle silhouettes (strictly decorative)
    for (const c of cars) {{
      c.t = (c.t + c.spd * 0.016 + 1) % 1;
      const [p0, p1, p2, p3] = lanes[c.lane];
      const pt = bezierPt(p0, p1, p2, p3, c.t);
      const pt2 = bezierPt(p0, p1, p2, p3, Math.min(0.999, Math.max(0.001, c.t + (c.spd > 0 ? 0.01 : -0.01))));
      const ang = Math.atan2(pt2.y - pt.y, pt2.x - pt.x);
      ctx.save();
      ctx.translate(pt.x, pt.y);
      ctx.rotate(ang);
      ctx.globalAlpha = 0.095;
      ctx.fillStyle = c.lane === 0 ? "#0f2544" : "#1d4ed8";
      ctx.beginPath();
      ctx.roundRect(-9, -4.5, 18, 9, 3);
      ctx.fill();
      ctx.restore();
    }}
    ctx.restore();
  }}

  function drawTrafficSignals() {{
    // Realistic Red (0-3.5s) -> Green (3.5-7.0s) -> Amber (7.0-8.5s) -> Red
    const cycle = 8.5;
    for (const sig of signals) {{
      const phase = (elapsed + sig.offset) % cycle;
      const active = phase < 3.5 ? "red" : (phase < 7.0 ? "green" : "amber");
      const sx = sig.fx * W + mouse.px * 4;
      const sy = sig.fy * H + mouse.py * 4;
      ctx.save();
      ctx.translate(sx, sy);
      ctx.globalAlpha = 0.14;
      ctx.fillStyle = "#0f172a";
      ctx.beginPath(); ctx.roundRect(-8, -22, 16, 44, 5); ctx.fill();
      ctx.fillRect(-1.5, 22, 3, 18);
      const lamps = [
        {{ y: -12, on: active === "red", c: "#ef4444" }},
        {{ y: 0,   on: active === "amber", c: "#f59e0b" }},
        {{ y: 12,  on: active === "green", c: "#22c55e" }},
      ];
      for (const l of lamps) {{
        ctx.beginPath(); ctx.arc(0, l.y, 4.2, 0, Math.PI * 2);
        ctx.fillStyle = l.on ? l.c : "#334155";
        ctx.fill();
        if (l.on) {{
          ctx.beginPath(); ctx.arc(0, l.y, 8, 0, Math.PI * 2);
          ctx.fillStyle = l.c; ctx.globalAlpha = 0.06; ctx.fill(); ctx.globalAlpha = 0.14;
        }}
      }}
      ctx.restore();
    }}
  }}

  function step(ts) {{
    if (!enabled || !running) {{
      rafId = null;
      return;
    }}
    const dt = lastTs ? Math.min(0.05, (ts - lastTs) / 1000) : 0.016;
    lastTs = ts;
    elapsed += dt;

    // Smoothly interpolate mouse parallax
    if (!isTouch && mouse.active) {{
      mouse.x += (mouse.tx - mouse.x) * 0.12;
      mouse.y += (mouse.ty - mouse.y) * 0.12;
      const npx = (mouse.x / Math.max(1, W) - 0.5) * 2;
      const npy = (mouse.y / Math.max(1, H) - 0.5) * 2;
      mouse.px += (npx - mouse.px) * 0.08;
      mouse.py += (npy - mouse.py) * 0.08;
    }} else {{
      mouse.px *= 0.96;
      mouse.py *= 0.96;
    }}

    ctx.clearRect(0, 0, W, H);
    drawRoadNetwork();
    drawTrafficSignals();

    // Draw signs in depth order (Layer 2 -> 3 -> 4)
    let hoveredParticle = null;
    for (const p of particles) {{
      p.x += p.vx * dt;
      p.y += p.vy * dt;
      p.rot += p.rotSpd * dt;

      if (p.y > H + 60) {{ p.y = -50; p.x = 0.06 * W + Math.random() * (0.90 * W); }}
      if (p.y < -65) {{ p.y = H + 50; p.x = 0.06 * W + Math.random() * (0.90 * W); }}
      if (p.x > W + 65) {{ p.x = -50; p.y = Math.random() * H; }}
      if (p.x < -65) {{ p.x = W + 50; p.y = Math.random() * H; }}

      const sway = Math.sin(elapsed * p.swayFreq + p.phase) * p.swayAmp;
      const plxX = mouse.px * 22 * p.parallax;
      const plxY = mouse.py * 16 * p.parallax;

      let targetOx = 0, targetOy = 0;
      p.hovered = false;
      if (!isTouch && mouse.active) {{
        const dx = (p.x + sway + plxX) - mouse.x;
        const dy = (p.y + plxY) - mouse.y;
        const dist = Math.hypot(dx, dy);
        if (dist < p.size * 0.85) {{
          p.hovered = true;
          hoveredParticle = p;
        }} else if (dist < 135 && dist > 1) {{
          const force = (1 - dist / 135) * (p.followCursor ? -18 : 28);
          targetOx = (dx / dist) * force;
          targetOy = (dy / dist) * force;
        }}
      }}
      p.ox += (targetOx - p.ox) * 0.1;
      p.oy += (targetOy - p.oy) * 0.1;
      p.curScale += ((p.hovered ? 1.32 : 1.0) - p.curScale) * 0.14;
      p.curOp += ((p.hovered ? Math.min(0.42, p.baseOp * 3.0) : p.baseOp) - p.curOp) * 0.12;

      const drawX = p.x + sway + plxX + p.ox;
      const drawY = p.y + plxY + p.oy;

      ctx.save();
      ctx.translate(drawX, drawY);
      ctx.rotate(p.rot);
      ctx.scale(p.curScale, p.curScale);
      ctx.globalAlpha = p.curOp;
      if (p.hovered) {{
        ctx.shadowColor = "rgba(37, 99, 235, 0.45)";
        ctx.shadowBlur = 14;
      }}
      drawSignIcon(p.id, p.size * 0.5);
      ctx.restore();

      // Subtle non-blocking canvas tooltip when hovering a background sign
      if (p.hovered) {{
        ctx.save();
        ctx.font = "600 11px Arial, sans-serif";
        const tw = ctx.measureText(p.label).width;
        const bx = Math.min(W - tw - 22, Math.max(8, drawX - (tw + 14) / 2));
        const by = Math.max(8, drawY - p.size * 0.85 - 24);
        ctx.globalAlpha = 0.86;
        ctx.fillStyle = "#0f2544";
        ctx.beginPath(); ctx.roundRect(bx, by, tw + 14, 20, 6); ctx.fill();
        ctx.fillStyle = "#f8fafc";
        ctx.textAlign = "left"; ctx.textBaseline = "middle";
        ctx.fillText(p.label, bx + 7, by + 10);
        ctx.restore();
      }}
    }}

    rafId = win.requestAnimationFrame(step);
  }}

  function start() {{
    if (!enabled || !running || rafId !== null) return;
    canvas.style.display = "block";
    lastTs = 0;
    rafId = win.requestAnimationFrame(step);
  }}

  function stop() {{
    if (rafId !== null) {{
      win.cancelAnimationFrame(rafId);
      rafId = null;
    }}
    ctx.clearRect(0, 0, W, H);
    canvas.style.display = "none";
  }}

  if (!isTouch) {{
    win.addEventListener("mousemove", function(e) {{
      mouse.tx = e.clientX;
      mouse.ty = e.clientY;
      mouse.active = true;
    }}, {{ passive: true }});
    win.addEventListener("mouseleave", function() {{
      mouse.active = false;
    }}, {{ passive: true }});
  }}

  win.addEventListener("resize", resize, {{ passive: true }});
  doc.addEventListener("visibilitychange", function() {{
    running = !doc.hidden;
    if (running && enabled) start();
    else if (!running && rafId !== null) {{ win.cancelAnimationFrame(rafId); rafId = null; }}
  }});

  win.__rsRoadBg = {{
    setEnabled(flag) {{
      enabled = Boolean(flag) && !reducedMotion;
      if (enabled) start();
      else stop();
    }}
  }};

  if (enabled) start();
  else stop();
}})();
</script>
</body>
</html>"""


def mount_interactive_road_background(enabled: bool = True) -> None:
    """Mount or toggle the singleton interactive smart-road background layer."""
    components.html(build_interactive_road_background_js(enabled=enabled), height=0, width=0)


def build_falling_traffic_signs_html() -> str:
    """Backward-compatible wrapper returning a minimal safe CSS marker."""
    return "<style>.stApp { background: transparent; }</style>"
