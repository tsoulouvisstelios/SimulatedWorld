"""Matrix look: CSS, rain background, terminal log and progress bar. Local fonts only."""

from __future__ import annotations

import html

import streamlit as st
import streamlit.components.v1 as components

GREEN = "#00CC33"
DARK = "#006614"
AMBER = "#FFD700"
RED = "#FF4444"
FONT_STACK = "Consolas, 'Courier New', monospace"

_RAIN_JS = """
<script>
(function () {
    const doc = window.parent.document;
    if (doc.getElementById("matrix-rain-canvas")) return;
    const canvas = doc.createElement("canvas");
    canvas.id = "matrix-rain-canvas";
    canvas.style.cssText =
        "position:fixed;top:0;left:0;width:100vw;height:100vh;z-index:-1;" +
        "pointer-events:none;background:#000000;";
    doc.body.prepend(canvas);
    const ctx = canvas.getContext("2d");
    const chars = "0123456789ABCDEFabcdef<>/\\\\|+=*";
    const fontSize = 16;
    let columns = 0;
    let drops = [];
    function resize() {
        const w = window.parent.innerWidth || doc.documentElement.clientWidth;
        const h = window.parent.innerHeight || doc.documentElement.clientHeight;
        canvas.width = w;
        canvas.height = h;
        columns = Math.floor(w / fontSize);
        drops = Array.from({ length: columns }, () => Math.random() * -50);
    }
    function draw() {
        ctx.fillStyle = "rgba(0, 0, 0, 0.08)";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.font = fontSize + "px Consolas, 'Courier New', monospace";
        for (let i = 0; i < columns; i++) {
            const ch = chars[Math.floor(Math.random() * chars.length)];
            const x = i * fontSize;
            const y = drops[i] * fontSize;
            const fade = Math.max(0.08, 1 - (drops[i] % 28) / 28);
            ctx.fillStyle = "rgb(0, " + Math.floor(204 * fade) + ", " + Math.floor(51 * fade) + ")";
            ctx.fillText(ch, x, y);
            if (y > canvas.height && Math.random() > 0.975) { drops[i] = 0; }
            drops[i] += 0.5 + Math.random() * 0.5;
        }
    }
    resize();
    window.parent.addEventListener("resize", resize);
    setInterval(draw, 50);
})();
</script>
"""

_CSS = """
<style>
:root { --g: #00CC33; --gd: #006614; --k: #000000; --amber: #FFD700; --red: #FF4444; }
html, body, .stApp, [class*="css"] {
    font-family: Consolas, 'Courier New', monospace !important;
    background: transparent !important; color: var(--g) !important;
}
[data-testid="stAppViewContainer"], [data-testid="stHeader"], [data-testid="stMainBlockContainer"],
.block-container { background: transparent !important; }
h1, h2, h3, h4, p, span, label, li, div, a, small {
    color: var(--g) !important; font-family: Consolas, 'Courier New', monospace !important;
}
h1, h2, h3 { text-shadow: 0 0 10px var(--g); letter-spacing: 2px; }
.stButton > button {
    background: var(--k) !important; color: var(--g) !important;
    border: 1px solid var(--g) !important; box-shadow: 0 0 10px var(--g) !important;
    font-family: Consolas, 'Courier New', monospace !important; font-size: 16px !important;
    padding: 10px 24px !important; border-radius: 0 !important; letter-spacing: 2px;
}
.stButton > button:hover:not(:disabled) { background: var(--g) !important; color: var(--k) !important; }
.stButton > button:hover:not(:disabled) * { color: var(--k) !important; }
.stButton > button:disabled { opacity: 0.35; box-shadow: none !important; }
input, textarea, [data-baseweb="input"], [data-baseweb="select"] > div {
    background: var(--k) !important; color: var(--g) !important;
    border: 1px solid var(--g) !important; border-radius: 0 !important;
}
[data-testid="stAlert"] { background: var(--k) !important; border: 1px solid var(--g) !important; }
hr { border-color: var(--g) !important; opacity: 0.4; }
#MainMenu, header, footer { visibility: hidden; }
.sw-term {
    background: rgba(0, 0, 0, 0.88); border: 1px solid var(--g); box-shadow: 0 0 12px var(--gd);
    padding: 10px 14px; height: 340px; overflow-y: auto; white-space: pre-wrap;
    font-size: 14px; line-height: 1.45; display: flex; flex-direction: column-reverse;
}
.sw-term .sw-lines { display: block; }
.sw-term .sw-warn { color: var(--amber) !important; }
.sw-term .sw-bad { color: var(--red) !important; }
.sw-bar { width: 100%; background: #001a00; border: 1px solid var(--g); height: 20px; margin: 10px 0 4px 0; }
.sw-bar > div { background: var(--g); height: 100%; }
.sw-cap { font-size: 13px; }
</style>
"""


def apply() -> None:
    """Inject CSS and the rain background. Call once per script run, after set_page_config."""
    st.markdown(_CSS, unsafe_allow_html=True)
    components.html(_RAIN_JS, height=0, scrolling=False)


def terminal_html(lines: list[str], max_lines: int = 60) -> str:
    """Terminal-style log; newest line at the bottom, view pinned to the bottom."""
    shown = lines[-max_lines:]
    body = []
    for line in shown:
        cls = ""
        if "stopped" in line:
            cls = " class='sw-warn'"
        elif "error" in line.lower():
            cls = " class='sw-bad'"
        body.append(f"<span{cls}>{html.escape(line)}</span>")
    inner = "\n".join(body) if body else "<span>&gt;&gt; ready</span>"
    return f"<div class='sw-term'><div class='sw-lines'>{inner}</div></div>"


def progress_html(fraction: float, label: str = "") -> str:
    pct = int(round(min(1.0, max(0.0, fraction)) * 100))
    return (
        f"<div class='sw-bar'><div style='width:{pct}%'></div></div>"
        f"<div class='sw-cap'>{pct}% {html.escape(label)}</div>"
    )
