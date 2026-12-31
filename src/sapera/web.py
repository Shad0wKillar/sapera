"""Zero-dependency browser-playable Web UI backed directly by Python SnakeGame.

Useful on headless Linux servers or over SSH port forwarding:
    uv run sapera-play --ui web --port 8765
"""

from __future__ import annotations

import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from sapera.core import SnakeGame
from sapera.types import Direction, GameConfig

_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Sapera — RL-Ready Snake</title>
<style>
  :root {
    --bg: #0b0f19;
    --panel: #111827;
    --border: #263146;
    --text: #f8fafc;
    --muted: #94a3b8;
    --green: #4ade80;
    --red: #f43f5e;
    --yellow: #facc15;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif;
    min-height: 100vh;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 14px;
    padding: 18px;
  }
  .hud {
    width: min(92vw, 560px);
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 12px 16px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
  }
  .brand { font-weight: 800; letter-spacing: .06em; color: var(--green); }
  .stats { display: flex; gap: 16px; font-size: 14px; }
  .stat span { color: var(--muted); font-size: 12px; margin-right: 4px; }
  .board-wrap {
    position: relative;
    padding: 4px;
    border-radius: 12px;
    background: #2d3a52;
    box-shadow: 0 20px 50px rgba(0,0,0,.5);
  }
  canvas { display: block; border-radius: 8px; }
  .overlay {
    position: absolute;
    inset: 4px;
    border-radius: 8px;
    background: rgba(11, 15, 25, .74);
    display: none;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 8px;
    text-align: center;
    padding: 16px;
  }
  .overlay.visible { display: flex; }
  .overlay h2 { font-size: 28px; letter-spacing: .04em; }
  .overlay p { color: #cbd5e1; font-size: 14px; }
  .controls {
    display: flex;
    gap: 10px;
    align-items: center;
    flex-wrap: wrap;
    justify-content: center;
    color: var(--muted);
    font-size: 13px;
  }
  button {
    background: #1e293b;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
  }
  button:hover { background: #334155; }
</style>
</head>
<body>
  <div class="hud">
    <div class="brand">SAPERA</div>
    <div class="stats">
      <div class="stat"><span>SCORE</span><b id="score">0</b></div>
      <div class="stat"><span>BEST</span><b id="best">0</b></div>
      <div class="stat"><span>LEN</span><b id="len">3/144</b></div>
      <div class="stat"><span>STEPS</span><b id="steps">0</b></div>
      <div class="stat" id="be-stat" style="display:none;color:#facc15;"><span>BIG EGG</span><b id="be-timer">5.0s</b></div>
    </div>
  </div>
  <div class="board-wrap">
    <canvas id="board"></canvas>
    <div id="overlay" class="overlay">
      <h2 id="ov-title">PAUSED</h2>
      <p id="ov-sub">Press SPACE to resume</p>
    </div>
  </div>
  <div class="controls">
    <button id="btn-pause">Pause (Space)</button>
    <button id="btn-restart">Restart (R)</button>
    <label>Speed: <b id="fps-label">10</b> FPS
      <input id="fps-slider" type="range" min="2" max="25" value="10" />
    </label>
    <span>Arrows / WASD to steer</span>
  </div>

<script>
const INITIAL_FPS = __INITIAL_FPS__;
const CELL = __CELL_SIZE__;
const canvas = document.getElementById('board');
const ctx = canvas.getContext('2d');
const overlay = document.getElementById('overlay');
const ovTitle = document.getElementById('ov-title');
const ovSub = document.getElementById('ov-sub');
const fpsSlider = document.getElementById('fps-slider');
const fpsLabel = document.getElementById('fps-label');

let fps = INITIAL_FPS;
fpsSlider.value = String(Math.round(fps));
fpsLabel.textContent = String(Math.round(fps));
let paused = false;
let state = null;
let ticking = false;

async function post(url, body) {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body || {}),
  });
  return res.json();
}

function drawRoundedRect(x, y, w, h, r) {
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, r);
  ctx.fill();
}

function render(s) {
  if (!s) return;
  const W = s.width, H = s.height;
  if (canvas.width !== W * CELL || canvas.height !== H * CELL) {
    canvas.width = W * CELL;
    canvas.height = H * CELL;
  }

  // Checkerboard
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      ctx.fillStyle = ((r + c) & 1) === 0 ? '#131722' : '#181d2b';
      ctx.fillRect(c * CELL, r * CELL, CELL, CELL);
    }
  }

  // Food
  if (s.food) {
    const [fr, fc] = s.food;
    const cx = (fc + 0.5) * CELL;
    const cy = (fr + 0.54) * CELL;
    ctx.fillStyle = 'rgba(244, 63, 94, 0.28)';
    ctx.beginPath(); ctx.arc(cx, cy, CELL * 0.44, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#f43f5e';
    ctx.beginPath(); ctx.arc(cx, cy, CELL * 0.34, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#fecdd3';
    ctx.beginPath(); ctx.arc(cx - CELL * 0.11, cy - CELL * 0.11, CELL * 0.08, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#86efac';
    ctx.beginPath(); ctx.ellipse(cx + CELL * 0.08, fr * CELL + CELL * 0.14, CELL * 0.12, CELL * 0.07, -0.4, 0, Math.PI * 2); ctx.fill();
  }

  // 2x2 Golden Big Egg
  if (s.big_egg && s.big_egg_timer > 0) {
    const [br, bc] = s.big_egg;
    const ecx = (bc + 1.0) * CELL;
    const ecy = (br + 1.0) * CELL;
    const ratio = s.big_egg_timer / Math.max(1, s.big_egg_duration);
    const pulse = 0.5 + 0.5 * Math.sin(performance.now() * (ratio < 0.3 ? 0.018 : 0.008));
    ctx.fillStyle = `rgba(251, 191, 36, ${0.22 + 0.18 * pulse})`;
    ctx.beginPath(); ctx.arc(ecx, ecy, CELL * (0.94 + 0.08 * pulse), 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#f59e0b';
    ctx.beginPath(); ctx.arc(ecx, ecy, CELL * 0.78, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#fde047';
    ctx.beginPath(); ctx.arc(ecx - CELL * 0.06, ecy - CELL * 0.06, CELL * 0.52, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#fef9c3';
    ctx.beginPath(); ctx.arc(ecx - CELL * 0.28, ecy - CELL * 0.28, CELL * 0.16, 0, Math.PI * 2); ctx.fill();
  }

  // Snake tail -> head
  const snake = s.snake;
  const L = snake.length;
  const pad = Math.max(2, Math.floor(CELL / 8));
  const rad = Math.max(4, Math.floor(CELL / 4));
  for (let i = L - 1; i >= 0; i--) {
    const [r, c] = snake[i];
    if (i === 0) {
      ctx.fillStyle = '#4ade80';
    } else {
      const t = L === 2 ? 1.0 : (i - 1) / (L - 2);
      const R = Math.round(52 * (1 - t) + 13 * t);
      const G = Math.round(211 * (1 - t) + 148 * t);
      const B = Math.round(153 * (1 - t) + 136 * t);
      ctx.fillStyle = `rgb(${R},${G},${B})`;
    }
    drawRoundedRect(c * CELL + pad, r * CELL + pad, CELL - 2 * pad, CELL - 2 * pad, rad);
    if (i > 0) {
      const [pr, pc] = snake[i - 1];
      if (pr === r && Math.abs(pc - c) === 1) {
        ctx.fillRect(Math.min(c, pc) * CELL + CELL / 2, r * CELL + pad, CELL, CELL - 2 * pad);
      } else if (pc === c && Math.abs(pr - r) === 1) {
        ctx.fillRect(c * CELL + pad, Math.min(r, pr) * CELL + CELL / 2, CELL - 2 * pad, CELL);
      }
    }
  }

  // Eyes
  if (L > 0) {
    const [hr, hc] = snake[0];
    const hx = hc * CELL, hy = hr * CELL;
    const eyeR = Math.max(3, CELL * 0.12);
    const pupR = Math.max(1.5, CELL * 0.06);
    const d = s.direction;
    let eyes, poff;
    if (d === 1) { eyes = [[0.68, 0.32], [0.68, 0.68]]; poff = [0.04, 0]; }
    else if (d === 3) { eyes = [[0.32, 0.32], [0.32, 0.68]]; poff = [-0.04, 0]; }
    else if (d === 0) { eyes = [[0.32, 0.32], [0.68, 0.32]]; poff = [0, -0.04]; }
    else { eyes = [[0.32, 0.68], [0.68, 0.68]]; poff = [0, 0.04]; }
    for (const [ex, ey] of eyes) {
      ctx.fillStyle = '#f8fafc';
      ctx.beginPath(); ctx.arc(hx + ex * CELL, hy + ey * CELL, eyeR, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#0f172a';
      ctx.beginPath(); ctx.arc(hx + (ex + poff[0]) * CELL, hy + (ey + poff[1]) * CELL, pupR, 0, Math.PI * 2); ctx.fill();
    }
  }

  // HUD & overlay
  document.getElementById('score').textContent = s.score;
  document.getElementById('best').textContent = s.best_score;
  const pct = Math.round((100 * s.length) / s.area);
  document.getElementById('len').textContent = `${s.length}/${s.area} (${pct}%)`;
  document.getElementById('steps').textContent = s.steps;
  const beStat = document.getElementById('be-stat');
  if (s.big_egg && s.big_egg_timer > 0) {
    beStat.style.display = 'block';
    document.getElementById('be-timer').textContent = `${(s.big_egg_timer / Math.max(1, fps)).toFixed(1)}s (+${s.big_egg_points})`;
  } else {
    beStat.style.display = 'none';
  }

  if (s.won) {
    ovTitle.textContent = 'VICTORY!';
    ovTitle.style.color = '#4ade80';
    ovSub.textContent = 'Board 100% filled — Press R to play again';
    overlay.classList.add('visible');
  } else if (s.done) {
    ovTitle.textContent = 'GAME OVER';
    ovTitle.style.color = '#f43f5e';
    ovSub.textContent = `${s.death_reason} — Press R to restart`;
    overlay.classList.add('visible');
  } else if (paused) {
    ovTitle.textContent = 'PAUSED';
    ovTitle.style.color = '#facc15';
    ovSub.textContent = 'Press SPACE to resume';
    overlay.classList.add('visible');
  } else {
    overlay.classList.remove('visible');
  }
}

const KEY_TO_DIR = {
  ArrowUp: 0, KeyW: 0,
  ArrowRight: 1, KeyD: 1,
  ArrowDown: 2, KeyS: 2,
  ArrowLeft: 3, KeyA: 3,
};

window.addEventListener('keydown', async (e) => {
  if (e.code in KEY_TO_DIR) {
    e.preventDefault();
    if (!paused && state && !state.done) {
      await post('/api/input', { direction: KEY_TO_DIR[e.code] });
    }
  } else if (e.code === 'Space') {
    e.preventDefault();
    if (state && !state.done) { paused = !paused; render(state); }
  } else if (e.code === 'KeyR') {
    e.preventDefault();
    paused = false;
    state = await post('/api/reset');
    render(state);
  }
});

document.getElementById('btn-pause').onclick = () => {
  if (state && !state.done) { paused = !paused; render(state); }
};
document.getElementById('btn-restart').onclick = async () => {
  paused = false;
  state = await post('/api/reset');
  render(state);
};
fpsSlider.oninput = () => {
  fps = Number(fpsSlider.value);
  fpsLabel.textContent = String(fps);
};

async function loop() {
  const start = performance.now();
  if (!paused && state && !state.done && !ticking) {
    ticking = true;
    try {
      state = await post('/api/tick');
      render(state);
    } finally {
      ticking = false;
    }
  }
  const elapsed = performance.now() - start;
  const delay = Math.max(10, 1000 / fps - elapsed);
  setTimeout(loop, delay);
}

(async () => {
  state = await fetch('/api/state').then(r => r.json());
  render(state);
  loop();
})();
</script>
</body>
</html>
"""


class WebGameSession:
    """Thread-safe server-side session wrapping ``SnakeGame`` + ``InputBuffer``."""

    def __init__(
        self,
        *,
        width: int = 12,
        height: int = 12,
        seed: int | None = None,
        symmetry: int = 0,
        starvation_limit: bool = False,
    ) -> None:
        from sapera.play import InputBuffer

        self._lock = threading.Lock()
        self.config = GameConfig(
            width=width,
            height=height,
            initial_length=min(3, width),
            symmetry=symmetry,
            action_mode="absolute",
            reverse_action_policy="ignore",
            max_steps_without_food="auto" if starvation_limit else None,
        )
        self.game = SnakeGame(config=self.config, seed=seed)
        self.buf = InputBuffer(max_len=2)
        self.best_score = 0

    def snapshot(self) -> dict[str, Any]:
        g = self.game
        return {
            "width": g.width,
            "height": g.height,
            "area": g.area,
            "snake": [list(p) for p in g.snake],
            "direction": int(g.direction),
            "food": list(g.food) if g.food is not None else None,
            "big_egg": list(g.big_egg) if g.big_egg is not None else None,
            "big_egg_timer": g.big_egg_timer,
            "big_egg_duration": g.config.big_egg_duration_steps,
            "big_egg_points": g.config.big_egg_points,
            "score": g.score,
            "best_score": self.best_score,
            "length": g.length,
            "steps": g.steps,
            "done": g.done,
            "won": g.won,
            "death_reason": g.death_reason.name.lower(),
        }

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return self.snapshot()

    def push_input(self, direction: int) -> dict[str, Any]:
        with self._lock:
            accepted = False
            if direction in (0, 1, 2, 3) and not self.game.done:
                accepted = self.buf.push(
                    Direction(direction), self.game.direction, self.game.length
                )
            return {"accepted": accepted}

    def tick(self) -> dict[str, Any]:
        with self._lock:
            if not self.game.done:
                action = self.buf.pop_action(self.game.direction, self.game.length)
                res = self.game.step(int(action))
                if res.score > self.best_score:
                    self.best_score = res.score
            return self.snapshot()

    def reset(self) -> dict[str, Any]:
        with self._lock:
            self.game.reset()
            self.buf.clear()
            return self.snapshot()


def create_web_server(
    *,
    width: int = 12,
    height: int = 12,
    fps: float = 10.0,
    cell_size: int = 38,
    seed: int | None = None,
    symmetry: int = 0,
    starvation_limit: bool = False,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> tuple[ThreadingHTTPServer, WebGameSession]:
    """Create the HTTP server and game session (useful for tests or custom runners)."""
    session = WebGameSession(
        width=width,
        height=height,
        seed=seed,
        symmetry=symmetry,
        starvation_limit=starvation_limit,
    )
    html_bytes = (
        _HTML_TEMPLATE.replace("__INITIAL_FPS__", str(float(fps)))
        .replace("__CELL_SIZE__", str(int(cell_size)))
        .encode("utf-8")
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return None  # keep terminal clean

        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
            elif self.path == "/api/state":
                self._send_json(session.get_state())
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                data = json.loads(raw.decode("utf-8") or "{}")
            except json.JSONDecodeError:
                self._send_json({"error": "invalid json"}, HTTPStatus.BAD_REQUEST)
                return

            if self.path == "/api/input":
                self._send_json(session.push_input(int(data.get("direction", -1))))
            elif self.path == "/api/tick":
                self._send_json(session.tick())
            elif self.path == "/api/reset":
                self._send_json(session.reset())
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

    server = ThreadingHTTPServer((host, port), Handler)
    return server, session


def run_web(
    *,
    width: int = 12,
    height: int = 12,
    fps: float = 10.0,
    cell_size: int = 38,
    seed: int | None = None,
    symmetry: int = 0,
    starvation_limit: bool = False,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> None:
    """Start the playable web server and serve until Ctrl+C."""
    server, _ = create_web_server(
        width=width,
        height=height,
        fps=fps,
        cell_size=cell_size,
        seed=seed,
        symmetry=symmetry,
        starvation_limit=starvation_limit,
        host=host,
        port=port,
    )
    actual_port = server.server_address[1]
    print(f"Sapera Web UI running at http://{host}:{actual_port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
