"""
VISUALIZAÇÃO: o cachorro em pixel art, no estilo de tela de Tamagotchi (LCD verde).

Gera SVG em texto puro (sem dependências), para a interface Streamlit exibir.
O desenho é original e simples: cabeça de frente + corpo que muda com a postura.

Legenda dos pixels: D = contorno, B = corpo, E = olho, N = focinho, . = vazio
"""

from __future__ import annotations

HEAD = [
    "....DDDDDDDD....",
    "...DBBBBBBBBD...",
    ".DDBBBBBBBBBBDD.",
    "DBBDBBBBBBBBDBBD",
    "DBBDBEBBBBEBDBBD",
    "DBBDBBBBBBBBDBBD",
    ".DDDBBBNNBBBDDD.",
    "....DBBBBBBD....",
    ".....DDDDDD.....",
]

BODY_STANDING = [
    "....DBBBBBBD..DD",
    "...DBBBBBBBBDDBD",
    "...DBBBBBBBBBD..",
    "...DBBBBBBBBD...",
    "...DBD....DBD...",
    "...DBD....DBD...",
    "...DDD....DDD...",
]

BODY_SITTING = [
    "...DBBBBBBBBD...",
    "..DBBBBBBBBBBDDD",
    ".DBBBDBBBBDBBBBD",
    ".DBBBDBBBBDBBBD.",
    ".DBBBDBBBBDBBBD.",
    ".DDDDDDDDDDDDDD.",
]

BODY_LYING = [
    "DBBBBBBBBBBBBBBD",
    "DBBBBBBBBBBBBBBD",
    "DDBBDDDDDDDDBBDD",
]

EMPTY = "." * 16


def _pad(rows: list[str], height: int = 16) -> list[str]:
    return [EMPTY] * (height - len(rows)) + rows


def sprite(pose: str) -> list[str]:
    """Matriz 16x16 para uma pose: em_pe, sentado, deitado, rolar, dar_a_pata, ficar_parado."""
    if pose in ("em_pe", "ficar_parado"):
        return HEAD + BODY_STANDING
    if pose == "sentado":
        return _pad(HEAD + BODY_SITTING)
    if pose == "dar_a_pata":
        rows = _pad(HEAD + BODY_SITTING)
        # pata levantada ao lado da cabeça
        rows[8] = ".DD" + rows[8][3:]
        rows[9] = "DBBD" + rows[9][4:]
        rows[10] = "DBBD" + rows[10][4:]
        return rows
    if pose == "deitado":
        return _pad(HEAD + BODY_LYING)
    if pose == "rolar":
        return list(reversed(_pad(HEAD + BODY_LYING)))  # de barriga para cima!
    raise ValueError(pose)


PALETTE = {"D": "#0f3d1c", "B": "#3dff6e", "E": "#0b1a0f", "N": "#0b1a0f"}
EMOTES = {"biscoito": "🍪", "duvida": "?", "atencao": "!", "feliz": "♥", None: ""}


def svg(pose: str, emote: str | None = None, scale: int = 12, caption: str = "") -> str:
    """SVG do cachorro na pose dada, com um 'balão' opcional e legenda."""
    rows = sprite(pose)
    w = h = 16 * scale
    pad = scale * 2
    W, H = w + 2 * pad, h + 2 * pad + (scale * 2 if caption else 0)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        f'style="max-width:100%;height:auto">',
        f'<rect width="{W}" height="{H}" rx="{scale*2}" fill="#0b1a0f"/>',
    ]
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch in PALETTE:
                parts.append(
                    f'<rect x="{pad + x*scale}" y="{pad + y*scale}" width="{scale}" height="{scale}" fill="{PALETTE[ch]}"/>'
                )
    glyph = EMOTES.get(emote, emote or "")
    if glyph:
        parts.append(
            f'<text x="{W - pad}" y="{pad + scale*2}" font-size="{scale*3}" text-anchor="end" '
            f'fill="#3dff6e" font-family="monospace">{glyph}</text>'
        )
    if caption:
        parts.append(
            f'<text x="{W/2}" y="{H - scale}" font-size="{int(scale*1.4)}" text-anchor="middle" '
            f'fill="#a8ffbf" font-family="monospace">{caption}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)
