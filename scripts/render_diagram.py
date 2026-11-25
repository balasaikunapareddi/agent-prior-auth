"""Render docs/architecture.png (matplotlib, dev-only dependency).

Muted cool palette, short labels, generous spacing — no overlapping
text, no footer strip. Regenerate with:
    .venv/bin/python scripts/render_diagram.py
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

NAVY = "#1f3a5f"
SLATE = "#5b7a99"
TEAL = "#4a7a8c"
LIGHT = "#e8eef4"
LIGHTER = "#f4f7fa"
ORANGE = "#c97b2d"
INK = "#22303c"
MUTED = "#5a6b7a"


def box(ax, x, y, w, h, title, body, face=LIGHT, edge=SLATE,
        title_c=NAVY, body_c=INK):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor=face, edgecolor=edge, linewidth=1.4))
    ax.text(x + w / 2, y + h - 0.30, title, ha="center", va="top",
            fontsize=11, fontweight="bold", color=title_c)
    ax.text(x + w / 2, y + h - 0.68, body, ha="center", va="top",
            fontsize=8.5, color=body_c, linespacing=1.6)


def varrow(ax, x, y1, y2, color=SLATE, label="", label_x=None):
    ax.add_patch(FancyArrowPatch(
        (x, y1), (x, y2), arrowstyle="-|>", mutation_scale=13,
        linewidth=1.4, color=color, shrinkA=2, shrinkB=2))
    if label:
        ax.text(label_x if label_x is not None else x + 0.12,
                (y1 + y2) / 2, label, ha="left", va="center",
                fontsize=8, color=MUTED)


def harrow(ax, x1, x2, y, color=SLATE, label=""):
    ax.add_patch(FancyArrowPatch(
        (x1, y), (x2, y), arrowstyle="-|>", mutation_scale=13,
        linewidth=1.4, color=color, shrinkA=2, shrinkB=2))
    if label:
        ax.text((x1 + x2) / 2, y + 0.16, label, ha="center",
                va="bottom", fontsize=8, color=MUTED)


def main() -> None:
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(6, 7.7, "agent-prior-auth — a multi-agent team over the prior-auth-api",
            ha="center", va="center", fontsize=14, fontweight="bold", color=NAVY)
    ax.text(6, 7.35, "Agents recommend. A human reviewer decides. The API stays the system of record.",
            ha="center", va="center", fontsize=10, color=MUTED)

    # Row 1: fax -> coordinator -> member
    box(ax, 0.4, 5.85, 2.3, 1.25, "Messy fax / email",
        "free text, untrusted\nparsed deterministically", face=LIGHTER)
    box(ax, 4.35, 5.85, 3.3, 1.25, "Coordinator",
        "delegates each step, in order\nnever decides anything",
        face=NAVY, edge=NAVY, title_c="white", body_c="#d7e2ec")
    box(ax, 9.3, 5.85, 2.3, 1.25, "Member",
        "plain-language message\nmember view only", face=LIGHTER)
    harrow(ax, 2.7, 4.35, 6.47)
    harrow(ax, 7.65, 9.3, 6.47, label="explains")

    # Row 2: five specialists
    agents = [
        ("Intake", "parses the fax\nsubmits via the API\nquotes the API's fixes"),
        ("Coverage", "checks coverage on\nthe date of service\nfrom the API verdict"),
        ("Review assistant", "reads the case\nrecommends per procedure\nnever decides"),
        ("Member explainer", "member view only\nno note, no reason\nplain language"),
        ("Audit agent", "cross-checks the trail\nflags gaps\nrecords appeals"),
    ]
    x = 0.4
    for title, body in agents:
        box(ax, x, 4.15, 2.24, 1.55, title, body)
        varrow(ax, x + 1.12, 5.85, 5.70)
        x += 2.4

    # Row 3: human gate + API
    box(ax, 0.4, 2.30, 3.4, 1.45, "Human reviewer",
        "reads the recommendation\nclaims + decides in the API\nthe ONLY decide path",
        face="#fdf3e7", edge=ORANGE, title_c=ORANGE)
    box(ax, 4.4, 2.30, 7.2, 1.45, "prior-auth-api  (system of record)",
        "submit · queue · claim · decision · audit trail · support search\n"
        "validation with fixes · conflict rule · role-scoped views · decisions final",
        face=LIGHT, edge=NAVY)
    # Review assistant -> human reviewer (orange, "recommends")
    ax.add_patch(FancyArrowPatch(
        (6.9, 4.15), (3.3, 3.78), arrowstyle="-|>", mutation_scale=13,
        linewidth=1.4, color=ORANGE, shrinkA=2, shrinkB=2))
        # Intake -> API (submit), Audit -> API (reads trail)
    varrow(ax, 1.52, 4.15, 3.75, label="submits")
    varrow(ax, 10.72, 4.15, 3.75, label="reads trail", label_x=9.15)

    # Row 4: activity log strip
    box(ax, 0.4, 0.55, 11.2, 1.15, "Agent-activity log  (append-only, hash-chained)",
        "every agent step is recorded here — the API has no endpoint for agent activity,\n"
        "so the audit agent reads this log next to the API audit trail",
        face=LIGHTER, edge=MUTED)
    varrow(ax, 8.0, 2.30, 1.70, label="every step logged", label_x=8.15)

    fig.savefig("docs/architecture.png", dpi=200, bbox_inches="tight",
                facecolor="white")
    print("wrote docs/architecture.png")


if __name__ == "__main__":
    main()
