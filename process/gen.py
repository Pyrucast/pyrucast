"""Generates the two diagrams of this folder: pull-request.svg and release.svg.

Run from anywhere: `python3 process/gen.py`. The files are written next to this script.

Styles are SVG attributes, not CSS: every renderer reads them. A label with `|`
spans several lines.
"""

from pathlib import Path

W = 800
INK = "#1a1817"
MUTED = "#5b4f4a"
CARD = "#fff8f5"
LANE = "#f7d3ca"
COLOR = {"a": "#0d7680", "m": "#990f3d"}  # a: automatic, m: manual
STROKE = {
    "a": f'fill="none" stroke="{COLOR["a"]}" stroke-width="2"',
    "m": f'fill="none" stroke="{COLOR["m"]}" stroke-width="2" stroke-dasharray="6 4"',
}
HEAD = "\n".join(
    [
        "<defs>",
        *(
            f'<marker id="k{k}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{c}"/></marker>'
            for k, c in COLOR.items()
        ),
        "</defs>",
        '<g font-family="Helvetica Neue, Arial, sans-serif">',
        "",
    ]
)


def text(x, y, content, size=11, weight=None, fill=MUTED, anchor="middle"):
    bold = f' font-weight="{weight}"' if weight else ""
    return (
        f'<text font-size="{size}"{bold} fill="{fill}" x="{x}" y="{y}" '
        f'text-anchor="{anchor}">{content}</text>'
    )


def lanes(h, heads):
    out = [f'<rect x="0" y="0" width="{W}" height="{h}" fill="{CARD}"/>']
    out += [
        f'<rect fill="{LANE}" x="{x}" y="0" width="200" height="{h}"/>'
        for x in (0, 400)
    ]
    for i, (title, sub) in enumerate(heads):
        cx = 100 + 200 * i
        out.append(text(cx, 22, title, 13, 800, INK))
        if sub:
            out.append(text(cx, 38, sub))
    return out


def box(x, y, title, sub="", w=170, h=56):
    cx = x + w / 2
    rect = (
        f'<rect fill="{CARD}" stroke="{INK}" stroke-width="1.2" x="{x}" y="{y}" '
        f'width="{w}" height="{h}" rx="8"/>'
    )
    out = [rect]
    if sub:
        out.append(text(cx, y + 23, title, 13, 600, INK))
        out.append(text(cx, y + 41, sub))
    else:
        out.append(text(cx, y + 32, title, 13, 600, INK))
    return out


def edge(kind, d, label="", at=(0, 0), anchor="middle", head=True):
    mark = f' marker-end="url(#k{kind})"' if head else ""
    out = [f'<path {STROKE[kind]} d="{d}"{mark}/>']
    for i, line in enumerate(label.split("|") if label else []):
        out.append(text(at[0], at[1] + 13 * i, line, 11, 600, COLOR[kind], anchor))
    return out


def legend(y):
    return [
        *edge("a", f"M20 {y}H66"),
        text(76, y + 4, "automatic: the CI starts by itself", anchor="start"),
        *edge("m", f"M300 {y}H346"),
        text(
            356,
            y + 4,
            "manual: the maintainer, or an agent the maintainer starts",
            anchor="start",
        ),
    ]


def svg(h, label, body):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h}" width="{W}" height="{h}" '
        f'role="img" aria-label="{label}">\n{HEAD}'
        + "\n".join(body)
        + "\n</g>\n</svg>\n"
    )


def pull_request():
    h = 630
    b = lanes(
        h,
        [
            ("Developer", "maintainer, contributor, agents"),
            ("CI", ""),
            ("Opus reviewer", "fresh session"),
            ("Maintainer", ""),
        ],
    )
    b += box(15, 60, "Open the pull request", "code, tests, docs, issue")
    b += box(215, 150, "Check the branch", "check_all")
    b += box(415, 240, "Review", "issue + diff, repository rules")
    b += box(615, 240, "Decide", "after 2 round trips")
    b += box(15, 330, "Fix", "new commits")
    b += box(415, 430, "Merge")
    b += box(615, 430, "Approve")
    b += box(415, 520, "master", "branch up to date before merging", w=370, h=50)
    b += edge("a", "M185 88H300V150", "push", (242, 82))
    b += edge("m", "M215 185H70V330", "red", (140, 179))
    b += edge("a", "M130 330V225H300V206", "push, CI runs again", (215, 219))
    b += edge("m", "M385 178H500V240", "green", (442, 172))
    b += edge("m", "M415 285H360V358H185", "changes requested", (272, 352))
    b += edge("m", "M585 268H615")
    b += edge(
        "m", "M500 296V430", "from maintainer's account,|accepted", (492, 392), "end"
    )
    b += edge("m", "M540 296V400H700V430", "from other account,|accepted", (620, 381))
    b += edge("m", "M700 296V400", "decided", (708, 352), "start", head=False)
    b += edge("m", "M615 458H585")
    b += edge("m", "M500 486V520")
    b += legend(605)
    return svg(
        h, "Regular pull request: process, actors and automatic or manual steps.", b
    )


def release():
    h = 890
    b = lanes(
        h,
        [
            ("Release developer", "maintainer or contributor"),
            ("CI: release pull request", ""),
            ("Maintainer", ""),
            ("CI: publication", ""),
        ],
    )
    b += box(15, 60, "check_new_version.sh", "all checks, locally")
    b += box(15, 150, "set_new_version.sh", "branch, version, commit, PR")
    b += box(215, 240, "Full checks", "+ gmsh, MFront, cargo package")
    b += box(15, 330, "Fix", "through a regular PR")
    b += box(215, 330, "Build the packages", "sdist, Linux, Windows, macOS")
    b += box(415, 420, "Approve")
    b += box(215, 510, "Merge", "branch up to date with master")
    b += box(215, 600, "Tag", "vX.Y.Z on the merged commit")
    b += box(615, 690, "Rebuild the packages", "from the tag")
    b += box(615, 780, "Publish", "crates.io, PyPI, then GitHub")
    b += edge("m", "M100 116V150", "all green", (108, 138), "start")
    b += edge("a", "M185 178H300V240", "push", (242, 172))
    b += edge("m", "M215 268H130V330", "red", (172, 262))
    b += edge("m", "M70 330V206", "run again", (62, 272), "end")
    b += edge("a", "M300 296V330", "green", (308, 317), "start")
    b += edge("a", "M300 386V510", "from maintainer's account", (308, 496), "start")
    b += edge("a", "M385 358H500V420", "from other account", (442, 352))
    b += edge("m", "M500 476V538H385", "approval", (442, 532))
    b += edge("a", "M300 566V600")
    b += edge("a", "M300 656V718H615", "calls the publication", (458, 712))
    b += edge("a", "M700 746V780")
    b += legend(865)
    return svg(
        h, "Release pull request: process, actors and automatic or manual steps.", b
    )


here = Path(__file__).parent
(here / "pull-request.svg").write_text(pull_request())
(here / "release.svg").write_text(release())
