"""Make the viewer's two mono font files from IBM Plex Mono 2.5.0.

Usage, from viewer/, with IBM's release unpacked in a directory of its own:

    uvx --from 'fonttools[woff]==4.69.1' python -I scripts/font.py IBM_PLEX_MONO_DIR src/theme/fonts

IBM_PLEX_MONO_DIR is the `ibm-plex-mono` folder of IBM's `ibm-plex-mono.zip` (release
`@ibm/plex-mono@1.1.0`, Plex Mono 2.5.0). The subset is Google Fonts' `latin` range plus arrows,
geometric shapes and the ⊘ glyph. A subset is a Modified Version under the SIL Open Font
Licence 1.1, and "Plex" is a Reserved Font Name, so the family is renamed "Tunvord Mono".
"""

import sys
from pathlib import Path

from fontTools import subset
from fontTools.ttLib import TTFont

UNICODES = (
    "U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+0304,U+0308,U+0329,"
    "U+2000-206F,U+20AC,U+2122,U+2190-2199,U+2212,U+2215,U+2298,U+25A0-25FF,U+FEFF,U+FFFD"
)
WEIGHTS = {"400": "Regular", "500": "Medium"}


def make(source: Path, out: Path, weight: str) -> None:
    style = WEIGHTS[weight]
    options = subset.Options()
    options.flavor = "woff2"
    options.layout_features += ["tnum", "zero"]
    font = TTFont(source, recalcTimestamp=False)  # the same input gives the same bytes
    subsetter = subset.Subsetter(options)
    subsetter.populate(unicodes=subset.parse_unicodes(UNICODES))
    subsetter.subset(font)
    table = font["name"]
    renamed = {
        1: "Tunvord Mono" if weight == "400" else "Tunvord Mono Medium",
        2: "Regular",
        3: f"TunvordMono-{style};subset of IBM Plex Mono 2.5.0",
        4: f"Tunvord Mono {style}",
        6: f"TunvordMono-{style}",
        10: "Tunvord Mono is a Latin subset of IBM Plex Mono 2.5.0, renamed as the SIL OFL 1.1 "
        "requires of a Modified Version.",
        16: "Tunvord Mono",
        17: style,
    }
    table.names = [n for n in table.names if n.nameID not in renamed and n.nameID not in (18, 21, 22)]
    for name_id, text in renamed.items():
        table.setName(text, name_id, 3, 1, 0x409)
    font.flavor = "woff2"
    font.save(out / f"tunvord-mono-{weight}.woff2")


def main() -> None:
    plex, out = Path(sys.argv[1]), Path(sys.argv[2])
    for weight, style in WEIGHTS.items():
        make(plex / f"fonts/complete/ttf/IBMPlexMono-{style}.ttf", out, weight)


if __name__ == "__main__":
    main()
