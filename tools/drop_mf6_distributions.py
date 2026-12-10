# SPDX-License-Identifier: MIT
"""Replace every MF=6 product's energy-angle distribution with LAW=0 (none).

An MF=6 section is mostly distributions: a TENDL proton evaluation's MF=6 MT=5
is 1.5 MB of them around a few kilobytes of product yields. A fixture for a
reader that takes only the yields (the transmutation chain's MT=5 products)
does not need them, and the format has a way to say a product has none: LAW=0.
This rewrites each product's yield record with LAW=0 and drops the records of
its distribution, leaving a valid tape whose yields are the evaluation's own.

    python tools/drop_mf6_distributions.py in.endf out.endf

Usually run after ``tools/trim_endf.py`` has cut the tape down to the sections
a fixture needs. The MF=1 MT=451 directory is left as it was, so its line
counts for MF=6 no longer describe the tape; neither reader uses them.
"""

from __future__ import annotations

import sys
from pathlib import Path


def control(line: str) -> tuple[int, int, int]:
    """The (MAT, MF, MT) in columns 67 to 75."""

    def field(a: int, b: int) -> int:
        s = line[a:b].strip()
        return int(s) if s else 0

    return field(66, 70), field(70, 72), field(72, 75)


def ints(line: str) -> list[int]:
    """The four integer fields of a CONT, TAB1, TAB2 or LIST header."""
    return [int(line[a : a + 11].strip() or 0) for a in (22, 33, 44, 55)]


def lines_for(count: int, per_line: int) -> int:
    return (count + per_line - 1) // per_line


class Section:
    """A cursor over one section's lines."""

    def __init__(self, lines: list[str]) -> None:
        self.lines = lines
        self.at = 0

    def take(self, n: int = 1) -> list[str]:
        out = self.lines[self.at : self.at + n]
        if len(out) != n:
            raise ValueError("the section ends inside a record")
        self.at += n
        return out

    def tab1(self) -> list[str]:
        head = self.take()
        _, _, nr, np_ = ints(head[0])
        return head + self.take(lines_for(nr, 3) + lines_for(np_, 3))

    def tab2(self) -> tuple[list[str], int]:
        head = self.take()
        _, _, nr, nz = ints(head[0])
        return head + self.take(lines_for(nr, 3)), nz

    def list(self) -> list[str]:
        head = self.take()
        _, _, npl, _ = ints(head[0])
        return head + self.take(lines_for(npl, 6))


def skip_distribution(section: Section, law: int) -> None:
    """Step over the records of one product's LAW."""
    if law in (0, 3, 4):
        return
    if law in (1, 2, 5):
        _, ne = section.tab2()
        for _ in range(ne):
            section.list()
    elif law == 6:
        section.take()
    elif law == 7:
        _, ne = section.tab2()
        for _ in range(ne):
            _, nmu = section.tab2()
            for _ in range(nmu):
                section.tab1()
    else:
        raise ValueError(f"LAW={law} is not one this tool knows how to step over")


def strip(lines: list[str]) -> list[str]:
    """One MF=6 section, SEND excluded, with every product at LAW=0."""
    section = Section(lines)
    head = section.take()
    nk = ints(head[0])[2]
    out = head
    for _ in range(nk):
        product = section.tab1()
        lip, law, nr, np_ = ints(product[0])
        skip_distribution(section, law)
        product[0] = (
            product[0][:22] + f"{lip:>11}{0:>11}{nr:>11}{np_:>11}" + product[0][66:]
        )
        out += product
    if section.at != len(lines):
        raise ValueError("records are left over after the last product")
    return out


def renumber(lines: list[str]) -> list[str]:
    """Columns 76 to 80 as a count from 1, as a section's lines carry."""
    return [
        f"{line[:75]}{n % 100000:>5}\n" if len(line.rstrip("\n")) > 75 else line
        for n, line in enumerate(lines, start=1)
    ]


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    source, target = sys.argv[1:]
    lines = Path(source).read_text().splitlines(keepends=True)

    out: list[str] = []
    pending: list[str] = []
    for line in lines:
        try:
            _, mf, mt = control(line)
        except ValueError:
            out.append(line)
            continue
        if mf == 6 and mt > 0:
            pending.append(line)
            continue
        if pending:
            out += renumber(strip(pending))
            pending = []
        out.append(line)
    Path(target).write_text("".join(out))
    print(f"{source} -> {target}: {len(lines)} lines -> {len(out)}", file=sys.stderr)


if __name__ == "__main__":
    main()
