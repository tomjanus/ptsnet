#!/usr/bin/env python3
"""Plot an EPANET/WNTR network (.inp) file.

Usage:
    python scripts/plot_network.py path/to/network.inp
    python scripts/plot_network.py path/to/network.inp --output network.png
    python scripts/plot_network.py path/to/network.inp --labels
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import wntr


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize a water network from an EPANET .inp file."
    )
    parser.add_argument("inpfile", type=Path, help="Path to the .inp network file")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Save the figure to this file instead of opening a window",
    )
    parser.add_argument(
        "--labels",
        action="store_true",
        help="Show node and link labels",
    )
    parser.add_argument(
        "--title",
        default=None,
        help="Figure title (default: network file name)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.inpfile.is_file():
        raise SystemExit(f"error: .inp file not found: {args.inpfile}")

    network = wntr.network.WaterNetworkModel(str(args.inpfile))

    fig, ax = plt.subplots(figsize=(10, 7))
    wntr.graphics.plot_network(
        network,
        ax=ax,
        title=args.title or args.inpfile.stem,
        node_size=25,
        node_labels=args.labels,
        link_labels=args.labels,
        link_width=1.2,
        show_plot=False,
    )
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_axis_off()
    fig.tight_layout()

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output, dpi=200, bbox_inches="tight")
        print(f"Wrote {args.output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
