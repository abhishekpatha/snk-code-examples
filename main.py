#!/usr/bin/env python3

import argparse
import numpy as np

from utils import (
    print_minors_pretty_table,
    get_principal_minor_dict,
    build_graph_from_minors,
    print_graph_console,
    draw_graph,
    numerical_rank,
    construct_V_M
)


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Compute principal minors of a symmetric matrix and optionally "
            "plot the graph G_M^{5,3}."
        )
    )

    parser.add_argument(
        "filename",
        help="Path to the text file containing the matrix."
    )

    parser.add_argument(
        "size_of_principal_submatrix",
        type=int,
        nargs="?",
        default=None,
        help=(
            "Size k of the k x k principal submatrices. "
            "If not given, prints both k=3 and k=4."
        )
    )

    parser.add_argument(
        "--graph",
        action="store_true",
        help=(
            "Output and plot the graph whose vertices are 4-subsets and whose "
            "edges are determined by positive 3x3 principal minors."
        )
    )

    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Build the graph but do not display the matplotlib window."
    )

    parser.add_argument(
        "--save-graph",
        default=None,
        help="Optional path to save the graph figure, for example graph.png."
    )

    return parser.parse_args()


def main():
    args = parse_arguments()

    A = np.loadtxt(args.filename)

    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("Input matrix must be square.")

    n = A.shape[0]
    V_M, variable_pairs, block_information = construct_V_M(A)
    print("Shape of V_M:", V_M.shape)
    print("Rank of V_M:", numerical_rank(V_M))
    print("Nullity of V_M:", V_M.shape[1] - numerical_rank(V_M))

    if args.size_of_principal_submatrix is None:
        ks = [3, 4]
    else:
        ks = [args.size_of_principal_submatrix]

    for k in ks:
        if k <= 0 or k > n:
            raise ValueError(f"k must satisfy 1 <= k <= {n}.")

        print()
        print(f"Principal minors of size {k} x {k}")
        print("=" * 50)
        print_minors_pretty_table(A, k)

    if args.graph:
        if n != 5:
            raise ValueError(
                "The graph G_M^{5,3} in this script is defined for a 5 x 5 matrix."
            )

        d_3 = get_principal_minor_dict(A, 3)
        d_4 = get_principal_minor_dict(A, 4)

        G = build_graph_from_minors(d_3, d_4, n=5)

        print()
        print("Graph G_M^{5,3}")
        print("=" * 50)
        print_graph_console(G)

        draw_graph(
            G,
            show=not args.no_show,
            save_path=args.save_graph,
        )



if __name__ == "__main__":
    main()
