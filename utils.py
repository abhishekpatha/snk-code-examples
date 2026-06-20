from itertools import combinations

import numpy as np


def tuple_to_label(index_tuple):
    """
    Convert an index tuple like (1, 2, 3, 4) to the label '1234'.
    """
    return "".join(map(str, index_tuple))


def clean_number(x, tol=1e-10):
    """
    Clean very small numerical values caused by floating-point error.
    """
    if abs(x) < tol:
        return 0.0
    return float(x)


def get_principal_minor_dict(A, k, tol=1e-10):
    """
    Return a dictionary of all k x k principal minors.

    The keys are 1-based index tuples.

    Example
    -------
    If k = 3, then one dictionary entry is

        d[(1, 2, 3)] = det(A[{1,2,3},{1,2,3}]).

    Internally Python uses 0-based indexing, but the output uses
    mathematical 1-based indexing.
    """
    n = A.shape[0]
    d = {}

    for index_set in combinations(range(n), k):
        submatrix = A[np.ix_(index_set, index_set)]
        det_value = np.linalg.det(submatrix)

        one_based_index_set = tuple(i + 1 for i in index_set)
        d[one_based_index_set] = clean_number(det_value, tol)

    return d


def print_minors_pretty_table(A, k):
    """
    Print all k x k principal minors in a simple console table.
    """
    d = get_principal_minor_dict(A, k)

    print(f"{'Index set':<15} {'Principal minor':>20}")
    print("-" * 40)

    for I, value in d.items():
        print(f"{tuple_to_label(I):<15} {value:>20.10g}")


def build_graph_from_minors(d_3, d_4, n=5, tol=1e-10):
    """
    Build the graph G_M^{5,3}.

    Vertices
    --------
    The vertices are all 4-subsets I of [n].

    Edges
    -----
    There is an edge I -- J if

        d_3[I intersection J] > 0.

    For n = 5, the vertices are

        1234, 1235, 1245, 1345, 2345.

    Vertex colors
    -------------
    A vertex I is colored red if d_4[I] > 0.
    It is colored blue if d_4[I] = 0.
    """
    import networkx as nx

    vertices = list(combinations(range(1, n + 1), 4))

    G = nx.Graph()

    for I in vertices:
        label = tuple_to_label(I)
        value = d_4.get(I, 0.0)
        color = "red" if value < tol else "blue"

        G.add_node(
            label,
            index_set=I,
            color=color,
            value=value,
        )

    for I, J in combinations(vertices, 2):
        intersection = tuple(sorted(set(I).intersection(J)))

        if len(intersection) == 3:
            value = d_3.get(intersection, 0.0)

            if value > tol:
                G.add_edge(
                    tuple_to_label(I),
                    tuple_to_label(J),
                    intersection=intersection,
                    value=value,
                )

    return G


def print_graph_console(G):
    """
    Print the graph in the console using vertices, colors, and edges.
    """
    print("Vertices:")
    for v in sorted(G.nodes):
        color = G.nodes[v]["color"]
        value = G.nodes[v]["value"]
        print(f"{v}: {color}, d_4[{v}] = {value:.10g}")

    print()

    if G.number_of_edges() == 0:
        print("No edges. Empty graph.")
        return

    print("Edges:")
    for u, v, data in sorted(G.edges(data=True)):
        K = tuple_to_label(data["intersection"])
        value = data["value"]
        print(f"{u} -- {v} because d_3[{K}] = {value:.10g} > 0")


def draw_graph(G, show=True, save_path=None):
    """
    Draw the graph using networkx and matplotlib.

    Parameters
    ----------
    G : networkx.Graph
        Graph constructed by build_graph_from_minors.

    show : bool
        If True, display the matplotlib window.

    save_path : str or None
        If given, save the figure to this path.
    """
    import matplotlib.pyplot as plt
    import networkx as nx

    node_colors = [G.nodes[v]["color"] for v in G.nodes]

    plt.figure(figsize=(8, 6))

    # Circular layout is good here because G_M^{5,3} has five vertices.
    pos = nx.circular_layout(G)

    nx.draw(
        G,
        pos,
        with_labels=True,
        node_color=node_colors,
        node_size=2000,
        edgecolors="black",
        linewidths=1.5,
        width=2,
        font_size=12,
        font_weight="bold",
    )

    plt.title(r"Graph $G_{\mathbf{M}}^{5,3}$")
    plt.axis("off")

    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight", dpi=300)

    if show:
        plt.show()
    else:
        plt.close()
