import itertools
from itertools import combinations
import numpy as np


def numerical_rank(A, rtol=1e-8, atol=1e-12):
    """
    Compute the numerical rank using singular values.
    """
    A = np.asarray(A, dtype=float)

    if A.size == 0:
        return 0

    singular_values = np.linalg.svd(A, compute_uv=False)

    if singular_values.size == 0:
        return 0

    tolerance = max(atol, rtol * singular_values[0])

    return int(np.sum(singular_values > tolerance))


def construct_V_M(M, k=3, rtol=1e-8, atol=1e-12):
    """
    Construct the matrix V_M representing

        X_J adj(M_J) = 0

    for every rank-(k-1) principal submatrix M_J.

    Since

        adj(M_J) = u_J u_J^T,

    this is equivalent to

        X_J u_J = 0.

    The variables corresponding to X are ordered as

        x_11, x_12, ..., x_1n,
              x_22, ..., x_2n,
                       ...,
                             x_nn.

    Returns
    -------
    V_M : numpy.ndarray
        Coefficient matrix of the linear system.

    variable_pairs : list[tuple[int, int]]
        Symmetric variable corresponding to each column.

    block_information : list[dict]
        Information about the rank-(k-1) principal blocks.
    """
    M = np.asarray(M, dtype=float)

    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError("M must be a square matrix.")

    if not np.allclose(M, M.T, rtol=rtol, atol=atol):
        raise ValueError("M must be symmetric.")

    n = M.shape[0]

    variable_pairs = [
        (i, j)
        for i in range(n)
        for j in range(i, n)
    ]

    column_index = {
        pair: column
        for column, pair in enumerate(variable_pairs)
    }

    rows = []
    block_information = []

    for J in combinations(range(n), k):
        M_J = M[np.ix_(J, J)]

        eigenvalues, eigenvectors = np.linalg.eigh(M_J)

        spectral_scale = max(
            1.0,
            np.max(np.abs(eigenvalues))
        )

        eigenvalue_tolerance = max(
            atol,
            rtol * spectral_scale
        )

        nonzero_mask = (
            np.abs(eigenvalues) > eigenvalue_tolerance
        )

        rank_M_J = int(np.sum(nonzero_mask))

        # Full-rank blocks do not contribute equations.
        if rank_M_J == k:
            continue

        if rank_M_J != k - 1:
            raise ValueError(
                f"Principal block "
                f"{tuple(i + 1 for i in J)} has rank "
                f"{rank_M_J}; expected rank {k - 1} or {k}."
            )

        significant_eigenvalues = eigenvalues[nonzero_mask]

        if np.any(significant_eigenvalues < -eigenvalue_tolerance):
            raise ValueError(
                f"Principal block "
                f"{tuple(i + 1 for i in J)} is not PSD."
            )

        null_index = np.argmin(np.abs(eigenvalues))
        null_vector = eigenvectors[:, null_index]

        # For a rank-(k-1) PSD matrix,
        #
        # adj(M_J) = pseudodet(M_J) * v v^T,
        #
        # where v is a unit null vector.
        pseudo_determinant = np.prod(significant_eigenvalues)

        u_J = np.sqrt(pseudo_determinant) * null_vector

        # Fix the arbitrary sign of the eigenvector so that V_M is
        # reproducible between different runs.
        pivot = np.argmax(np.abs(u_J))

        if u_J[pivot] < 0:
            u_J = -u_J

        block_information.append({
            "indices": tuple(i + 1 for i in J),
            "rank": rank_M_J,
            "eigenvalues": eigenvalues,
            "u_J": u_J,
        })

        # Add the k equations X_J u_J = 0.
        for local_row, global_row in enumerate(J):
            equation = np.zeros(len(variable_pairs))

            for local_column, global_column in enumerate(J):
                row = min(global_row, global_column)
                column = max(global_row, global_column)

                variable = (row, column)

                equation[column_index[variable]] += (
                    u_J[local_column]
                )

            rows.append(equation)

    if rows:
        V_M = np.vstack(rows)
    else:
        V_M = np.zeros(
            (0, len(variable_pairs)),
            dtype=float
        )

    return V_M, variable_pairs, block_information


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


def print_minors_pretty_table(A, k,tol=1e-8):
    """
    Print all k x k principal minors in a simple console table.
    """
    d = get_principal_minor_dict(A, k)

    print(f"{'Index set':<15} {'Principal minor':>20}")
    print("-" * 40)

    for I, value in d.items():
        if np.abs(value) <= tol:
            print(f"{tuple_to_label(I):<15} {0:>20}")
        else:
            print(f"{tuple_to_label(I):<15} {value:>20.10g}")


def build_graph_from_minors(d_3, d_4, n=5, tol=1e-8):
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
        color = "red" if value < 0 else "blue"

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
