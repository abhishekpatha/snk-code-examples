# Snk Graph Code

This repository computes principal minors of a square matrix and optionally builds the graph
\(G_{\mathbf{M}}^{5,3}\).

## Repository structure

```text
.
├── main.py
├── utils.py
├── pyproject.toml
├── requirements.txt
├── mathematica_files/
├── examples/
└── counter_examples/
```

## Installation

Using `pyproject.toml`:

```bash
pip install -e .
```

Alternatively, using `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Usage

Print both \(3 \times 3\) and \(4 \times 4\) principal minors:

```bash
python main.py examples/sample_matrix.txt
```

Print only \(3 \times 3\) principal minors:

```bash
python main.py examples/sample_matrix.txt 3
```

Print only \(4 \times 4\) principal minors:

```bash
python main.py examples/sample_matrix.txt 4
```

Print minors and plot the graph:

```bash
python main.py examples/sample_matrix.txt --graph
```

Save the graph without opening a matplotlib window:

```bash
python main.py examples/sample_matrix.txt --graph --no-show --save-graph graph.png
```

If installed using

```bash
pip install -e .
```

then you can also run

```bash
snk-minors examples/sample_matrix.txt --graph
```

## Graph rule

The vertices are the \(4\)-subsets of \([5]\):

```text
1234, 1235, 1245, 1345, 2345
```

There is an edge between two vertices \(I\) and \(J\) if

\[
d_3[I \cap J] > 0.
\]

The vertex \(I\) is colored red if

\[
d_4[I] < 0,
\]

and blue if

\[
d_4[I] = 0.
\]
