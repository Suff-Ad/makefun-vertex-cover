[![make.fun](https://make.fun/badge/u-bryanphan-minimum-vertex-cover-fast-exact-graph-b785c0fd.svg)](https://make.fun)
[![rank](https://make.fun/badge/u-bryanphan-minimum-vertex-cover-fast-exact-graph-b785c0fd/Suff-Ad/makefun-vertex-cover/rank.svg)](https://make.fun)
[![reward](https://make.fun/badge/u-bryanphan-minimum-vertex-cover-fast-exact-graph-b785c0fd/Suff-Ad/makefun-vertex-cover/reward.svg)](https://make.fun)

# Minimum Vertex Cover — fast exact solver

A small Python program that reads a graph and prints a smallest set of
vertices touching every edge. It is an entry for the make.fun bounty
"Minimum Vertex Cover: Fast Exact Graph Solver", so it is tuned for
speed on the bounty's graphs while staying exact: the answer it prints
is always a minimum cover, never an approximation. Built and entered
by @ff-driano with an AI coding agent, whose session transcripts ship
with the entry as the bounty requires.

## How it solves

The solver first strips the easy parts of the graph away: isolated
vertices and leaves are settled immediately (a leaf's neighbour is
always worth taking), and what remains splits into independent pieces
that can be solved one by one. For each remaining piece it runs a
branch-and-bound search over the highest-degree vertex, using a greedy
matching as a lower bound to cut branches that cannot beat the best
cover found so far. A packing bound from disjoint small structures
tightens the estimate further on denser pieces, and when a piece is
small enough the search switches to a direct subset check. Memoised
results for repeated subgraphs keep the same work from being done
twice.

## Running it

```
python3 main.py < graph.txt
```

Input follows the bounty format: a header line, then the edges. The
output is the chosen vertices, one per line. The program uses only the
Python standard library and needs no setup.

## Licence

MIT — see the `LICENSE` file in this repository.
