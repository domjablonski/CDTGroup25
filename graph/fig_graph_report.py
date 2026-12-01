"""Report-sized figure of the PMI ingredient graph coloured by Louvain community (R4, section 3.2).

Same graph and communities as run_graph.py (PCY pairs at 0.1 % support if data/processed/pcy_handoff exists,
otherwise the same pairs counted exactly; PMI weights; threshold keeping 90 % of the ingredients connected;
Louvain seed 42), drawn at the width of a report page with readable labels.

Usage (repo root): python graph/fig_graph_report.py -> graph/figures/graph_pmi_report.pdf and .png
"""
from pathlib import Path

import graphs
from run_graph import FIGURES, MIN_LCC_SHARE, load_pairs, plot_graph, sweep_all

PCY_HANDOFF = Path(__file__).resolve().parents[1] / "data" / "processed" / "pcy_handoff"


def main() -> None:
    recipes = graphs.load_recipes()
    pairs, source = load_pairs(recipes, PCY_HANDOFF if PCY_HANDOFF.exists() else None, 0.001)
    sweep = sweep_all(pairs)
    threshold = graphs.choose_threshold(sweep[sweep["weighting"] == "pmi"], MIN_LCC_SHARE)
    G = graphs.ingredient_graph(graphs.pmi_weights(pairs), "pmi", min_weight=threshold)
    counts = dict(zip(pairs["item_a"], pairs["count_a"])) | dict(zip(pairs["item_b"], pairs["count_b"]))
    partition = graphs.louvain(G)
    for ext in ("pdf", "png"):
        plot_graph(G, partition, counts, FIGURES / f"graph_pmi_report.{ext}", n_nodes=110, figsize=(6.4, 3.6),
                   font=5.5, max_labels=16, node_scale=260, label_gap=(0.22, 0.08), legend_outside=True)
    print(f"pairs: {source}; {G.number_of_nodes()} ingredients, {max(partition.values()) + 1} communities "
          f"-> {FIGURES / 'graph_pmi_report.pdf'}")


if __name__ == "__main__":
    main()
