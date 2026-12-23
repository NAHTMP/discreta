from pathlib import Path

if __package__:
    from .data_transfer.db_importation import import_data_as_dictionary
    from .evaluation import hamming_errors, hamming_silhouette
    from .k_modes.clustering import Clustering
else:
    from data_transfer.db_importation import import_data_as_dictionary
    from evaluation import hamming_errors, hamming_silhouette
    from k_modes.clustering import Clustering


# Example configuration. Relative paths start at the repository root.
INPUT_FORMAT = "csv"
DATASET_PATH = "examples/synthetic_binary.csv"
ID_COLUMN = "sample_id"
FEATURE_COLUMNS = None  # All remaining columns, or an ordered list of names.
SQLITE_TABLE = None
SQLITE_ORDER_BY = None  # Ascending, with the identifier as a tie-breaker.
LIMIT = None
K = 3
SEED = 42
MAX_ITERATIONS = 100
COMPUTE_SILHOUETTE = False
SHOW_PCA = True
SHOW_HEATMAP = False


def main():
    print("Starting incremental binary mode-based clustering.")
    data = import_data_as_dictionary(
        input_format=INPUT_FORMAT,
        path=Path(__file__).resolve().parents[1] / DATASET_PATH,
        id_column=ID_COLUMN,
        feature_columns=FEATURE_COLUMNS,
        table=SQLITE_TABLE,
        order_by=SQLITE_ORDER_BY,
        limit=LIMIT,
        return_feature_names=SHOW_HEATMAP,
    )
    if SHOW_HEATMAP:
        data, feature_names = data
    print(f"Loaded {len(data)} observations.")
    clustering = Clustering(data, k=K, seed=SEED, max_iterations=MAX_ITERATIONS)
    result = clustering.run()
    print(f"Insertions: {result.insertion_count}. Refinement passes: {result.refinement_iterations}.")
    print(f"Termination: {result.termination_reason}. Hamming objective: {result.objective}.")
    print(f"Cluster sizes: {result.cluster_sizes}. Empty indices: {result.empty_clusters}.")
    if not result.converged:
        print("Refinement limit reached. Representatives may no longer be modes.")

    mean, normalized, costs = hamming_errors(clustering, result)
    print(f"Mean Hamming error: {mean:.6g}. Normalized Hamming error: {normalized:.7g}.")
    print(f"Cluster objectives (index order): {costs}.")
    if COMPUTE_SILHOUETTE:
        score = hamming_silhouette(clustering, result)
        label = "undefined" if score is None else f"{score:.8f}"
        print(f"Hamming silhouette: {label}")

    if not (SHOW_PCA or SHOW_HEATMAP):
        return
    if __package__:
        from .visualization.graph import plot_clusters, plot_representatives, plt
    else:
        from visualization.graph import plot_clusters, plot_representatives, plt
    if SHOW_PCA:
        plot_clusters(clustering)
    if SHOW_HEATMAP:
        plot_representatives(result, feature_names)
    if plt.get_fignums():
        plt.show()


if __name__ == "__main__":
    main()
