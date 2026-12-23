import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from sklearn.decomposition import PCA

from backend.k_modes.clustering import Clustering
from backend.visualization.graph import plot_clusters, plot_representatives


class PlotTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_projection(self):
        rows = [(0, 0, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 0, 1)]
        model = Clustering(dict(enumerate(rows)), 2)
        result = model.run()
        pca = PCA(n_components=2, svd_solver="full")
        with patch("sklearn.decomposition.PCA", return_value=pca), \
                patch.object(pca, "fit", wraps=pca.fit) as fitted:
            figure = plot_clusters(model)
            fitted.assert_called_once_with(rows)
        figure.canvas.draw()
        ax = figure.axes[0]
        self.assertIn("%", ax.get_xlabel())
        self.assertIn("%", ax.get_ylabel())
        for j, xy in enumerate(pca.transform(result.representatives)):
            star = ax.collections[j + 1]
            self.assertGreater(star.get_sizes()[0], ax.collections[0].get_sizes()[0])
            for actual, expected in zip(star.get_offsets()[0], xy):
                self.assertAlmostEqual(actual, expected)
        for i, j in result.assignments.items():
            self.assertEqual(list(ax.collections[0].get_facecolors()[i]),
                             list(ax.collections[j + 1].get_facecolors()[0]))

    def test_degenerate_inputs(self):
        for rows in ([[1, 0]], [[0], [1]], [[0, 1], [0, 1]]):
            model = Clustering(dict(enumerate(rows)), 1)
            model.run()
            with self.assertWarns(UserWarning):
                self.assertIsNone(plot_clusters(model))
            self.assertFalse(plt.get_fignums())

    def test_heatmap(self):
        result = Clustering({0: [1, 0], 1: [1, 0]}, 2).run()
        figure = plot_representatives(result, ["second", "first"])
        figure.canvas.draw()
        ax = figure.axes[0]
        self.assertEqual(ax.images[0].get_array().shape, (2, 2))
        self.assertEqual(ax.images[0].get_array().tolist(), [[1, 0], [1, 0]])
        self.assertEqual([t.get_text() for t in ax.get_xticklabels()], ["second", "first"])
        self.assertEqual([t.get_text() for t in ax.get_yticklabels()], ["C0", "C1 (empty)"])

    def test_wide_heatmap(self):
        result = Clustering({0: [1, 0] * 128}, 1).run()
        figure = plot_representatives(result)
        figure.canvas.draw()
        ax = figure.axes[0]
        self.assertEqual(ax.images[0].get_array().shape, (1, 256))
        self.assertLessEqual(len(ax.get_xticklabels()), 30)
        self.assertEqual(ax.get_xticklabels()[0].get_text(), "F0")
