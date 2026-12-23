import io
import sqlite3
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

from backend import main
from backend.data_transfer import db_connection, db_importation


class DatabaseTests(unittest.TestCase):
    def test_read_only_connection(self):
        with patch.object(sqlite3, "connect") as connect:
            db_connection.get_connection()
        self.assertTrue(connect.call_args.args[0].endswith("unique_cannabaceae.db?mode=ro"))
        self.assertTrue(connect.call_args.kwargs["uri"])

    def read(self, rows, limit=None):
        connection = sqlite3.connect(":memory:")
        connection.execute("CREATE TABLE cannabaceae_characteristics (id, bit)")
        connection.executemany("INSERT INTO cannabaceae_characteristics VALUES (?, ?)", rows)
        with patch.object(db_importation, "get_connection", return_value=connection):
            return db_importation.import_data_as_dictionary(limit)

    def test_bad_rows(self):
        for rows in ([(None, 1)], [(" ", 0)], [("x", 0), ("x", 1)]):
            with self.assertRaises(ValueError):
                self.read(rows)

    def test_read_and_limit(self):
        self.assertEqual(self.read([("x", 1), ("y", 0)], 1), {"x": [1]})
        with self.assertRaises(ValueError):
            db_importation.import_data_as_dictionary(True)


class ApplicationTests(unittest.TestCase):
    def test_console_and_plot_handoff(self):
        graph = Mock()
        output = io.StringIO()
        data = {"a": [0, 1], "b": [1, 0], "c": [0, 0]}
        with patch.dict(sys.modules, {"backend.visualization.graph": graph}), \
                patch.object(main, "import_data_as_dictionary", return_value=data), \
                redirect_stdout(output):
            main.main()
        graph.plot_clusters.assert_called_once()
        self.assertTrue(output.getvalue().isascii())
        self.assertIn("Hamming objective: 0", output.getvalue())
