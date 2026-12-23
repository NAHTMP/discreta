import csv
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

from backend import main
from backend.data_transfer.db_importation import import_data_as_dictionary as load


class IngestionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.csv = root / "sample.csv"
        self.db = root / "sample #1.db"
        self.header = ["a", "name", "b", "rank"]
        self.rows = [(0, "z", 1, 1), (1, "b", 0, 2), (0, "a", 0, 1)]
        self.write(self.rows)

    def write(self, rows):
        with self.csv.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(self.header)
            writer.writerows(rows)
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute('DROP TABLE IF EXISTS "my""table"')
            conn.execute('CREATE TABLE "my""table" (a, name, b, rank)')
            conn.executemany('INSERT INTO "my""table" VALUES (?, ?, ?, ?)', rows)

    def read(self, fmt, **options):
        config = dict(input_format=fmt, id_column="name", feature_columns=["b", "a"])
        if fmt == "csv":
            config.update(path=self.csv)
        else:
            config.update(path=self.db, table='my"table')
        return load(**(config | options))

    def test_csv_order_and_limit(self):
        self.assertEqual(list(self.read("csv", limit=2).items()), [("z", [1, 0]), ("b", [0, 1])])

    def test_sqlite_order_ties_and_limit(self):
        self.assertEqual(list(self.read("sqlite")), ["a", "b", "z"])
        ordered = self.read("sqlite", order_by="rank", limit=2)
        self.assertEqual(list(ordered.items()), [("a", [0, 0]), ("z", [1, 0])])

    def test_equivalent_formats(self):
        self.assertEqual(self.read("csv"), self.read("sqlite"))

    def test_invalid_rows(self):
        for row in [(1, "z", 0, 3), (1, " ", 0, 3), (1, None, 0, 3),
                    (None, "x", 1, 3), (2, "x", 1, 3), (0, "x", "true", 3),
                    (0, "x", 1.0, 3)]:
            self.write([self.rows[0], row])
            for fmt in ("csv", "sqlite"):
                with self.subTest(fmt=fmt, row=row), self.assertRaises(ValueError):
                    self.read(fmt)

    def test_csv_structure(self):
        for contents in ("", "id,a\n", "id,a,a\nx,0,1", "id,\nx,1",
                         "id,a,b\nx,0", "id,a\nx,0,1", "id,a\nx,"):
            self.csv.write_text(contents, encoding="utf-8")
            with self.subTest(contents=contents), self.assertRaises(ValueError):
                load(input_format="csv", path=self.csv)

    def test_csv_text_identifiers(self):
        self.csv.write_text('id,a\n001,1\n"x,y",0\n', encoding="utf-8")
        self.assertEqual(load(input_format="csv", path=self.csv), {"001": [1], "x,y": [0]})

    def test_invalid_selection_and_limits(self):
        for fmt in ("csv", "sqlite"):
            for options in (dict(id_column="missing"), dict(feature_columns=["missing"]),
                            dict(feature_columns=["a", "a"]), dict(feature_columns=["name"]),
                            dict(feature_columns=[]), dict(feature_columns="a"),
                            dict(limit=0), dict(limit=-1), dict(limit=True)):
                with self.subTest(fmt=fmt, options=options), self.assertRaises(ValueError):
                    self.read(fmt, **options)

    def test_sqlite_invalid_names(self):
        for options in (dict(table=None), dict(table="absent"), dict(table='t"; DROP TABLE t; --'),
                        dict(order_by="absent"), dict(order_by="rank DESC")):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.read("sqlite", **options)
        self.assertEqual(len(self.read("sqlite")), 3)

    def test_missing_files(self):
        for fmt in ("csv", "sqlite"):
            path = self.db.parent / "missing"
            with self.assertRaises(FileNotFoundError):
                self.read(fmt, path=path)
            self.assertFalse(path.exists())

    def test_empty_sqlite(self):
        self.write([])
        with self.assertRaises(ValueError):
            self.read("sqlite")

    def test_unknown_format(self):
        with self.assertRaises(ValueError):
            load(input_format="other", path=self.csv)

    def test_default_example_without_database(self):
        graph = Mock()
        with patch("sqlite3.connect", side_effect=AssertionError("Unexpected SQLite access")), \
                patch.dict("sys.modules", {"backend.visualization.graph": graph}), \
                redirect_stdout(StringIO()) as output:
            main.main()
        graph.plot_clusters.assert_called_once()
        self.assertIn("Loaded 15 observations", output.getvalue())
        self.assertIn("Hamming objective: 6", output.getvalue())

