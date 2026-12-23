import csv
from contextlib import closing
from itertools import islice
from pathlib import Path

from .db_connection import get_connection


def _columns(header, id_column, feature_columns):
    if not header or any(not name.strip() for name in header):
        raise ValueError("Expected a header with nonblank column names.")
    if len(set(header)) != len(header):
        raise ValueError("Duplicate column names.")
    identifier = header[0] if id_column is None else id_column
    if identifier not in header:
        raise ValueError(f"Unknown identifier column: {identifier!r}.")
    if feature_columns is None:
        feature_columns = [name for name in header if name != identifier]
    if not isinstance(feature_columns, (list, tuple)) or not feature_columns:
        raise ValueError("Select at least one feature column in a list or tuple.")
    for name in feature_columns:
        if name not in header or name == identifier:
            raise ValueError(f"Invalid feature column: {name!r}.")
    if len(set(feature_columns)) != len(feature_columns):
        raise ValueError("Duplicate feature columns.")
    return [identifier, *feature_columns]


def _read(rows, header, selected, *, csv_input):
    indices = [header.index(name) for name in selected]
    data = {}
    for number, row in enumerate(rows, 1):
        if len(row) != len(header):
            raise ValueError(f"Observation {number}: expected {len(header)} fields, got {len(row)}.")
        key = row[indices[0]]
        if type(key) is not int and (type(key) is not str or not key.strip()):
            raise ValueError(f"Observation {number}: expected a nonblank string or integer identifier.")
        if key in data:
            raise ValueError(f"Duplicate observation identifier: {key!r}.")
        vector = []
        for name, index in zip(selected[1:], indices[1:]):
            value = row[index]
            if csv_input and value in ("0", "1"):
                value = int(value)
            if type(value) is not int or value not in (0, 1):
                raise ValueError(f"Observation {number}, column {name!r}: expected 0 or 1.")
            vector.append(value)
        data[key] = vector
    if not data:
        raise ValueError("Dataset contains no observations.")
    return data


def _quote(name):
    """Quote a schema-checked SQLite identifier, including embedded quotes."""
    return '"' + name.replace('"', '""') + '"'


def import_data_as_dictionary(limit=None, *, input_format="sqlite", path=None,
                              id_column=None, feature_columns=None, table=None, order_by=None,
                              return_feature_names=False):
    """Optionally return (data, ordered feature names) for heatmap labels."""
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit must be a positive integer or None.")
    if input_format not in ("csv", "sqlite"):
        raise ValueError("input_format must be 'csv' or 'sqlite'.")
    if input_format == "csv":
        if path is None:
            raise ValueError("CSV input requires a path.")
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.reader(stream, strict=True)
            header = next(rows, [])
            selected = _columns(header, id_column, feature_columns)
            data = _read(islice(rows, limit), header, selected, csv_input=True)
            return (data, selected[1:]) if return_feature_names else data

    if path is None and table is None:
        table = "cannabaceae_characteristics"
    if not isinstance(table, str) or not table.strip():
        raise ValueError("SQLite input requires a table name.")
    if path is not None and not Path(path).is_file():
        raise FileNotFoundError(path)
    with closing(get_connection(path)) as conn:
        exists = conn.execute(
            "SELECT 1 FROM main.sqlite_schema WHERE type = 'table' AND name = ?", (table,)
        ).fetchone()
        if not exists:
            raise ValueError(f"Unknown SQLite table: {table!r}.")
        source = "main." + _quote(table)
        header = [col[0] for col in conn.execute(f"SELECT * FROM {source} LIMIT 0").description]
        selected = _columns(header, id_column, feature_columns)
        if order_by is not None and order_by not in header:
            raise ValueError(f"Unknown ordering column: {order_by!r}.")
        ordering = _quote(selected[0]) + " COLLATE BINARY"
        if order_by is not None:
            ordering = _quote(order_by) + ", " + ordering
        elif path is None:
            # Preserve the insertion sequence of the original local example.
            ordering = "rowid"
        fields = ", ".join(map(_quote, selected))
        query = f"SELECT {fields} FROM {source} ORDER BY {ordering}"
        params = ()
        if limit is not None:
            query += " LIMIT ?"
            params = (limit,)
        data = _read(conn.execute(query, params), selected, selected, csv_input=False)
        return (data, selected[1:]) if return_feature_names else data
