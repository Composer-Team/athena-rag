"""PostgreSQL helpers in a simple class mirroring the Milvus helper style."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import psycopg2
import numpy as np


class PostgresInterface:
    def __init__(self, dbname: str = "postgres", user: str = "postgres", password: Optional[str] = None, host: str = "localhost", port: int = 5432):
        self.conn = psycopg2.connect(
            dbname=dbname,
            user=user,
            password=password,
            host=host,
            port=port,
        )
        self.conn.autocommit = True    

    def _apply_session_settings(self, settings: Dict[str, Any]) -> None:
        cursor = self.conn.cursor()
        for key, value in settings.items():
            cursor.execute(f"SET {key} TO %s", (value,))

    def _column_sql(self, column: Dict[str, Any]) -> str:
        if column.get("raw"):
            return column["raw"]
        name = column.get("name")
        column_type = column.get("type")
        if column_type in {"vector", "halfvec"}:
            dim = column.get("dim")
            type_sql = f"{column_type}({dim})" if dim else column_type
        else:
            type_sql = column_type
        parts = [name, type_sql]
        if column.get("primary_key"):
            parts.append("PRIMARY KEY")
        if column.get("not_null"):
            parts.append("NOT NULL")
        if column.get("unique"):
            parts.append("UNIQUE")
        if column.get("default") is not None:
            parts.append(f"DEFAULT {column['default']}")
        parts.extend(column.get("extras", []))
        return " ".join(parts)

    def create_collection(
          self,
          collection_name: str,
          primary_field: Dict[str, str],
          vector_field: Dict[str, str],
          extra_fields: Optional[Sequence[Dict[str, str]]] = None,
          extensions: Optional[List[str]] = None,
          session_settings: Optional[Dict[str, Any]] = None,
      ) -> None:
        cur = self.conn.cursor()


        primary_col = f"{primary_field['name']} {primary_field['type']}"
        vec_col = f"{vector_field['name']} {vector_field['type']}"
        extra_cols = ""
        if extra_fields:
            extra_cols = ", " + ", ".join([f"{field['name']} {field['type']}" for field in extra_fields])
        cur.execute(f"CREATE TABLE IF NOT EXISTS {collection_name} ({primary_col} PRIMARY KEY, {vec_col}{extra_cols})")
        cur.close()

    def drop_table(self, table_name: str) -> None:
        cur = self.conn.cursor()
        cur.execute(f"DROP TABLE IF EXISTS {table_name}")
        cur.close()

    def create_index(
        self, 
        collection_name: str,
        field_name: str,
        index_type: str,
        metric_type: str,
        index_name: str,
        params: Dict[str, Any],
    ) -> None:
        with_clause = ""
        if index_type == 'hnsw':
            with_clause = f"WITH (m = {params['m']}, ef_construction = {params['ef_c']})"
        cur = self.conn.cursor()
        cur.execute(f"""
            CREATE INDEX {index_name}
            ON {collection_name}
            USING hnsw ({field_name} {metric_type})
            {with_clause};
        """)
        cur.close()

    def drop_index(self, index_name: str) -> None:
        cur = self.conn.cursor()
        cur.execute(f"DROP INDEX IF EXISTS {index_name}")
        cur.close()

    def insert_rows(
            self, 
            collection_name: str, 
            data: Dict[str, List]
        ) -> None:

        cur = self.conn.cursor()
        columns = list(data.keys())
        values_lists = [data[col] for col in columns]
        rows = zip(*values_lists)
        columns_str = ", ".join(columns)
        args_str = ",".join(
            cur.mogrify("(" + ",".join(["%s"] * len(columns)) + ")", row).decode("utf-8")
                for row in rows
        )
        cur.execute(f"INSERT INTO {collection_name} ({columns_str}) VALUES {args_str}")
        cur.close()

    def search(self, 
               table_name: str, 
               vector_column: str, 
               query_vector: Sequence[float], 
               output_columns: List[str], limit: int = 5, 
               session_settings: Optional[Dict[str, Any]] = None, 
               order_expression: Optional[str] = None
               ) -> List[Any]:
        """Make sure the id is the first returned column"""
        cur = self.conn.cursor()
        if session_settings:
            self._apply_session_settings(session_settings)
        order_expr = order_expression or f"{vector_column} <-> %s"
        cur.execute(
            f"SELECT {', '.join(output_columns)} FROM {table_name} ORDER BY {order_expr} LIMIT {limit}",
            (self._format_vector(query_vector),),
        )
        results = cur.fetchall()
        ids = np.array([row[0] for row in results])
        cur.close()
        return ids, results

    def _format_vector(self, values: Sequence[float]) -> str:
        formatted = ",".join(f"{float(val):.8f}" for val in values)
        return f"[{formatted}]"


__all__ = [
    "PostgresInterface",
]
