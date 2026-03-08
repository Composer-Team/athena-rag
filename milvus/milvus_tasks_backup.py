"""Milvus collection/index helpers.

All connection parameters are passed via the ``MilvusInterface`` constructor
so the class is config-agnostic and can be driven by any caller.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    MilvusClient,
    Connections,
    connections,
    utility,
)


class MilvusInterface:
    def __init__(self, alias = "default", host = "localhost", port = "19530", uri = "http://localhost:19530", token = "root:Milvus"):
        self.client: MilvusClient = self._make_client(uri, token)
        self.connection_param = [alias, host, port]
        self.mapping = {
            "bool": DataType.BOOL,
            "int8": DataType.INT8,
            "int16": DataType.INT16,
            "int32": DataType.INT32,
            "int64": DataType.INT64,
            "float": DataType.FLOAT,
            "double": DataType.DOUBLE,
            "varchar": DataType.VARCHAR,
            "json": DataType.JSON,
            "float_vector": DataType.FLOAT_VECTOR,
            "binary_vector": DataType.BINARY_VECTOR,
        }

    def _ensure_connection(self) -> None:
        """Connect via pymilvus."""

        kwargs: Dict[str, Any] = {"alias": self.connection_param[0], "host": self.connection_param[1], "port": self.connection_param[2]}
        if Connections.has_connection(self.connection_param[0]):
            return

        Connections.connect(**kwargs)  # alias="default", host="localhost", port="19530"

    def _make_client(self, uri: str, token: str) -> MilvusClient:
        """Create a MilvusClient using the provided URI/token."""
        return MilvusClient(uri=uri, token=token)


    def _datatype(self, type_name: str) -> DataType:
        """Map string type names to pymilvus DataType enums."""
        try:
            return self.mapping[type_name]
        except KeyError as exc:
            raise ValueError(f"Unsupported datatype: {type_name}") from exc

    def _build_field(self, field_def: Dict[str, Any], is_primary: bool = False) -> FieldSchema:
        """Construct FieldSchema objects from config dictionaries."""
        try:
            field_type = field_def["type"]
        except KeyError:
            raise ValueError("Milvus field definition missing 'type'")

        try:
            name = field_def["name"]
        except KeyError:
            raise ValueError("Milvus field definition missing 'name'")

        description = field_def.get("description", "")
        params = field_def.get("params", {})
        auto_id = bool(field_def.get("auto_id", False)) if is_primary else False

        if field_type in {"float_vector", "binary_vector"}:
            dim = field_def.get("dim") or params.get("dim")
            if not dim:
                raise ValueError(f"Field '{name}' requires a 'dim' value")
            dtype = self._datatype(field_type)
            return FieldSchema(
                name=name,
                dtype=dtype,
                dim=int(dim),
                description=description,
                is_primary=is_primary,
            )

        if field_type == "varchar":
            max_length = field_def.get("max_length") or params.get("max_length")
            if not max_length:
                raise ValueError(f"Field '{name}' requires 'max_length'")
            return FieldSchema(
                name=name,
                dtype=DataType.VARCHAR,
                max_length=int(max_length),
                description=description,
                is_primary=is_primary,
                auto_id=auto_id,
            )

        dtype = self._datatype(field_type)
        return FieldSchema(
            name=name,
            dtype=dtype,
            description=description,
            is_primary=is_primary,
            auto_id=auto_id,
        )


    def create_collection(
        self,
        collection_name: str,
        primary_field: Dict[str, Any],
        vector_field: Dict[str, Any],
        description: str = "",
        extra_fields: Optional[Sequence[Dict[str, Any]]] = None,
        enable_dynamic_field: bool = False,
        shards_num: Optional[int] = None,
        consistency_level: Optional[str] = None,
        properties: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Create a Milvus collection using explicit schema details."""

        schema = CollectionSchema(
            fields=[
                self._build_field(primary_field, is_primary=True),
                self._build_field(vector_field),
                *[self._build_field(field_def) for field_def in extra_fields or []],
            ],
            description=description,
            enable_dynamic_field=enable_dynamic_field,
        )

        kwargs: Dict[str, Any] = {"collection_name": collection_name, "schema": schema}
        if shards_num is not None:
            kwargs["shards_num"] = shards_num
        if consistency_level is not None:
            kwargs["consistency_level"] = consistency_level
        if properties is not None:
            kwargs["properties"] = properties

        self.client.create_collection(**kwargs)


    def drop_collection(self, collection_name: str) -> None:
        """Drop a Milvus collection helper."""
        if self.client.has_collection(collection_name=collection_name):
            self.client.drop_collection(collection_name=collection_name)
            print(f"Dropped Collection: {collection_name}")

    def create_index(
        self,
        collection_name: str,
        field_name: str,
        index_type: str,
        metric_type: str,
        index_name: str,
        params: Dict[str, Any],
    ) -> None:
        """Build a Milvus index for a collection field."""

        index_params = self.client.prepare_index_params()
        index_params.add_index(
            field_name=field_name,
            metric_type=metric_type,
            index_type=index_type,
            index_name=index_name,
            params=params or {},
        )
        self.client.create_index(collection_name=collection_name, index_params=index_params)

    def drop_index(self, collection_name: str, index_name: str) -> None:
        """Drop a Milvus index helper."""
        if self.client.has_collection(collection_name=collection_name):
            self._ensure_connection()
            collection = Collection(collection_name)
            collection.drop_index(index_name=index_name)


    def load_collection(self, collection_name: str) -> None:
        """Load a collection into memory."""
        self.client.load_collection(collection_name=collection_name)


    def release_collection(self, collection_name: str) -> None:
        """Release the collection from memory."""
        self.client.release_collection(collection_name=collection_name)


    def wait_for_index_build(self, collection_name: str) -> None:
        """Block until Milvus reports the index is ready."""
        self._ensure_connection()
        utility.wait_for_index_building_complete(collection_name)

    def check_index_progress(self, collection_name: str) -> str:
        """
        Check index build progress for a given collection and return a status string.

        Returns:
            "index fully done"  -> indexed_rows == total_rows
            "searchable"        -> state == 'Finished' (but not fully done)
            "building"          -> otherwise
        """
        self._ensure_connection()
        progress = utility.index_building_progress(collection_name)
        state = utility.index_state(collection_name).state_name

        total_rows = progress.get("total_rows", 0)
        indexed_rows = progress.get("indexed_rows", 0)

        if indexed_rows == total_rows and total_rows > 0:
            return "index fully done"
        elif state == "Finished":
            return "searchable"
        else:
            return "building"

    def bulk_insert_data(self,
        collection_name: str,
        fields: list[str],
    ) -> None:
        """Insert data into Milvus using the bulk loader
        # IMPORTANT: files in the fields need to have the SAME name as the fields in the collection. 
        # The order should also be the SAME
        """
        self._ensure_connection()
        utility.do_bulk_insert(
            collection_name=collection_name,
            files=fields
        )

    def insert_rows(self,
                      collection_name: str,
                      data: List[Dict[str: Any]]):
        """data is a list of dictionary with fields as keys.
        EXAMPLE: data=[
            {"id": 0, "vector": [0.3580376395471989, -0.6023495712049978, 
            0.18414012509913835, -0.26286205330961354, 0.9029438446296592], "color": "pink"}
        ]
        """
        self.client.insert(
            collection_name=collection_name,
            data=data
        )
        
    def search(
        self,
        collection_name: str,
        anns_field_name: str,
        emb_in: Sequence[Sequence[float]],
        limit: int,
        search_params: Dict[str, Any],
        output_fields: List[str]
    ) -> Any:
        """Perform TopK search"""
        return self.client.search(
            collection_name=collection_name,
            anns_field=anns_field_name,
            data=emb_in,
            limit=limit,
            search_params=search_params,
            output_fields=output_fields
        )


__all__ = [
    MilvusInterface
]
