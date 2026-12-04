"""
用 pymilvus 3.0.2 直连 Milvus 3.0.2 standalone 的向量库封装。

前置（对应文档 10.1）：
1) Milvus 用官方 v3.0.2 的 docker-compose.yaml 启动，gRPC 端口 19530；
2) 账号用默认的 root / Milvus，代码里固定 token="root:Milvus"；
3) 本文件实现 AgentScope 的 VectorStoreBase，供 KnowledgeBase 与长期记忆共用。

一个知识库对应一个 collection，collection 固定 5 个字段：
    id(VARCHAR 主键) / vector(FLOAT_VECTOR) / document_id(VARCHAR) / chunk(JSON) / metadata(JSON)
chunk 存整个 Chunk 的 JSON，metadata 冗余一份用于标量过滤。
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
from typing import Any, Literal, Self

from pymilvus import DataType, MilvusClient

from agentscope.message import TextBlock
from agentscope.rag import (
    Chunk,
    DocumentSummary,
    VectorRecord,
    VectorSearchResult,
    VectorStoreBase,
)

# 默认连接本机 Docker 里的 Milvus 3.0.2；可用环境变量覆盖，账号为官方默认 root/Milvus
MILVUS_URI = os.getenv("MILVUS_URI", "http://localhost:19530")
MILVUS_TOKEN = os.getenv("MILVUS_TOKEN", "root:Milvus")


def fact_chunk(text: str, source: str = "memory") -> Chunk:
    """把一条事实包成单块 Chunk，供长期记忆直接写入向量库。"""
    return Chunk(
        content=TextBlock(type="text", text=text),
        source=source,
        chunk_index=0,
        total_chunks=1,
        metadata={"kind": "fact"},
    )


class MilvusStandaloneStore(VectorStoreBase):
    """Milvus Standalone 向量库实现（底层 pymilvus 3.0.2 MilvusClient）。

    与 MilvusLiteStore 的区别只在连接方式：这里连的是独立部署的 Milvus
    Docker 服务（http://localhost:19530），不是本地 .db 文件。
    """
    def __init__(
            self,
        uri: str = MILVUS_URI,
        token: str = MILVUS_TOKEN,
        metric_type: Literal["COSINE", "IP", "L2"] = "COSINE",
        index_type: str = "AUTOINDEX",
        batch_size: int = 256,
    ) -> None:
        self.uri = uri
        self.token = token
        self._metric_type = metric_type
        self._index_type = index_type
        self._batch_size = batch_size
        self._client: MilvusClient | None = None

    # ------------------------------------------------------------------
    # 连接与生命周期
    # ------------------------------------------------------------------
    
    def get_client(self) -> MilvusClient:
        """懒加载 MilvusClient；首次调用才真正建连接。"""
        if self._client is None:
            self._client = MilvusClient(uri=self.uri, token=self.token)
        return self._client

    async def __aenter__(self) -> Self:
        # list_collections 是最轻的探活调用：连不上会立刻抛错，避免后续误判
        await asyncio.to_thread(self.get_client().list_collections)
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.close()

    async def close(self) -> None:
        if self._client is not None:
            await asyncio.to_thread(self._client.close)
            self._client = None

    # ------------------------------------------------------------------
    # collection 管理
    # ------------------------------------------------------------------

    async def create_collection(self, name: str, dimensions: int) -> None:
        """建 collection；已存在则只做 load（load 是幂等的）。"""
        client = self.get_client()

        def _create() -> None:
            if client.has_collection(collection_name=name):
                client.load_collection(collection_name=name)
                return 
            
            # 如果不存在，则由下面代码来建
            schema = client.create_schema(
                auto_id=False,
                enable_dynamic_field=False,
            )
            schema.add_field(
                field_name="id",
                datatype=DataType.VARCHAR,
                is_primary=True,
                max_length=64,
            )
            schema.add_field(
                field_name="vector",
                datatype=DataType.FLOAT_VECTOR,
                dim=dimensions,
            )
            schema.add_field(
                field_name="document_id",
                datatype=DataType.VARCHAR,
                max_length=512,
            )
            schema.add_field(field_name="chunk", datatype=DataType.JSON)
            schema.add_field(field_name="metadata", datatype=DataType.JSON)

            index_params = client.prepare_index_params()
            index_params.add_index(
                field_name="vector",
                index_type=self._index_type,
                metric_type=self._metric_type,
            )
            client.create_collection(
                collection_name=name,
                schema=schema,
                index_params=index_params,
            )
            client.load_collection(collection_name=name)

        await asyncio.to_thread(_create)

    async def reset_collection(self, name: str, dimensions: int) -> None:
        """删掉同名旧 collection 再重建，保证示例可重复运行。"""
        client = self.get_client()

        def _drop() -> None:
            if client.has_collection(collection_name=name):
                client.drop_collection(collection_name=name)

        await asyncio.to_thread(_drop)      # 异步代码里调用同步库的标准做法
        await self.create_collection(name, dimensions)

    async def delete_collection(self, name: str) -> None:
        await asyncio.to_thread(
            self.get_client().drop_collection,
            collection_name=name,
        )

    async def has_collection(self, name: str) -> bool:
        return await asyncio.to_thread(
            self.get_client().has_collection,
            collection_name=name,
        )

    # ------------------------------------------------------------------
    # 写入与删除
    # ------------------------------------------------------------------

    async def insert(
        self,
        collection: str,
        records: list[VectorRecord],
    ) -> None:
        """批量 upsert；主键由 (document_id, chunk_index) 决定，重复写入幂等。"""
        if not records:
            return

        client = self.get_client()
        await asyncio.to_thread(client.load_collection, collection_name=collection)

        for start in range(0, len(records), self._batch_size):
            batch = records[start : start + self._batch_size]
            rows = [
                {
                    "id": self._record_id(record),
                    "vector": record.vector,
                    "document_id": record.document_id,
                    "chunk": record.chunk.model_dump(mode="json"),
                    "metadata": record.chunk.metadata,
                }
                for record in batch
            ]
            await asyncio.to_thread(
                client.upsert,
                collection_name=collection,
                data=rows,
            )

    @staticmethod
    def _record_id(record: VectorRecord) -> str:
        """(document_id, chunk_index) 的稳定哈希，正好 64 位，做主键。"""
        raw = f"{record.document_id}\0{record.chunk.chunk_index}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    async def delete(
        self,
        collection: str,
        document_id: str,
        metadata_filter: dict[str, Any] | None = None,
    ) -> None:
        clauses = [
            f"document_id == {json.dumps(document_id, ensure_ascii=False)}",
            *self._metadata_clauses(metadata_filter),
        ]
        await asyncio.to_thread(
            self.get_client().delete,
            collection_name=collection,
            filter=" and ".join(clauses),
        )

    # ------------------------------------------------------------------
    # 检索
    # ------------------------------------------------------------------

    async def search(
        self,
        collection: str,
        query_vector: list[float],
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[VectorSearchResult]:
        """向量检索；consistency_level="Strong" 让刚 upsert 的数据立即可见。"""
        client = self.get_client()
        await asyncio.to_thread(client.load_collection, collection_name=collection)

        response = await asyncio.to_thread(
            client.search,
            collection_name=collection,
            data=[query_vector],
            anns_field="vector",
            limit=top_k,
            filter=self._metadata_expr(metadata_filter),
            output_fields=["document_id", "chunk"],
            search_params={"metric_type": self._metric_type},
            consistency_level="Strong",
        )

        hits = response[0] if response else []
        return [
            VectorSearchResult(
                score=self._hit_score(hit),
                document_id=hit["entity"]["document_id"],
                chunk=Chunk.model_validate(hit["entity"]["chunk"]),
            )
            for hit in hits
        ]

    def _hit_score(self, hit: dict[str, Any]) -> float:
        """Milvus 的 COSINE/IP 是越大越相似；L2 是距离，取负后统一成大者为优。"""
        raw = float(hit.get("distance", hit.get("score", 0.0)))
        return -raw if self._metric_type == "L2" else raw

    # ------------------------------------------------------------------
    # 文档与分块列表
    # ------------------------------------------------------------------

    async def list_documents(
        self,
        collection: str,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[DocumentSummary]:
        """分批扫全量后按 document_id 聚合，不再用单次带 limit 的 query。

        与官方 MilvusLiteStore 一致：优先 query_iterator 按 batch_size
        流式读取，SDK 不支持时退化为 offset 分页。集合变大后单次
        query(limit=16384) 会把文档数算少，这里从根上避免截断。
        """
        client = self.get_client()
        await asyncio.to_thread(client.load_collection, collection_name=collection)

        rows = await asyncio.to_thread(
            self._query_all_rows,
            client,
            collection,
            metadata_filter,
        )

        summaries: dict[str, DocumentSummary] = {}
        seen_ids: set[str] = set()
        for row in rows:
            record_id = row.get("id")
            if record_id in seen_ids:  # 早期非确定性主键可能留下重复行
                continue
            if record_id is not None:
                seen_ids.add(record_id)

            doc_id = row["document_id"]
            summary = summaries.get(doc_id)
            if summary is None:
                chunk_payload = row["chunk"]
                summaries[doc_id] = DocumentSummary(
                    document_id=doc_id,
                    source=chunk_payload.get("source", ""),
                    chunk_count=1,
                    metadata=dict(chunk_payload.get("metadata", {})),
                )
            else:
                summary.chunk_count += 1
        return list(summaries.values())

    def _query_all_rows(
        self,
        client: MilvusClient,
        collection: str,
        metadata_filter: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        """分批扫完整个 collection：query_iterator 优先，缺失时按 offset 翻页。"""
        output_fields = ["id", "document_id", "chunk"]
        expr = self._metadata_expr(metadata_filter)

        if hasattr(client, "query_iterator"):
            iterator = client.query_iterator(
                collection_name=collection,
                filter=expr,
                output_fields=output_fields,
                batch_size=self._batch_size,
            )
            try:
                rows: list[dict[str, Any]] = []
                while True:
                    batch = iterator.next()
                    if not batch:
                        break
                    rows.extend(batch)
                return rows
            finally:
                close = getattr(iterator, "close", None)
                if close is not None:
                    close()

        rows = []
        offset = 0
        while True:
            batch = client.query(
                collection_name=collection,
                filter=expr,
                output_fields=output_fields,
                limit=self._batch_size,
                offset=offset,
            )
            if not batch:
                break
            rows.extend(batch)
            if len(batch) < self._batch_size:
                break
            offset += self._batch_size
        return rows

    async def list_chunks(
        self,
        collection: str,
        document_id: str,
        *,
        offset: int = 0,
        limit: int = 30,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[Chunk]:
        """用 chunk_index 范围过滤取一页，不做全量拉取后再切片。

        与官方 MilvusLiteStore 一致：chunk_index 在单个文档内是稠密的
        0..N-1，所以 offset <= chunk_index < offset + limit 恰好就是目标
        页；Milvus 的 query 没有 ORDER BY，取回这一小段后在 Python 里
        按 chunk_index 排序即可，翻页代价不再随文档变大而增长。
        """
        if limit <= 0:
            return []

        client = self.get_client()
        await asyncio.to_thread(client.load_collection, collection_name=collection)

        clauses = [
            f"document_id == {json.dumps(document_id, ensure_ascii=False)}",
            f'chunk["chunk_index"] >= {offset}',
            f'chunk["chunk_index"] < {offset + limit}',
            *self._metadata_clauses(metadata_filter),
        ]
        rows = await asyncio.to_thread(
            client.query,
            collection_name=collection,
            filter=" and ".join(clauses),
            output_fields=["chunk"],
            limit=16_384,
        )

        # 16384 只是保险丝：过滤范围宽度是 limit，正常只会命中 limit 条
        by_index: dict[int, Chunk] = {}
        for row in rows:
            chunk = Chunk.model_validate(row["chunk"])
            by_index.setdefault(chunk.chunk_index, chunk)
        return [by_index[index] for index in sorted(by_index)][:limit]

    # ------------------------------------------------------------------
    # 过滤表达式
    # ------------------------------------------------------------------

    @staticmethod
    def _metadata_clauses(
        metadata_filter: dict[str, Any] | None,
    ) -> list[str]:
        """把扁平的 {key: value} 转成 Milvus JSON 字段的等值条件。"""
        if not metadata_filter:
            return []

        clauses: list[str] = []
        for key, value in metadata_filter.items():
            if value is None:
                raise ValueError(
                    "Milvus 的 JSON 字段无法区分 null 与缺失，"
                    "metadata_filter 不允许 None 值",
                )
            clauses.append(
                f"metadata[{json.dumps(key, ensure_ascii=False)}] == "
                f"{json.dumps(value, ensure_ascii=False)}",
            )
        return clauses

    def _metadata_expr(self, metadata_filter: dict[str, Any] | None) -> str:
        return " and ".join(self._metadata_clauses(metadata_filter))


if __name__ == "__main__":
    # 冒烟测试：python milvus_standalone.py 能打印 collection 列表即连通成功
    async def _smoke() -> None:
        async with MilvusStandaloneStore() as store:
            print(f"已连接 Milvus：{store.uri}（默认账号 root/Milvus）")
            print("现有 collections：", await asyncio.to_thread(
                store.get_client().list_collections,
            ))

    asyncio.run(_smoke())