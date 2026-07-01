from langchain.retrievers import ParentDocumentRetriever
from qanything_kernel.core.retriever.vectorstore import VectorStoreMilvusClient
from qanything_kernel.core.retriever.elasticsearchstore import StoreElasticSearchClient
from qanything_kernel.connector.database.mysql.mysql_client import KnowledgeBaseManager
from qanything_kernel.core.retriever.docstrore import MysqlStore
from qanything_kernel.configs.model_config import DEFAULT_CHILD_CHUNK_SIZE, DEFAULT_PARENT_CHUNK_SIZE, SEPARATORS
from qanything_kernel.utils.custom_log import debug_logger, insert_logger
from langchain.text_splitter import RecursiveCharacterTextSplitter
from qanything_kernel.utils.general_utils import num_tokens_embed, get_time_async
import copy
from typing import List, Optional, Tuple, Dict
from langchain_core.documents import Document
from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
)
from langchain_community.vectorstores.milvus import Milvus
from langchain_elasticsearch import ElasticsearchStore
import time
import traceback

"""
扩展LangChain的ParentDocumentRetriever（child chunk 检索，parent chunk 返回）

如果直接用大段文本做向量检索，语义不够精细；如果直接返回小 chunk，给 LLM 的上下文又可能太碎。所以这里分两层：
- parent document：较大的文本块，适合给 LLM 阅读
- child document：较小的文本块，适合做向量检索

插入时aadd_documents：
原始文档
  -> 切成 parent docs
  -> parent docs 再切成 child docs
  -> child docs 存入 Milvus / ES 做检索
  -> parent docs 存入 MySQL
  
查询时_aget_relevant_documents：
用户问题
  -> 在 Milvus 中搜 child docs
  -> 从 child docs metadata 里拿到 parent doc_id
  -> 去 MySQL 取完整 parent docs
  -> 返回 parent docs 给后续 rerank / LLM
"""
class SelfParentRetriever(ParentDocumentRetriever):
    def set_search_kwargs(self, search_type, **kwargs):
        self.search_type = search_type
        self.search_kwargs = kwargs
        debug_logger.info(f"Set search kwargs: {self.search_kwargs}")

    """
    Parent-Child检索流程
    """
    async def _aget_relevant_documents(
            self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> List[Document]:
        """Asynchronously get documents relevant to a query.
        Args:
            query: String to find relevant documents for
            run_manager: The callbacks handler to use
        Returns:
            List of relevant documents
        """
        debug_logger.info(f"Search: query: {query}, {self.search_type} with {self.search_kwargs}")
        # self.vectorstore.col.load()

        # 从Milvus中根据query查询出相关的child chunks Documents存放再sub_docs中
        scores = []
        if self.search_type == "mmr": # 走“多样性查询”模式：既相关，又尽量不要彼此太重复，缺点：最靠前结果不一定是“最像”的那几个，有时会混入相关但不够核心的内容
            sub_docs = await self.vectorstore.amax_marginal_relevance_search(
                query, **self.search_kwargs
            )
        else:# 走“相似度检索”模式：找“最像 query”的内容。它会按相似度分数从高到低返回。缺点：结果容易扎堆，可能 5 条里有 3 条几乎一个意思
            res = await self.vectorstore.asimilarity_search_with_score(
                query, **self.search_kwargs
            )
            scores = [score for _, score in res] # 每个child chunks相似度分数
            sub_docs = [doc for doc, _ in res]

        # We do this to maintain the order of the ids that are returned
        # 将返回来的child chunks id去重，因为多个child chunk可能对应一个parent chunks id
        ids = []
        for d in sub_docs:
            if self.id_key in d.metadata and d.metadata[self.id_key] not in ids:
                ids.append(d.metadata[self.id_key])
        # 从mysql中根据id找到对应的parent chunks
        docs = await self.docstore.amget(ids)
        # 返回的parent chunks Documents添加一个字段，将可信度分数填写进去
        if scores:
            for i, doc in enumerate(docs):
                if doc is not None:
                    doc.metadata['score'] = scores[i]
        res = [d for d in docs if d is not None] # 返回parent chunks结果
        sub_docs_lengths = [len(d.page_content) for d in sub_docs]
        res_lengths = [len(d.page_content) for d in res]
        debug_logger.info(
            f"Got child docs: {len(sub_docs)}, {sub_docs_lengths} and Parent docs: {len(res)}, {res_lengths}")
        return res

    async def aadd_documents(
            self,
            documents: List[Document],
            ids: Optional[List[str]] = None,
            add_to_docstore: bool = True,
            parent_chunk_size: Optional[int] = None,
            es_store: Optional[ElasticsearchStore] = None,
            single_parent: bool = False,
    ) -> Tuple[int, Dict]:
        # insert_logger.info(f"Inserting {len(documents)} complete documents, single_parent: {single_parent}")
        split_start = time.perf_counter()

        """
        将Doument列表切分成parent chunks(parent chunks还是Document对象)，每个parent chunk对应一个doc_id;
        """
        if self.parent_splitter is not None and not single_parent:
            # documents = self.parent_splitter.split_documents(documents)
            split_documents = []
            need_split_docs = [] # 待切分的文档块
            for doc in documents:# 遍历Document列表中的每块文档
                # 如果该块文档有表格，或者该块文档的token数小于等于parent_chunk_size，则不需要再切分，直接加入split_documents列表中
                if doc.metadata['has_table'] or num_tokens_embed(doc.page_content) <= parent_chunk_size:
                    if need_split_docs:
                        split_documents.extend(self.parent_splitter.split_documents(need_split_docs))# 将待切分的文档块切分成parent chunks，每个parent chunks还是作为Document对象加入split_documents列表中
                        need_split_docs = []
                    split_documents.append(doc)
                else: # 如果该块文档没有表格，且token数大于parent_chunk_size，则需要再切分，暂且先加入need_split_docs列表中
                    need_split_docs.append(doc)
            if need_split_docs:
                split_documents.extend(self.parent_splitter.split_documents(need_split_docs))
            documents = split_documents # 将Document列表更新为切分后的parent chunks列表
        insert_logger.info(f"Inserting {len(documents)} parent documents")
        if ids is None:
            file_id = documents[0].metadata['file_id']
            doc_ids = [file_id + '_' + str(i) for i, _ in enumerate(documents)] # 每块parent chunk的doc_id由file_id和索引组成，保证唯一性
            if not add_to_docstore:
                raise ValueError(
                    "If ids are not passed in, `add_to_docstore` MUST be True"
                )
        else:
            if len(documents) != len(ids):
                raise ValueError(
                    "Got uneven list of documents and ids. "
                    "If `ids` is provided, should be same length as `documents`."
                )
            doc_ids = ids


        """
        将每块parent chunk切分成child chunks，每个child chunks还是作为Document对象加入docs列表中，属于同一个parent chunk的child chunks的metadata[self.id_key]都是相同的，指向同一个parent chunk的doc_id
        """
        docs = []
        full_docs = []
        for i, doc in enumerate(documents):
            _id = doc_ids[i]
            sub_docs = self.child_splitter.split_documents([doc])# 将每块parent chunk切分成child chunks，每个child chunks还是作为Document对象加入sub_docs列表中
            if self.child_metadata_fields is not None:
                for _doc in sub_docs:
                    _doc.metadata = {
                        k: _doc.metadata[k] for k in self.child_metadata_fields
                    }
            for _doc in sub_docs:
                _doc.metadata[self.id_key] = _id
                _doc.page_content = f"[headers]({_doc.metadata['headers']})\n" + _doc.page_content  # 存入page_content，向量检索时会带上headers
            docs.extend(sub_docs) # 将每块parent chunk切分成的所有child chunks加入docs列表中，属于同一个parent chunk的child chunks的metadata[self.id_key]都是相同的，指向同一个parent chunk的doc_id
            doc.page_content = f"[headers]({doc.metadata['headers']})\n" + doc.page_content  # 存入page_content，等检索后rerank时会带上headers信息
            full_docs.append((_id, doc))# 将每块parent chunk的doc_id和对应的Document对象作为元组加入full_docs列表中，方便后续存入docstore（MySQL）中
        insert_logger.info(f"Inserting {len(docs)} child documents, metadata: {docs[0].metadata}, page_content: {docs[0].page_content[:100]}...")
        time_record = {"split_time": round(time.perf_counter() - split_start, 2)}

        embed_docs = copy.deepcopy(docs)
        # 清洗一些metadata信息，只保留检索时真正需要的字段，避免带上太多无用信息
        for idx, doc in enumerate(embed_docs):
            del doc.metadata['title_lst']
            del doc.metadata['has_table']
            del doc.metadata['images']
            del doc.metadata['file_name']
            del doc.metadata['nos_key']
            del doc.metadata['faq_dict']
            del doc.metadata['page_id']


        """
        将child chunks使用embedding向量化后存入Milvus中，将parent chunks存入MySQL中，如果es_store不为None，则将child chunks存储进es中
        """
        res = await self.vectorstore.aadd_documents(embed_docs, time_record=time_record) # 将拆分好的child chunks使用embedding向量化后存入Milvus中
        insert_logger.info(f'vectorstore insert number: {len(res)}, {res[0]}')
        if es_store is not None:
            try:
                es_start = time.perf_counter()
                # docs的doc_id是file_id + '_' + i
                docs_ids = [doc.metadata['file_id'] + '_' + str(i) for i, doc in enumerate(embed_docs)]
                es_res = await es_store.aadd_documents(embed_docs, ids=docs_ids)# 将child chunks存储进es中
                time_record['es_insert_time'] = round(time.perf_counter() - es_start, 2)
                insert_logger.info(f'es_store insert number: {len(es_res)}, {es_res[0]}')
            except Exception as e:
                insert_logger.error(f"Error in aadd_documents on es_store: {traceback.format_exc()}")

        if add_to_docstore:
            await self.docstore.amset(full_docs) # 将parent chunks存入mysql中
        return len(res), time_record

"""
把Milvus、MySQL、ES 和文本切分器组装成项目可用的检索服务
"""
class ParentRetriever:
    def __init__(self, vectorstore_client: VectorStoreMilvusClient, mysql_client: KnowledgeBaseManager, es_client: StoreElasticSearchClient):
        self.mysql_client = mysql_client
        self.vectorstore_client = vectorstore_client
        # This text splitter is used to create the parent documents
        init_parent_splitter = RecursiveCharacterTextSplitter(
            separators=SEPARATORS,
            chunk_size=DEFAULT_PARENT_CHUNK_SIZE,
            chunk_overlap=0,
            length_function=num_tokens_embed)
        # # This text splitter is used to create the child documents
        # # It should create documents smaller than the parent
        init_child_splitter = RecursiveCharacterTextSplitter(
            separators=SEPARATORS,
            chunk_size=DEFAULT_CHILD_CHUNK_SIZE,
            chunk_overlap=int(DEFAULT_CHILD_CHUNK_SIZE / 4),
            length_function=num_tokens_embed)
        self.retriever = SelfParentRetriever(
            vectorstore=vectorstore_client.local_vectorstore,
            docstore=MysqlStore(mysql_client),
            child_splitter=init_child_splitter,
            parent_splitter=init_parent_splitter,
        )
        self.backup_vectorstore: Optional[Milvus] = None
        self.es_store = es_client.es_store
        self.parent_chunk_size = DEFAULT_PARENT_CHUNK_SIZE

    @get_time_async
    async def insert_documents(self, docs, parent_chunk_size, single_parent=False):
        insert_logger.info(f"Inserting {len(docs)} documents, parent_chunk_size: {parent_chunk_size}, single_parent: {single_parent}")
        if parent_chunk_size != self.parent_chunk_size:
            self.parent_chunk_size = parent_chunk_size
            parent_splitter = RecursiveCharacterTextSplitter(# 创建一个LangChain定义的文档切分器，将docs切分为大块的parent chunks
                separators=SEPARATORS,
                chunk_size=parent_chunk_size,
                chunk_overlap=0,
                length_function=num_tokens_embed)
            child_chunk_size = min(DEFAULT_CHILD_CHUNK_SIZE, int(parent_chunk_size / 2))
            child_splitter = RecursiveCharacterTextSplitter(# 创建一个LangChain定义的文档切分器，将docs切分为小块的child chunks
                separators=SEPARATORS,
                chunk_size=child_chunk_size,
                chunk_overlap=int(child_chunk_size / 4),
                length_function=num_tokens_embed)
            self.retriever = SelfParentRetriever(
                vectorstore=self.vectorstore_client.local_vectorstore,
                docstore=MysqlStore(self.mysql_client),
                child_splitter=child_splitter,
                parent_splitter=parent_splitter
            )

        """
        ids 的作用是当每个 Document 本身就作为 parent 时，用它的 doc_id 作为在 docstore（MySQL）中的存储键。

        两种情况：

        single_parent=False（默认）：ids=None，Document 会被 parent_splitter 再切分，每个 parent chunk 自动生成新 ID
        single_parent=True：Document 本身就够小，不需要再切 parent，直接用 doc.metadata['doc_id'] 作为 parent 的 ID 存入 MySQL
        这样 child chunk 检索命中后，能通过这个 ID 从 MySQL 中找回对应的 parent 内容。本质就是parent 在 docstore 里的主键。
        """
        # insert_logger.info(f'insert documents: {len(docs)}')
        ids = None if not single_parent else [doc.metadata['doc_id'] for doc in docs]
        # 将小chunks存入Milvus，将大chunks存入Mysql
        return await self.retriever.aadd_documents(docs, parent_chunk_size=parent_chunk_size,
                                                   es_store=self.es_store, ids=ids, single_parent=single_parent)

    """
    这个函数的作用是：根据用户 query 去知识库里检索相关文档，并返回一组候选 Document
    """
    async def get_retrieved_documents(self, query: str, partition_keys: List[str], time_record: dict,
                                      hybrid_search: bool, top_k: int):
        milvus_start_time = time.perf_counter()
        expr = f'kb_id in {partition_keys}'
        # self.retriever.set_search_kwargs("mmr", k=VECTOR_SEARCH_TOP_K, expr=expr)
        self.retriever.set_search_kwargs("similarity", k=top_k, expr=expr) # 传入Milvus检索参数
        # 根据query匹配Milvus里存储的child chunks，再去找Mysql里存储的parent chunks，最终将Document返回回来
        # 这里的aget_relevant_documents是官方的父类方法，调用了子类的_aget_relevant_documents方法
        query_docs = await self.retriever.aget_relevant_documents(query)

        # 将返回来的Document结果继续添加一个字段，标记该组数据是从Milvus中检索出来的
        for doc in query_docs:
            doc.metadata['retrieval_source'] = 'milvus'
        milvus_end_time = time.perf_counter()
        time_record['retriever_search_by_milvus'] = round(milvus_end_time - milvus_start_time, 2)

        # 如果不是混合检索模式，就直接将结果返回
        if not hybrid_search:
            return query_docs

        try:
            # filter = []
            # for partition_key in partition_keys:
            filter = [{"terms": {"metadata.kb_id.keyword": partition_keys}}]
            es_sub_docs = await self.es_store.asimilarity_search(query, k=top_k, filter=filter) # es查询相关的child chunks，后续同样的逻辑
            es_ids = []
            milvus_doc_ids = [d.metadata[self.retriever.id_key] for d in query_docs]
            for d in es_sub_docs:
                if self.retriever.id_key in d.metadata and d.metadata[self.retriever.id_key] not in es_ids and d.metadata[self.retriever.id_key] not in milvus_doc_ids:
                    es_ids.append(d.metadata[self.retriever.id_key])
            es_docs = await self.retriever.docstore.amget(es_ids)
            es_docs = [d for d in es_docs if d is not None]
            for doc in es_docs:
                doc.metadata['retrieval_source'] = 'es'
            time_record['retriever_search_by_es'] = round(time.perf_counter() - milvus_end_time, 2)
            debug_logger.info(f"Got {len(query_docs)} documents from vectorstore and {len(es_sub_docs)} documents from es, total {len(query_docs) + len(es_docs)} merged documents.")
            query_docs.extend(es_docs)
        except Exception as e:
            debug_logger.error(f"Error in get_retrieved_documents on es_search: {e}")
        return query_docs
