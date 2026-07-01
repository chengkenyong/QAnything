import asyncio
import aiohttp
from typing import List
from qanything_kernel.utils.custom_log import debug_logger
from qanything_kernel.utils.general_utils import get_time_async
from qanything_kernel.configs.model_config import LOCAL_RERANK_SERVICE_URL, LOCAL_RERANK_BATCH
from langchain.schema import Document
import traceback


class YouDaoRerank:
    def __init__(self):
        self.url = f"http://{LOCAL_RERANK_SERVICE_URL}/rerank"

    async def _get_rerank_res(self, query, passages):
        data = {
            'query': query,
            'passages': passages
        }
        headers = {"content-type": "application/json"}
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(self.url, json=data, headers=headers) as response:
                    if response.status == 200:
                        scores = await response.json()
                        return scores
                    else:
                        debug_logger.error(f'Rerank request failed with status {response.status}')
                        return None
        except Exception as e:
            debug_logger.info(f'rerank query: {query}, rerank passages length: {len(passages)}')
            debug_logger.error(f'rerank error: {traceback.format_exc()}')
            return None

    @get_time_async
    async def arerank_documents(self, query: str, source_documents: List[Document]) -> List[Document]:
        """Embed search docs using async calls, maintaining the original order."""
        batch_size = LOCAL_RERANK_BATCH  # 每批最多送多少篇Document去rerank
        all_scores = [0 for _ in range(len(source_documents))] # 创建一个列表用于存储每个文档的分数，初始化为0
        passages = [doc.page_content for doc in source_documents] # 只保存所有的文档内容，作为rerank的输入

        tasks = []
        for i in range(0, len(passages), batch_size):# 每一批的起始下标，比如len(passages)=10, batch_size=4,那么range(0,10,4)会得到0, 4, 8
            task = asyncio.create_task(self._get_rerank_res(query, passages[i:i + batch_size])) # rerank支持一个query和多篇passages的输入，所以这里传入的是一个batch的passages，返回的结果是一个长度为batch_size的分数列表
            tasks.append((i, task))

        for start_index, task in tasks:
            res = await task
            if res is None:
                return source_documents
            all_scores[start_index:start_index + batch_size] = res

        for idx, score in enumerate(all_scores):
            source_documents[idx].metadata['score'] = round(float(score), 2)# 将对应的分数保留浮点数后两位记录到文档的元数据中
        source_documents = sorted(source_documents, key=lambda x: x.metadata['score'], reverse=True)# 根据分数将文档进行排序

        return source_documents


# 使用示例
# async def main():
#     reranker = YouDaoRerank()
#     query = "Your query here"
#     documents = [Document(page_content="content1"), Document(page_content="content2")]  # 示例文档
#     reranked_docs = await reranker.rerank_documents(query, documents)
#     return reranked_docs
#
#
# # 运行异步主函数
# if __name__ == "__main__":
#     reranked_docs = asyncio.run(main())
