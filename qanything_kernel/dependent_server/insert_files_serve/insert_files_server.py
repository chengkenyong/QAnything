import sys
import os

# 获取当前脚本的绝对路径
current_script_path = os.path.abspath(__file__)

# 将项目根目录添加到sys.path
root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(current_script_path))))

sys.path.append(root_dir)
print(root_dir)

from sanic import Sanic, response
from qanything_kernel.utils.custom_log import insert_logger
from qanything_kernel.utils.general_utils import get_time_async
from qanything_kernel.core.retriever.general_document import LocalFileForInsert
from qanything_kernel.core.retriever.vectorstore import VectorStoreMilvusClient
from qanything_kernel.connector.database.mysql.mysql_client import KnowledgeBaseManager
from qanything_kernel.core.retriever.elasticsearchstore import StoreElasticSearchClient
from qanything_kernel.core.retriever.parent_retriever import ParentRetriever
from qanything_kernel.configs.model_config import MYSQL_HOST_LOCAL, MYSQL_PORT_LOCAL, \
    MYSQL_USER_LOCAL, MYSQL_PASSWORD_LOCAL, MYSQL_DATABASE_LOCAL, MAX_CHARS
from sanic.worker.manager import WorkerManager
import asyncio
import traceback
import time
import random
import aiomysql
import argparse
import json

WorkerManager.THRESHOLD = 6000 # Sanic应用运行起来的时间限制

# 获取Sanic应用运行起来所需要的参数
parser = argparse.ArgumentParser()
parser.add_argument('--port', type=int, default=8110, help='port')
parser.add_argument('--workers', type=int, default=4, help='workers')
# 检查是否是local或online，不是则报错
args = parser.parse_args()

INSERT_WORKERS = args.workers
insert_logger.info(f"INSERT_WORKERS: {INSERT_WORKERS}")

# 创建 Sanic 应用
app = Sanic("InsertFileService")

# 数据库配置
db_config = {
    'host': MYSQL_HOST_LOCAL,
    'port': MYSQL_PORT_LOCAL,
    'user': MYSQL_USER_LOCAL,
    'password': MYSQL_PASSWORD_LOCAL,
    'db': MYSQL_DATABASE_LOCAL,
}

"""
1、将文档切分为Document列表，每个Document元素记录一段的内容page_content和元数据metadata
2、再将每个Document元素切成大块的parent chunks
3、再将parent chunks切成小块的child chunks

Document 这一层不是多余的，它的作用是提供切分边界和元数据。

为什么不能跳过 Document 直接切 parent chunks？

如果把原始文件当成一整个长文本直接按 token 数切 parent，会出现：

跨语义切断 — 一个 parent chunk 可能前半段是第三章结尾，后半段是第四章开头，语义混乱
丢失元数据 — 不知道这块内容属于哪个标题、哪一页、哪个表格，检索到了也没法追溯来源
不同文件类型无法统一处理 — PDF 按页拆、Markdown 按标题拆、HTML 去标签后拆，各有各的解析逻辑
Document 层实际做了什么：

按文档自然结构（标题、页面、段落）拆出有意义的边界
每个 Document 带 metadata（来源文件、标题、页码等）
保证后续切 parent 时，是在一个语义完整的段落内部切，而不是跨章节乱切
三层的关联：

Document（带metadata + 语义边界）
  → parent_splitter 在每个 Document 内部按 token 数切大块
    → child_splitter 在每个 parent 内部再切小块
    
parent 继承 Document 的 metadata，child 通过 ID 关联回 parent。检索时：child 命中 → 找到 parent → metadata 告诉你来自哪个文件哪个章节。

简单说：Document 不是为了给 LLM 看的，是为了让后续切分有结构、有边界、有来源信息。
"""
@get_time_async
async def process_data(retriever, milvus_kb, mysql_client, file_info, time_record):
    parse_timeout_seconds = 300
    insert_timeout_seconds = 300
    content_length = -1
    status = 'green'
    process_start = time.perf_counter()
    insert_logger.info(f'Start insert file: {file_info}')
    # File表查询出来的没有解析（status = gray）的文档数据
    _, file_id, user_id, file_name, kb_id, file_location, file_size, file_url, chunk_size = file_info
    # 获取格式为'2021-08-01 00:00:00'的时间戳
    insert_timestamp = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
    mysql_client.update_knowlegde_base_latest_insert_time(kb_id, insert_timestamp)# 更新知识库的最新的插入时间
    # 实例化文件对象（这里的文件类型包括了问答集、网页、普通文件，在File表中以file_location来区分）和 初始化markdown文档切分器
    local_file = LocalFileForInsert(user_id, kb_id, file_id, file_location, file_name, file_url, chunk_size, mysql_client)
    msg = "success"
    chunks_number = 0
    mysql_client.update_file_msg(file_id, f'Processing:{random.randint(1, 5)}%')
    # 这里是把文件做向量化，然后写入Milvus的逻辑
    start = time.perf_counter()
    try:
        await asyncio.wait_for(
            asyncio.to_thread(local_file.split_file_to_docs), # 将文档切分成一个个的Document对象，存储在列表中
            timeout=parse_timeout_seconds
        )
        content_length = sum([len(doc.page_content) for doc in local_file.docs])
        if content_length > MAX_CHARS: # 判断清洗过后的正文长度是否超过最大长度
            status = 'red'
            msg = f"{file_name} content_length too large, {content_length} >= MaxLength({MAX_CHARS})"
            return status, content_length, chunks_number, msg
        elif content_length == 0:
            status = 'red'
            msg = f"{file_name} content_length is 0, file content is empty or The URL exists anti-crawling or requires login."
            return status, content_length, chunks_number, msg
    except asyncio.TimeoutError:
        local_file.event.set()
        insert_logger.error(f'Timeout: split_file_to_docs took longer than {parse_timeout_seconds} seconds')
        status = 'red'
        msg = f"split_file_to_docs timeout: {parse_timeout_seconds}s"
        return status, content_length, chunks_number, msg
    except Exception as e:
        error_info = f'split_file_to_docs error: {traceback.format_exc()}'
        msg = error_info
        insert_logger.error(msg)
        status = 'red'
        msg = f"split_file_to_docs error"
        return status, content_length, chunks_number, msg
    end = time.perf_counter()
    time_record['parse_time'] = round(end - start, 2)
    insert_logger.info(f'parse time: {end - start} {len(local_file.docs)}')
    mysql_client.update_file_msg(file_id, f'Processing:{random.randint(5, 75)}%')

    try:
        start = time.perf_counter()
        chunks_number, insert_time_record = await asyncio.wait_for(
            retriever.insert_documents(local_file.docs, chunk_size),
            timeout=insert_timeout_seconds)
        insert_time = time.perf_counter()
        time_record.update(insert_time_record)
        insert_logger.info(f'insert time: {insert_time - start}')
        mysql_client.update_chunks_number(local_file.file_id, chunks_number)
    except asyncio.TimeoutError:
        insert_logger.error(f'Timeout: milvus insert took longer than {insert_timeout_seconds} seconds')
        expr = f'file_id == \"{local_file.file_id}\"'
        milvus_kb.delete_expr(expr)
        status = 'red'
        time_record['insert_timeout'] = True
        msg = f"milvus insert timeout: {insert_timeout_seconds}s"
        return status, content_length, chunks_number, msg
    except Exception as e:
        error_info = f'milvus insert error: {traceback.format_exc()}'
        insert_logger.error(error_info)
        status = 'red'
        time_record['insert_error'] = True
        msg = f"milvus insert error"
        return status, content_length, chunks_number, msg

    mysql_client.update_file_msg(file_id, f'Processing:{random.randint(75, 100)}%')
    time_record['upload_total_time'] = round(time.perf_counter() - process_start, 2)
    mysql_client.update_file_upload_infos(file_id, time_record)
    insert_logger.info(f'insert_files_to_milvus: {user_id}, {kb_id}, {file_id}, {file_name}, {status}')
    msg = json.dumps(time_record, ensure_ascii=False)
    return status, content_length, chunks_number, msg


async def check_and_process(pool):
    # Sanic会将任务分配给不同的worker进程，每个worker进程都会运行一份相同的代码，当前worker在执行的时候会将自己的名字传给环境变量SANIC_WORKER_NAME，格式为"Worker-<worker_id>-<pid>"
    process_type = 'MainProcess' if 'SANIC_WORKER_NAME' not in os.environ else os.environ['SANIC_WORKER_NAME']
    # 获取worker_id，worker_id是一个整数，表示当前worker的编号，从0开始
    worker_id = int(process_type.split('-')[-2])
    insert_logger.info(f"{os.getpid()} worker_id is {worker_id}")
    # 创建一个同步数据库连接池对象，pool是一个异步数据库连接池对象，作者应该是想处理不同耗时语句建了两个不同的连接池对象，连接的库是一样的
    mysql_client = KnowledgeBaseManager()
    # 创建Milvus客户端
    milvus_kb = VectorStoreMilvusClient()
    # 创建elasticSearch客户端，使用ES做关键字检索，用来补充Milvus的向量检索，将两者检索回来的数据整合一起发送给LLM
    es_client = StoreElasticSearchClient()
    # 整合整个RAG的所有工具
    retriever = ParentRetriever(milvus_kb, mysql_client, es_client)
    while True:
        sleep_time = 3
        # worker_id 根据时间变化，每x分钟变一次，获取当前时间的分钟数
        minutes = int(int(time.strftime("%M", time.localtime())) / INSERT_WORKERS)
        dynamic_worker_id = (worker_id + minutes) % INSERT_WORKERS
        id = None
        try:
            async with pool.acquire() as conn:  # 获取连接
                async with conn.cursor() as cur:  # 创建游标
                    query = f"""
                        SELECT id, timestamp, file_id, file_name FROM File
                        WHERE status = 'gray' AND MOD(id, %s) = %s AND deleted = 0
                        ORDER BY timestamp ASC LIMIT 1;
                    """

                    await cur.execute(query, (INSERT_WORKERS, dynamic_worker_id)) # 找出未被向量化status=gray的文档

                    file_to_update = await cur.fetchone() # 找查询结果的第一条记录

                    if file_to_update:
                        insert_logger.info(f"{worker_id}, file_to_update: {file_to_update}")
                        # 把files_to_update按照timestamp排序, 获取时间最早的那条记录的id
                        # file_to_update = sorted(files_to_update, key=lambda x: x[1])[0]

                        id, timestamp, file_id, file_name = file_to_update
                        # 更新这条记录的状态
                        await cur.execute("""
                            UPDATE File SET status='yellow'
                            WHERE id=%s;
                        """, (id,))
                        await conn.commit()# 文档已经提交给worker去执行解析操作了
                        insert_logger.info(f"UPDATE FILE: {timestamp}, {file_id}, {file_name}, yellow")

                        await cur.execute(
                            "SELECT id, file_id, user_id, file_name, kb_id, file_location, file_size, file_url, "
                            "chunk_size FROM File WHERE id=%s", (id,))
                        file_info = await cur.fetchone()

                        time_record = {}

                        # 开始处理文件数据，切分，向量化，存储
                        status, content_length, chunks_number, msg = await process_data(retriever, milvus_kb,
                                                                                        mysql_client,
                                                                                        file_info, time_record)

                        insert_logger.info('time_record: ' + json.dumps(time_record, ensure_ascii=False))
                        # 更新文件处理后的状态和相关信息
                        await cur.execute(
                            "UPDATE File SET status=%s, content_length=%s, chunks_number=%s, msg=%s WHERE id=%s",
                            (status, content_length, chunks_number, msg, file_info[0]))
                        await conn.commit()
                        insert_logger.info(f"UPDATE FILE: {timestamp}, {file_id}, {file_name}, {status}")
                        sleep_time = 0.1
                    else:
                        await conn.commit()
        except Exception as e:
            insert_logger.error('MySQL或Milvus 连接异常：' + str(e))
            try:
                async with pool.acquire() as conn:
                    async with conn.cursor() as cur:
                        insert_logger.error(f"process_files Error {traceback.format_exc()}")
                        # 如果file的status是yellow，就改为red
                        if id is not None:
                            await cur.execute("UPDATE File SET status='red' WHERE id=%s AND status='yellow'", (id,))
                            await conn.commit()

                            await cur.execute(
                                "SELECT id, file_id, user_id, file_name, kb_id, file_location, file_size FROM File WHERE id=%s",
                                (id,))
                            file_info = await cur.fetchone()

                            insert_logger.info(f"UPDATE FILE: {timestamp}, {file_id}, {file_name}, yellow2red")
                            _, file_id, user_id, file_name, kb_id, file_location, file_size = file_info
                            # await post_data(user_id=user_id, charsize=-1, docid=file_id, status='red', msg="Milvus service exception")
            except Exception as e:
                insert_logger.error('MySQL 二次连接异常：' + str(e))
        finally:
            await asyncio.sleep(sleep_time) # 每轮循环根据执行情况休息一下，减少连续访问数据库的压力


@app.listener('after_server_stop')
async def close_db(app, loop):
    # 关闭数据库连接池
    app.ctx.pool.close()
    await app.ctx.pool.wait_closed()


@app.listener('before_server_start')
async def setup_workers(app, loop):
    # 创建数据库连接池
    # autocommit = True时，每执行一条SQL就自动提交，相当于每条SQL是一个独立事务；该条SQL失败则该条不会生效。
    # autocommit = False时，可以控制多条SQL作为一个事务，全部执行成功后手动commit；如果中间失败，代码应手动rollback，这样已执行但未提交的SQL都会撤销。
    app.ctx.pool = await aiomysql.create_pool(**db_config, minsize=1, maxsize=16, loop=loop, autocommit=False,
                                              init_command='SET SESSION TRANSACTION ISOLATION LEVEL READ COMMITTED')  # 更改事务隔离级别为READ COMMITTED
    app.add_task(check_and_process(app.ctx.pool))


# 启动服务
if __name__ == "__main__":
    # Sanic app 是服务定义；app.run 会启动服务并监听指定端口。
    # workers 表示 worker 进程数，不是线程数；每个 worker 都运行一份相同的 app 代码。
    # 不同 worker 的内存/app.ctx 彼此独立，所以多 worker 处理任务时要靠数据库分片避免重复消费。
    # 上面的 check_and_process 函数里有用 MOD(id, INSERT_WORKERS) 来分片），不同的wokers会处理不同的文件。
    app.run(host="0.0.0.0", port=args.port, workers=INSERT_WORKERS, access_log=False)
