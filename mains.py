#实现后端的业务逻辑

#上传文档的功能：1.上传文件 2.解析文件 3.保存文件 4.保存解析结果 5.返回结果
#上传的文档最终要保存到向量数据库
#1种实现方式：接收上传的文件，然后保存到指定的文件夹
#解决问题堆积多的问题
#2.能不能把上传的文档临时的保存到文件夹里，上传到向量数据库中，然后删除

import json
from typing import Dict
import os   #用于操作系统相关操作（如删除临时文件）
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain_community.utilities import SQLDatabase  #封装 SQL 数据库操作的工具类（可执行查询、获取表结构等）
import traceback   #用于获取异常的详细堆栈信息
from fastapi import UploadFile,File,Form   #astAPI 中用于处理文件上传的类型注解
import tempfile   #用于创建临时文件
#接受文档类型的模块  pdf--pdf模块来读取加载  --扫描文件
from langchain_community.document_loaders import PyPDFLoader,TextLoader,Docx2txtLoader,UnstructuredPDFLoader
import logging  #日志模块---辅助输出--把一些需要的输出指定到日志文件中
from fastapi import FastAPI,HTTPException  #FastAPI 框架创建 Web API 的常见导入语句  FastAPI：用于创建应用实例   HTTPException：用于在处理请求时手动抛出 HTTP 错误（如 404、400 等）
import pymysql
from langchain_openai import ChatOpenAI
from langchain_community.tools import Tool
from langchain_core.prompts import ChatPromptTemplate
from datetime import datetime
import time
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel  #来自 Pydantic，用于定义请求/响应的数据模型（自动验证和序列化）

from models import get_lc_model_client
from db_utils import build_mysql_uri
from local_query import is_model_quota_error, local_query_fallback
llm = get_lc_model_client()
#配置logging日志
logging.basicConfig(        #basicConfig 接受三个变量
    level=logging.INFO,  #级别：INFO（记录 info/error）
    format='',  #格式：空（只记录消息）
    filename=f'mains_{datetime.now().strftime("%Y-%m-%d")}.log',   #文件名：按天生成（如 mains_2025-10-17.log）
)
logger =logging.getLogger('factory_kb')  #创建名为 factory_kb 的日志记录器，用于后续 logger.info() 或 logger.error()
#创建app对象 ---fastAPI  初始化 FastAPI 应用，带 OpenAPI 文档元信息
app = FastAPI(
    title='智能工厂助手后端',
    description='提供知识查询，SQL执行和系统状态查询API服务',
    version='1.0',
)
#创建数据库配置
#MySQL 连接参数（本地 root 用户，数据库名为 factory_kb1）
DB_CONFIG ={
    'host':'127.0.0.1',
    'port':3306,
    'user':'root',
    'password':'123456',
    'database':'factory_kb1',
    'charset':'utf8mb4',
}
#创建数据库连接 pymysql模块 连接数据库并进行操作
#验证数据库连接
#在应用启动时快速验证数据库连接配置是否正确、网络是否通畅、凭证是否有效，确保核心依赖可用，避免服务“带病运行”。
def test_db_connection():   #这是一个无参数函数，用于测试应用程序是否能成功连接到 MySQL 数据库，它不执行任何业务逻辑，只验证数据库连接配置是否有效
    try:
        #connect 游标的意思：配置连接mysql 会返回一个连接成功的对象
        conn = pymysql.connect(**DB_CONFIG)   #调用 pymysql.connect() 方法，尝试建立与 MySQL 数据库的连接
        #关闭数据集连接
        """
        为什么需要关闭？
        数据库连接是有限资源，每个连接占用服务器内存和线程。
        虽然这里只是测试连接，但如果不关闭，可能造成连接泄漏（尤其在频繁调用时）。
        即使程序退出，操作系统最终会回收，但良好实践是“用完即关”。
        """
        conn.close()
        return True  #如果前面两步（连接 + 关闭）都成功执行，说明数据库连接正常，函数返回 True，表示“连接测试通过”
    except Exception as e:  #如果 try 块中任何一行抛出异常，就会跳转到 except 块
        #Exception as e：捕获所有类型的异常
        #记录日志信息， error --记录的是错误的信息
        logger.error(f"数据库连接失败：{e}")  #使用之前配置好的日志记录器，将错误信息写入日志文件（如 mains_2025-10-17.log），便于排查问题。
        return False #告诉调用者“连接失败”
#这个函数通常在应用启动时被调用一次，目的：确保后端服务依赖的核心组件（数据库）可用。
if not test_db_connection():
    #RuntimeError ---运行时错误 raise ---抛出一个运行时错误 给前端进行显示和调用  return---直接返回
    raise RuntimeError("无法连接到MYSQL数据库，请检查配置信息")

def process_upload_file(file: UploadFile):  #使用 FastAPI 的 UploadFile 类型，表示一个 HTTP 上传的文件对象
    """
    # 处理上传的文件（保存到临时文件里---再上传-手动删除）并提取文本内容
    将用户上传的文档（PDF/TXT/DOCX）安全地解析为文本块（chunks），用于后续存入向量数据库（如 Chroma）或进行语义检索。
    整个过程分为三步：
    1.临时保存上传文件
    2.根据文件类型选择解析器并提取文本
    3.清理临时文件（无论成功失败）
    """
    #1.创建临时文件对象

    #创建一个有名字的临时文件（不是匿名的），路径可通过 .name 获取。
    #默认 delete=True 会在文件关闭时自动删除，但我们后续还要读取它，所以必须设为 False。
    with tempfile.NamedTemporaryFile(delete=False,suffix=f'.{file.filename.split(".")[-1]}') as temp_file:
        #接受上传的文件
        content = file.file.read()  #读取上传文件的原始二进制内容
        print('上传的文件内容：',content)
        #保存文件，写入到临时文件中
        temp_file.write(content)  #将二进制内容写入临时文件
        temp_path = temp_file.name  #保存临时文件的完整路径（如 /tmp/tmp12345.pdf），供后续加载器使用
        print('临时文件路径：',temp_path)

    #2.创建加载器对象----根据文件类型使用不同的加载器（pdf---pdf模块来读取加载）
    #pdf --pdf加载器  PDFLoader

    #获取文件类型
    file_ext = file.filename.split(".")[-1].lower()
    #根据文件类型创建不同的文件加载器
    try:
        if file_ext == "pdf":
            #使用PyPDFLoader加载
            loader=PyPDFLoader(temp_path)
        elif file_ext == "txt":  #txt文件里容易乱码
            # loader=TextLoader(temp_path,encoding="utf-8")
            try:
                loader = TextLoader(temp_path,encoding="utf-8")
            except:
                loader =TextLoader(temp_path,encoding="gbk")
        elif file_ext in ['doc','docx']:
            loader=Docx2txtLoader(temp_path)
        else:
            raise ValueError(f'不支持的文档类型{file_ext}')
        #分块文档  开发前期不知道文档大小  可以设置chunk_size=1000  chunk_overlap:20%,12%
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,chunk_overlap=200
        )
        #.load() 从指定的文件（或数据源）中读取内容，并将其转换为 LangChain 统一的 Document 对象列表。
        documents = loader.load() #loader.load() 返回一个 List[Document]
        documents = text_splitter.split_documents(documents)
        #返回分块后的内容
        return [doc.page_content for doc in documents]  #遍历切分后的 documents 列表，对每个 doc，只取其 .page_content（字符串）最终返回一个 纯字符串列表：List[str]
    #如果加载文件处理失败，可以在返回错误信息之前再做一个备用方案的处理
    # UnstructuredPDFLoader  仅对 PDF 启用备用方案：UnstructuredPDFLoader
    except Exception as e:
        logger.error(f'加载文件失败：{e}')   # 将原始异常信息写入日志，便于排查
        if file_ext == "pdf":
            try:
                logger.warning('尝试使用备选方案加载文件')  #记录一条警告日志
                loader = UnstructuredPDFLoader(temp_path)  #创建备用加载器：UnstructuredPDFLoader
                documents = loader.load()
                documents = text_splitter.split_documents(documents)
                return [doc.page_content for doc in documents]
            except Exception as e2:
                logger.error(f'备用PDF处理方法失败：{e2}')
                #主动抛出 HTTP 500 错误，告知客户端：“服务器尝试了所有办法，但仍无法处理这个 PDF。”
                # status_code = 500：表示服务端内部错误  detail='加载文件失败'：给前端友好的错误提示（不暴露敏感路径或技术细节）
                raise HTTPException(status_code=500, detail='加载文件失败')
        raise ValueError(f'文件处理失败：{e}')
    finally: #不管是否加载成功或错误，最后都会执行这个代码块
        try:   #删除临时文件
            os.unlink(temp_path)
        except:
            pass


#使用 FastAPI 框架定义的一个 异步文件上传接口，用于测试文档上传、解析、分块的完整流程
#异步文件上传接口 是指服务器在接收和处理用户上传的文件时，不会阻塞其他请求的处理，从而能同时高效服务多个用户
@app.post('/test_file-upload')  #定义 POST 接口 路径为 /test_file-upload

#提供一个标准化、可测试的入口，用于上传任意支持的文档文件（如 PDF、TXT、DOCX 等），
#自动完成解析、文本提取和智能分块，并返回结构化的处理结果摘要，用于验证整个文档预处理流程是否正常工作。


#fastapi ---flask ---异步调用进行执行:  API---
#async def定义异步函数，允许 FastAPI 在等待 I/O（如文件读写、网络请求）时处理其他请求，提升并发性能
async def test_file_upload(
        #file: UploadFile 使用 FastAPI 的 UploadFile 类型注解，表示该参数是一个上传的文件对象
        file:UploadFile=File(...)  #这是个关键，必须在参数列表中使用File()进行装饰，... 表示该参数是必填的，如果前端没传文件，FastAPI 会自动返回 422 错误
):
    """"
    测试文件上传处理函数的接口
    """
    try:
        #调用文件处理函数
        text_chunks = process_upload_file(file)
        #return [doc.page_content for doc in documents]
        #构造返回结果
        return{
            'status':'success',   #status	处理状态
            'filename':file.filename,  #filename	原始文件名
            'chunk_count':len(text_chunks),  #chunk_count	文本分块总数
            #显示前20个分块内容
            'sample_chunk':text_chunks[0][:200] +'....' if text_chunks else ''  #sample_chunk	前200个字符的示例（用于快速预览）
        }
    except Exception as e:
        raise HTTPException(status_code=500,detail=f'文件处理失败：{e}')



#实现知识助手功能
"""
1.使用langchain 构建问答链
问--从哪里问？  从mysql里问，从向量数据库里问
遇到一个问题：接收用户的信息--前端传入过来的上下文
创建一个数据模型---验证输入过来的数据是否合格--是否符合我们指定的类型 
目的：方便到数据中使用

根据用户角色和上下文，自动决定从 MySQL（结构化数据）还是 Chroma 向量数据库（非结构化文档）中检索信息，并生成准确回答。
"""

#使用 Pydantic 的 BaseModel 定义结构化输入
#自动验证前端传入的数据是否包含这4个字段，且类型为字符串，防止无效/缺失上下文导致后续查询出错
#定义了一个用户上下文的数据结构。它规定了描述一个用户身份和环境时，必须包含哪些字段以及它们的类型。
class UserContext(BaseModel):
    """
    用户上下文模型
    """
    tenant_id : str  #代表用户的租户ID
    plant_id : str  #代表用户所在的工厂ID
    line_id : str  #代表用户所在的产线ID
    role:str  #代表用户的角色

#确保在整个程序运行期间，Chroma 向量数据库的客户端（或集合）只被初始化一次，并在后续调用中复用，避免重复创建带来的性能开销或资源浪费。
def init_chroma():
    """
    获取向量数据库集合  目的解决一些函数中全局变量的问题
    """
    global chroma_collection  #在这个函数内部，chroma_collection 不是局部变量，而是模块级别的全局变量。
    if chroma_collection is None: #检查全局变量 chroma_collection 是否为 None；如果是 None，说明尚未初始化，需要执行初始化逻辑；如果不是 None（比如已经是 Chroma 对象），则跳过初始化，直接返回。
        from init_chromadb import init_chroma
        #调用 init_chroma() 函数，完成 Chroma 向量数据库的初始化，并将返回的数据库集合对象赋值给全局变量 chroma_collection，以便后续检索使用。
        chroma_collection = init_chroma()
    return chroma_collection

# 全局变量：Agent 执行器，初始为 None
agent_executor = None
chroma_collection = None
#目的: 构建并初始化 LangChain Agent，使其具备连接数据库和向量库、执行工具的能力
def init_langchain_agent():
    """
    初始化langchain问答链
    通过 LangChain 的 SQLDatabase 工具，建立与 MySQL 数据库的安全连接，为后续的自然语言转 SQL 查询（Text-to-SQL）提供数据访问能力
    """
    #连接mysql数据库
    #SQLDatabase
    #db = SQLDatabase.from_uri()
    ## MYSQL_URL =  'mysql+mysqldb://{}:{}@{}:{}/{}?charset=utf8mb4'.format(USERNAME,PASSWORD, HOSTNAME, PORT, DATABASE)
    # global chroma_collection
    db = SQLDatabase.from_uri(build_mysql_uri(DB_CONFIG))

    #定义一个sql工具 sql_tool  sql_tool当用户的问题和数据库的问题相关就调用该方法
    def sql_tool(query:str,user_ctx:Dict)->str:
        """
        用来安全地执行传入的 SQL 查询语句，并处理可能发生的成功或失败情况。
        执行SQL查询并返回结果  SQLDatabase
        query：由大模型（LLM）生成的 SQL 语句
        user_ctx 用户上下文信息，如 {'tenant_id': 'T001', 'role': 'engineer', ...}，
        """
        try:
            result = db.run(query)  #db.run() 是 LangChain 封装的方法，内部使用 SQLAlchemy 执行 SQL
            #处理结果
            if result:
                return result
            else:
                return "查询结果为空"
        except Exception as e:
            #记录错误信息
            logger.error(f'执行SQL查询失败:{str(e)}')
            return f"SQL执行错误: {str(e)}"
    def chroma_search_tool(query:str,user_ctx:Dict)->str:
        """
        使用chroma检索进行查询
        将用户的自然语言问题（query）在 Chroma 向量数据库中进行语义相似性检索，返回最相关的 1 条知识片段（文本内容），
        并以 JSON 字符串格式返回，供大模型（LLM）进一步生成回答。
        这是 RAG（Retrieval-Augmented Generation）系统中的“检索”环节
        query: str：用户提出的问题（如 “注塑机温度异常怎么处理？”）
        user_ctx: Dict：用户上下文（如租户 ID、角色、设备类型等）
        """
        #将 query 用相同的嵌入模型转为向量，在向量库中查找最相似的前 1 个文档片段，返回一个 List[Document]
        #每个 Document 包含：.page_content：原始文本内容  .metadata：元数据（如文件名、章节、租户 ID 等）
        global chroma_collection
        chroma_collection =  init_chroma()
        results = chroma_collection.similarity_search(query, 1)
        result_texts = [doc.page_content for doc in results]
        print('检索结果：',result_texts)
        #返回结果
        #json类型  ensure_ascii = False
        #json.dumps作用:LangChain 的 Tool 必须返回字符串，但检索结果是列表，直接 str(result_texts) 会得到 Python 表示（如 ['内容']），包含单引号，LLM 可能解析混乱；
        #ensure_ascii=False：保留中文不转义，避免返回 \u6ce8\u5851\u673a 这类乱码
        return json.dumps(result_texts, ensure_ascii=False)


    #将 sql_tool 和 chroma_search_tool 封装为 LangChain Agent 可调用的 Tool 对象，并尝试传递用户上下文（如租户 ID、产线 ID 等），以便实现多租户、个性化查询。
    tools = [
        #用于查询结构化数据库
        Tool(
            name='sql_db_query',
            # func=sql_tool(q,user_ctx=),
            # 这个的调用需要使用前端输入的参数，所以需要使用lambda函数进行参数的传递
            #接收一个参数 q（即 LLM 生成的 SQL 查询语句），然后调用 sql_tool(q, user_ctx_dict)，其中 user_ctx_dict 是一个写死的字典。
            func=lambda q :sql_tool(q,{
                "tenant_id": "{tenant_id}",
                "plant_id": "{plant_id}",
                "line_id": "{line_id}",
                "role": "{role}"
            }),
            description='当需要结构化数据时，用于查询工厂数据库，可以访问一下表格...',
        ),
        #用于检索非结构化知识库
        Tool(
            name='chroma_search',
            #定义一个匿名函数，接收一个参数 q（即用户问题或 LLM 重写后的问题）
            #LangChain 的 Tool 强制要求 func 只能接受一个 str 参数，所以不能直接写 func=chroma_search_tool（因为它需要两个参数）。
            func=lambda q :chroma_search_tool(q,{
                "tenant_id": "{tenant_id}",
                "plant_id": "{plant_id}",
                "line_id": "{line_id}",
                "role": "{role}"
            }),
            description='优先用于检索技术文档，故障操作手册，操作指南等非结构化数据...'
        )
    ]

    #编写提示词模板   **查询策略**: **突出重点
    #               **特别说明** 当大模型在根据用户的问题调用工具的时候，没有使用到准确的工具，
    prompt = ChatPromptTemplate.from_messages([
        ('system',
         """
        你是一个智能工厂知识助手，回答关于工厂，设备，故障，工艺参数和文档的问题。
        用户是{role},所在租户:{tenant_id},工厂:{plant_id},产线:{line_id}。
        **查询策略**
        1.优先使用chroma_search工具检索技术文档
        2.当需要结构化数据时，使用sql_db_query工具
        3.当用户咨询公司/租户信息时，查询tenants表
        4.使用tenant_id作为查询条件
        **特别说明**
        --当问题涉及到技术文档，操作指南，故障手册，设备参数，故障代码等时，必须优先使用chroma_search工具，但是如果没有找到结果时，使用sql_db_query工具
        --注意：当问题涉及到技术文档，操作指南，故障手册，设备参数，故障代码等时，如果没有找到结果时，使用sql_db_query工具
        **表结构**
        -- 租户信息表
        CREATE TABLE tenants (
          tenant_id VARCHAR(20) PRIMARY KEY,
          name VARCHAR(50) NOT NULL,
          industry VARCHAR(30)
        );
        
        -- 工厂层级表
        CREATE TABLE plants (
          plant_id VARCHAR(20) PRIMARY KEY,
          tenant_id VARCHAR(20) NOT NULL,
          name VARCHAR(50) NOT NULL,
          location VARCHAR(50),
          FOREIGN KEY (tenant_id) REFERENCES tenants(tenant_id)
        );
        
        -- 产线设备表
        CREATE TABLE production_lines (
          line_id VARCHAR(20) PRIMARY KEY,
          plant_id VARCHAR(20) NOT NULL,
          name VARCHAR(50) NOT NULL,
          product_type VARCHAR(30),
          FOREIGN KEY (plant_id) REFERENCES plants(plant_id)
        );
        
        -- 核心工艺参数表
        CREATE TABLE device_parameters (
          id INT AUTO_INCREMENT PRIMARY KEY,
          line_id VARCHAR(20) NOT NULL,
          device_name VARCHAR(50) NOT NULL,
          parameter VARCHAR(50) NOT NULL,
          value FLOAT NOT NULL,
          tolerance VARCHAR(20),
          last_updated DATETIME DEFAULT CURRENT_TIMESTAMP,
          sensitivity ENUM('公开', '内部', '机密') DEFAULT '内部',
          FOREIGN KEY (line_id) REFERENCES production_lines(line_id)
        );
        
        -- 故障知识库
        CREATE TABLE fault_knowledge (
          id INT AUTO_INCREMENT PRIMARY KEY,
          tenant_id VARCHAR(20) NOT NULL,
          device_type VARCHAR(50) NOT NULL,
          code VARCHAR(20) NOT NULL,
          description TEXT NOT NULL,
          solution TEXT NOT NULL,
          severity ENUM('低', '中', '高'),
          FOREIGN KEY (tenant_id) REFERENCES tenants(tenant_id)
        );
        
        -- 工艺文档元数据
        CREATE TABLE process_documents (
          doc_id VARCHAR(30) PRIMARY KEY,
          line_id VARCHAR(20) NOT NULL,
          title VARCHAR(100) NOT NULL,
          category ENUM('标准', '图纸', '配方'),
          storage_path VARCHAR(200),
          access_level ENUM('操作员', '工程师', '专家'),
          FOREIGN KEY (line_id) REFERENCES production_lines(line_id)
        );
        请根据用户上下文提供准确，简介的回答
        """),
        ('human', "{input}"),
        # MessagesPlaceholder(variable_name='agent_scratchpad'),
        ("placeholder", "{agent_scratchpad}")
    ])

    agent = create_openai_tools_agent(llm, tools, prompt)
    """
        agent = create_openai_tools_agent(llm, tools, prompt)
        创建一个 OpenAI 工具调用代理（Agent），该代理具备：
        1.理解用户问题的能力（通过 llm）；
        2.知道有哪些工具可用（通过 tools）；
        3.遵循特定行为规则（通过 prompt）；
        4.能生成 工具调用指令（function call）。
        核心能力是：
        接收用户输入（自然语言）
        根据系统提示（prompt）判断是否需要调用工具
        如果需要调用工具（比如 sql_db_query），LLM 会生成一个结构化的工具调用请求，其中包括：
        工具名称（如 "sql_db_query"） 
        工具参数（如 {"query": "SELECT ... FROM ... WHERE tenant_id = 'T001'"}）
        #
        当你输入一个问题时，LangChain 的 Agent 会借助大语言模型（LLM）分析问题和系统提示（prompt），
        如果判断需要查询结构化数据，LLM 会 自行生成一条 SQL 语句，并将其作为参数 query 传递给 sql_tool 函数。
        """
    #agent_executor创建一个 执行器（Executor），负责：驱动 Agent 的完整推理循环；管理工具调用与结果回传；控制最大步数、错误处理、日志输出等
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True,return_intermediate_steps=True)
    return agent_executor

"""
agent = init_langchain_agent() ------数据库的连接，大模型的调用，向量数据库的连接
"""
try:
    agent_executor = init_langchain_agent()
    logger.info("Langchain代理初始化成功")
except Exception as e:
    logger.error(f"Langchain代理初始化失败：{e}")
# agent=init_langchain_agent()
# agent


#这段代码定义了一个 FastAPI 的 API 端点，用于处理用户的知识库查询请求，它接收用户的问题和上下文信息，使用初始化好的 LangChain Agent 执行查询，并返回生成的答案和数据来源信息
class QueryRequest(BaseModel):
    """
    知识库查询请求参数
    """
    question: str
    #用户其他信息
    user_ctx: UserContext
#  知识库查询端点
@app.post('/query')  #这是一个装饰器，告诉 FastAPI 将 query_knowledge 函数注册为一个处理 POST 请求的路由端点，路径是 /query。
async def query_knowledge(request:QueryRequest):#FastAPI 会自动解析 HTTP 请求体中的 JSON 数据，并根据 QueryRequest 模型进行验证。如果验证失败，会自动返回 422 错误。验证成功后，将解析后的数据封装成 QueryRequest 对象传递给 request 参数。
    """
    接受参数：
    用户的问题--
    当前用户的上下文
    """
    logger.info(f"收到的查询:{request.question}")  #记录用户提交的问题到日志中
    if agent_executor is None:  #检查全局变量 agent_executor 是否已成功初始化（不为 None）。如果在应用启动时 init_langchain_agent 初始化失败，agent_executor 可能仍为 None。
        raise HTTPException(status_code=503,detail='Agent代理初始化失败')
    #如果正常，把问题交给代理执行（agent_executor） 让它自动调用工具
    try:
        result = agent_executor.invoke({   #调用 agent_executor 的 invoke 方法来处理查询。
            "input": request.question,
            "tenant_id": request.user_ctx.tenant_id,
            "plant_id": request.user_ctx.plant_id,
            "line_id": request.user_ctx.line_id,
            "role": request.user_ctx.role,
        })
        #获取结果并返回给前端
        answer = result['output']  # 从 result 字典中提取键为 'output' 的值，这通常是 LLM 根据工具调用结果生成的最终回答文本。
        print(answer)
        # return {'answer': answer}
        #获取数据来源信息：tool
        source_data=[]  # 初始化一个空列表，用于存储查询过程中使用的工具及其相关信息。
        #通过获取他的中间过程，获取工具名称和调用信息
        #action：代表一次工具调用，通常包含 action.tool (工具名称) 和 action.tool_input (调用该工具时传入的参数)。
        #res: 代表该次工具调用返回的结果
        for action,res in result.get('intermediate_steps',[]):
            """
            intermediate_steps这是字典 result 中的一个键。当 AgentExecutor 配置了 return_intermediate_steps=True（在 init_langchain_agent 函数中确实这样设置了）时，
            invoke 方法会将 Agent 在推理过程中执行的所有中间步骤（即工具调用）记录下来，并存储在这个键下。
            其值通常是一个列表，列表中的每个元素代表一次工具调用，包含调用的工具名称、输入参数以及工具返回的结果。
            
            []: 这是 .get() 方法的默认值。它的含义是：如果 result 字典中不存在 'intermediate_steps' 这个键，
            那么 .get() 方法就不会返回 None（字典没有对应键时的默认行为），而是返回这个提供的默认值 []（一个空列表）。
            """
            source_data.append({    #为每次工具调用创建一个字典
                "tool": action.tool,
                "query": action.tool_input,
                #查询出来的内容
                # "result": res,
                "result": res if isinstance(res, (list,dict)) else str(res), #工具的返回结果。使用 isinstance 检查结果是否为列表或字典，如果是则直接使用，否则转换为字符串。这是为了确保结果可以被 JSON 序列化返回给前端。
            })
            #构造返回数据
        return {"answer": answer,"source_data": source_data}  #将生成的答案 answer 和收集到的数据来源信息 source_data 组装成一个 JSON 对象返回给客户端。
    except Exception as e:
        logger.error(f'查询失败：{e}')
        if is_model_quota_error(e):
            return local_query_fallback(request.question, request.user_ctx, execute_sql)
        raise HTTPException(status_code=500, detail=f'查询失败：{e}')

import pymysql
#目的是安全、可靠地执行传入的 SQL 语句，并返回查询结果
def execute_sql(sql:str,user_ctx:UserContext):   #提供了一个封装好的、带异常处理和资源管理的数据库查询执行功能
    """
    执行SQL查询并返回结果为[]
    """
    # 初始化连接变量
    conn = pymysql.connect(**DB_CONFIG)
    try:
        with conn.cursor(pymysql.cursors.DictCursor) as cursor:  #使用 with 语句创建一个数据库游标 cursor。with 语句确保即使在块内发生异常，游标也会被正确关闭
            # 执行查询
            cursor.execute(sql)  #通过 cursor 对象执行传入的 sql 语句
            # 获取结果
            results = cursor.fetchall()
        return results
    except Exception as e:
        logger.error(f'执行SQL查询失败：{e}')
        raise  HTTPException(status_code=500, detail='执行SQL查询失败')
    finally:
        if conn:
            conn.close()

class EquipmentRequest(BaseModel):
    """
    设备参数查询请求参数
    """
    device_name: str
    # 用户其他信息
    user_ctx: UserContext

@app.post('/query-equipment')
async  def query_equipment(request:EquipmentRequest ):
    logger.info(f'收到的查询：{request.device_name}')
    # 编写查询语句：
    try:
        if request.device_name:   # 指定设备名称查询 - 精确查询特定设备的所有参数
            sql = f"""
                SELECT device_name, parameter, value, tolerance, last_updated
            FROM device_parameters
            WHERE line_id = '{request.user_ctx.line_id}'
            AND device_name = '{request.device_name}'
                    """
        else:      # 未指定设备名称 - 查询该产线下的所有设备参数
            sql = f"""
                SELECT device_name, parameter, value, tolerance, last_updated
            FROM device_parameters
            WHERE line_id = '{request.user_ctx.line_id}'
            """
        results =  execute_sql(sql,request.user_ctx)
        return  results
    except Exception as e:
        logger.error(f'查询设备参数失败：{e}')
        raise  HTTPException(status_code=500, detail='查询设备参数失败')

class SqlRequest(BaseModel):
    """
    SQL查询请求参数
    """
    sql: str
    # 用户其他信息
    user_ctx: UserContext
@app.post('/execute-sql')   #允许用户提交自定义的 SQL 查询语句
async  def execute_sql_query(request:SqlRequest ):
    logger.info(f'收到的SQL查询：{request.sql}')
    try:
        results = execute_sql(request.sql,request.user_ctx)
        return  results
    except Exception as e:
        logger.error(f'执行SQL查询失败：{e}')
        raise  HTTPException(status_code=500, detail='执行SQL查询失败')


#用于检查数据库连接状态的健康检查端点 用于实时验证 MySQL 数据库连接状态和数据完整性
@app.get('/db-status')  #定义 GET 请求路由 /db-status
async  def db_status():
    """
    检查数据库连接状态
    pymysql --- 连接数据库
    查询数据中数据

    """
    try:
        # 初始化连接变量
        conn = pymysql.connect(**DB_CONFIG)
        #conn.cursor()创建数据库游标对象  cursor：游标变量，用于执行SQL和获取结果  as：将游标对象赋值给 cursor 变量
        with conn.cursor() as cursor:
            # 利用游标对象进行查询 -- 第一个查询统计租户的数量
            #cursor.execute(): 将 SQL 语句发送给数据库执行   整句含义：统计 tenants 表中的总记录数
            cursor.execute('SELECT COUNT(*) AS tenant_count FROM tenants')
            #  获取结果 cursor.fetchone(): 获取查询结果的第一行
            tenants =  cursor.fetchone()[0]
            # 统计设备参数表中的数量  整句含义：统计 device_parameters 表中的总记录数
            cursor.execute('SELECT COUNT(*) AS param_count FROM device_parameters')
            #  获取结果 第一行第一列
            parameters = cursor.fetchone()[0]
        # 如果成功就返回
        return {
            'status':'connected',  #表示连接成功状态
            'tenants':tenants,  #返回租户表记录数
            'parameters':parameters  #返回设备参数表记录数
        }
    except Exception as e:
        logger.error(f'数据库连接失败：{e}')
        return {
            'status':'error',
            'message':str(e)
        }

# 向量库状态
@app.get("/vector-status")
async def vector_status():
    try:
        chroma = init_chroma()  #调用初始化函数（来自 init_chromadb.py）
        #chroma._client：访问 Chroma 内部的客户端对象   _client：Chroma 内部的底层客户端对象，前缀下划线 _ 表示这是"内部使用"的属性
        #.get_collection()：获取指定名称的向量集合
        collection = chroma._client.get_collection("factory_knowledge")
        return {
            "status": "connected",
            "documents": collection.count(),  #调用向量集合的计数方法，返回文档块总数
        }
    except Exception as e:
        return {
            "status": "error",
            "details": str(e)
        }

@app.get("/health")
async def health():
    return {"status": "ok"}

#添加文件上传接口功能
@app.post('/upload-document')
async def upload_document(
        file: UploadFile = File(...), #UploadFile：FastAPI 专用的文件上传类型  File(...)：文件参数装饰器，... 表示必填参数
        user_ctx:str = Form(...), #用户上下文，JSON 字符串格式
        title:str = Form(...), #文档标题，表单参数
        category:str = Form(...), #文档分类，表单参数
        access_level:str = Form(...), #访问权限级别，表单参数
):
    """
    上传的处理结果： 包含上传的状态，文件名，分块数量等信息
    # UploadFile 类的主要属性
    class UploadFile:
        filename: str          # 文件名
        content_type: str      # MIME 类型
        file: BinaryIO         # 文件内容流
        size: Optional[int]    # 文件大小
    """
    try:
        #日志记录
        logger.info(f'收到文档上传请求:{file.filename}')  #file.filename：获取上传文件的原始文件名
        #获取前端传递过来的数据:
        user_context = json.loads(user_ctx)  #json.loads()将 JSON 字符串转换为 Python 字典  user_ctx：前端传递的用户上下文 JSON 字符串
        #处理文档上传到向量数据库中
        # process_upload_file()
        try:
            document_chunks = process_upload_file(file)
        except Exception as e:
            logger.error(f'文档处理失败：{e}')
            raise HTTPException(status_code=500,detail='文档处理失败')
        #准备添加到向量数据库中的数据：
        """
        texts=document,
        metadatas=metadata,
        ids=ids,
        """
        #构建文档元数据，并把元数据添加到分块后的文档中  列表推导式：为每个文档块创建元数据
        metadatas = [{
            "tenant_id": user_context["tenant_id"],  # 租户ID，用于多租户数据隔离
            "plant_id": user_context["plant_id"],  # 工厂ID，标识文档所属工厂
            "doc_type": "uploaded",  # 文档类型，标识这是用户上传的文档
            "access_level": access_level,  # 访问权限级别，控制谁能查看此文档
            "title": title,  # 文档标题，便于识别和检索
            "category": category,  # 文档分类，用于分类检索
            "source_file": file.filename}  # 原始文件名，记录文档来源
        for _ in document_chunks
        ]

        #生成 文档id 使用时间戳 作为基础id 确保了id的唯一性
        doc_id_base = f"upload_{int(time.time())}"  #int(time.time())：获取当前时间戳（整数），确保唯一性
        ids = [f"{doc_id_base}_{i}"  for i in range(len(document_chunks))]  #列表推导式：为每个文档块生成唯一ID
        chroma_collection.add_texts(  #chroma_collection.add_texts向量数据库添加文本方法
            texts=document_chunks, #文档文本块列表
            metadatas=metadatas,  #对应的元数据列表
            ids=ids, # 文档唯一标识列表
        ) #自动执行：文本嵌入 → 向量存储 → 索引构建
        #添加文档成功
        logger.info(f"成功添加{len(document_chunks)}个文档块到向量数据库中")
        #返回成功的相应
        return {
            "status": "success",  #操作状态
            "filename": file.filename,
            "chunks":len(document_chunks),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f'文档上传失败:{e}')



#知识库查询端点
if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=8000)
