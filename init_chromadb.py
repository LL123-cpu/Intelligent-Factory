#创建并初始化一个 Chroma 向量数据库，用于存储和检索非结构化的技术文档。

from models import ALI_TONGYI_EMBEDDING_V3
from langchain_chroma import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
import os
def init_chroma():    #用于初始化 Chroma 向量数据库
    #1.创建嵌入模型
    embeddings = DashScopeEmbeddings(
        model =ALI_TONGYI_EMBEDDING_V3,
        dashscope_api_key=os.environ.get("DASHSCOPE_API_KEY")
    )
    #2.创建数据库集合
    chroma_collection =Chroma(
        collection_name="factory_knowledge",  #指定集合名称为 "factory_knowledge"，可理解为一个“表”或“知识库”
        embedding_function=embeddings,
        persist_directory='./chroma_db2'#指定数据库的持久化存储路径。如果该目录不存在，Chroma 会自动创建；如果已存在，则会加载已有数据。
    )
    #3.添加文档(测试数据) documents,metadatas,ids一一对应
    #定义一个字符串列表 document，包含6条模拟的技术文档片段。这些是系统启动时预加载的示例数据。
    document = [
        "激光焊接温度标准：385.5±2°C，适用于电池模组焊接",
        "电芯封装真空度要求：≤0.01Pa，保持时间>30s",
        "F0012故障解决方案：检查保护气体纯度，校准聚焦镜位置",
        "液压系统压力测试标准：35.0±0.5MPa，保压5分钟",
        "SMT贴片工艺要求：锡膏厚度0.12±0.01mm，贴片精度±0.025mm",
        "激光焊接机：电源为 380V/50HZ，额定功率 120KW，焊接重复精度≤±0.01mm，整机重量 5.5T，机身尺寸 L5100W3000H2600mm"
    ]     #这些是模拟的技术文档片段，涵盖标准、规格、故障处理等
    #定义一个元数据（metadata）列表 metadata。列表中的每个字典与 document 列表中的对应条目一一匹配
    metadata = [   #每条文档都附带结构化元数据，用于后续权限控制、租户隔离、类型过滤等
        {"tenant_id": "tenant_A", "plant_id": "plant_A1", "doc_type": "standard", "access_level": "工程师"},
        {"tenant_id": "tenant_A", "plant_id": "plant_A1", "doc_type": "spec", "access_level": "专家"},
        {"tenant_id": "tenant_A", "plant_id": "plant_A1", "doc_type": "solution", "access_level": "操作员"},
        {"tenant_id": "tenant_B", "plant_id": "plant_B1", "doc_type": "standard", "access_level": "工程师"},
        {"tenant_id": "tenant_C", "plant_id": "plant_C1", "doc_type": "spec", "access_level": "专家"},
        {"tenant_id": "tenant_A", "plant_id": "plant_A1", "doc_type": "spec", "access_level": "专家"}
    ]  #tenant_id：租户标识（多租户支持）   plant_id：工厂/产线标识   doc_type：文档类型（如标准、规格、解决方案）   access_level：访问权限级别（如工程师、专家、操作员）
    #为每条文档分配一个唯一的字符串ID。这对于后续精确更新、删除或检索特定文档至关重要
    ids = ['doc1', 'doc2', 'doc3', 'doc4', 'doc5', 'doc6']  #每条文档分配一个唯一 ID，便于后续更新、删除或精确检索
    #调用 Chroma 对象的 add_texts 方法，将准备好的文本、元数据和ID批量添加到向量数据库中。Chroma 会自动使用 embedding_function 将每条文本转换为向量并存储。
    chroma_collection.add_texts(   
        texts=document,
        metadatas=metadata,
        ids=ids,
    )
    return chroma_collection
if __name__ == '__main__':
    chroma = init_chroma()
    print(chroma._client.get_collection("factory_knowledge"))

