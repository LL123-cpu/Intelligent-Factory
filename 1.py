import dashscope
from dashscope import TextEmbedding

# 替换为你的真实 Key
dashscope.api_key = "sk-c7ae23b7f5484812bb85becf39cd57ae"

try:
    response = TextEmbedding.call(
        model="text-embedding-v3",
        input="测试连接"
    )
    if response.status_code == 200:
        print("✅ API Key 有效，连接成功！")
        print(f"向量维度: {len(response.output['embeddings'][0]['embedding'])}")
    else:
        print(f"❌ API 请求失败: {response.code} - {response.message}")
except Exception as e:
    print(f"❌ 发生异常: {e}")