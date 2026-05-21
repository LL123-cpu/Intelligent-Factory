#测试代码编写的文件夹
import tempfile
import os
import pymysql
#delete=False  创建临时文件，设置delete=False  关闭文件后，不自动删除文件
with tempfile.NamedTemporaryFile(delete=False,mode='w+t') as temp_file:
    temp_file.write("需要被其他程序读取的内容")
    file_path = temp_file.name   #保存临时文件路径
    print(f"临时文件路径：",file_path)


#访问读取内容
with open(file_path,'r') as f:
    print(f"读取临时文件内容",f.read())
#实现上传文档到向量数据库 成功
print('上传文档到向量数据库')

#手动删除临时文件
# os.unlink(file_path)
# print("文件已删除")

#使用pymysql对数据库进行操作  #操作数据库的增删改查都可以恢复
from pymysql.cursors import DictCursor   #默认情况下，pymysql 查询结果是以元组（tuple）形式返回的，使用 DictCursor 后，查询结果会以字典形式返回
DB_CONFIG ={
    'host':'127.0.0.1',
    'port':3306,
    'user':'root',
    'password':'123456',
    'database':'factory_kb1',
    'charset':'utf8mb4',
}#创建一个数据库：test_db
#学习pymysql 对mysql数据进行连接和增删改查的操作方法
def main():
    #1.建立连接
    conn = None  #创建连接对象
    try:
        #connect 游标的意思 --- 配置连接mysql 返回一个连接成功对象
        conn = pymysql.connect(**DB_CONFIG)
        print(conn)
        #DictCursor 创建游标对象 让结果以字典方式返回
        with conn.cursor(DictCursor) as cursor:   #---游标对象--字典的形式
            #创建测试表
            # IF NOT EXISTS：如果表不存在才创建，避免重复创建报错。
            #id INT AUTO_INCREMENT PRIMARY KEY： 类型为整数（INT） 自动递增（AUTO_INCREMENT）  作为主键（PRIMARY KEY），唯一标识每条记录
            #name VARCHAR(50) NOT NULL ：   最多 50 个字符的字符串（VARCHAR(50)）    不能为空（NOT NULL），必须提供名字
            #age INT：整数类型，可为空
            #email VARCHAR(100) UNIQUE ：定义字段 email  最多 100 个字符  唯一约束（UNIQUE），不能有两个用户使用相同邮箱。
            #ENGINE=InnoDB  指定表的存储引擎为 InnoDB，它支持事务、外键、行级锁等高级功能（推荐用于大多数应用）
            #DEFAULT CHARSET=utf8mb4  ：设置表的默认字符集为 utf8mb4，这是 MySQL 中真正完整的 UTF-8 实现，支持 emoji（如 😊）和所有 Unicode 字符。
            create_table_sql="""
            CREATE TABLE IF NOT EXISTS users (     
                id INT AUTO_INCREMENT PRIMARY KEY,
                name VARCHAR(50) NOT NULL,
                age INT,
                email VARCHAR(100) UNIQUE
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

            """
            #执行sql语句
            cursor.execute(create_table_sql)
            print("测试表创建成功")
            # #插入数据
            # insert_sql="INSERT INTO users(name,age,email) VALUES(%s,%s,%s)"
            # # 插入单条数据 cursor.execute
            # cursor.execute(insert_sql,('张三',18,'zhangsan@exaple.com'))
            # #插入多条数据  cursor.executemany 执行的方法
            # users =[
            #     ('lisi',19,'lisi@exaple.com'),
            #     ('wangwu',20,'wangwu@exaple.com'),
            #     ('zhaoliu',21,'zhaoliu@exaple.com')
            # ]
            # cursor.executemany(insert_sql,users)
            # #提交事务
            # conn.commit()  #提交事务  必须显式提交，否则数据不会写入数据库
            # print(f'插入成功，影响函数:{cursor.rowcount}')  #cursor.rowcount：返回受影响的行数
            #查询数据
            query_sql="SELECT * FROM users WHERE age > %s"
            cursor.execute(query_sql,(16,))
            conn.commit()
            #获取结果
            all_results = cursor.fetchall()
            print('查询结果：',all_results)

    except Exception as e:
        #回滚事务
        conn.rollback()
        print(f'插入失败：{e}')

    finally:
        #关闭连接
        if conn:
            conn.close()

# # main()
#
# if __name__ == '__main__':
#     main()
import random
from datetime import datetime
from models import get_lc_model_client
from langchain.agents import create_openai_tools_agent, AgentExecutor
from langchain.chains.base import Chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import Tool
llm = get_lc_model_client()
#定义工具函数
def random_number_tool(query:str)->str:
    return str(random.randint(1,100))
def current_time_tool(query:str)->str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
#TOOl 封装
tools = [
    Tool(
        name='random_number',
        func=random_number_tool,
        description='生成1-100的随机整数',
    ),
    Tool(
        name='current_time',
        func=current_time_tool,
        description='返回当前时间',
    ),
]

#编写提示词：要求分步调用工具完成任务，并看到结果
prompt = ChatPromptTemplate.from_messages([
    ('system','你必须分步调用工具完成任务，并把结果拼成最终回答'),
    ('human',"{input}"),
    # MessagesPlaceholder(variable_name='agent_scratchpad'),
    ('placeholder','{agent_scratchpad}')
])

#创建工具链 create_openai_tools_agent
#创建工具链
"""
    llm: ,
    tools: ,
    prompt: ,
    strict: ,
"""

agent = create_openai_tools_agent(llm,tools,prompt)
agent_executor = AgentExecutor(agent=agent,tools=tools,verbose=True,return_intermediate_steps=True)

if __name__ == '__main__':
    result = agent_executor.invoke(
    {'input':'先随机生成一个数字，再乘以2，最后告诉时间'}
)
print(result)
print(result['intermediate_steps'])