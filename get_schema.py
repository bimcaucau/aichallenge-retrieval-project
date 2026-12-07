from pymilvus import MilvusClient
client = MilvusClient(uri="http://opencubee_milvus_standalone:19530")
res = client.describe_collection("beit3")
print(res)
