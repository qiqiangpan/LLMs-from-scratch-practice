import re

text = "Hello, world. This, is a test."

# 以空格分割text 保留空格
# result = re.split(r'(\s)', text)
# print(result) # ['Hello,', ' ', 'world.', ' ', 'This,', ' ', 'is', ' ', 'a', ' ', 'test.']

# 单独拆分出来 以空格、逗号(,)、句号（.）分割text 保留空格、逗号和句号
result = re.split(r'([,.]|\s)', text)
print(result) # ['Hello', ',', '', ' ', 'world', '.', '', ' ', 'This', ',', '', ' ', 'is', ' ', 'a', ' ', 'test', '.', '']

# 只删除空串
# result = [item for item in result if item] # ['Hello', ',', ' ', 'world', '.', ' ', 'This', ',', ' ', 'is', ' ', 'a', ' ', 'test', '.']
# 删除result中的空串和空格
result = [item for item in result if item.strip()] # `.strip()`：把字符串前后的空白（空格、换行、tab）全部去掉。
print(result) # ['Hello', ',', 'world', '.', 'This', ',', 'is', 'a', 'test', '.']

