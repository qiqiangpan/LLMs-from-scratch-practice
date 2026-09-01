import os
import requests

url = (
    "https://raw.githubusercontent.com/rasbt/"
    "LLMs-from-scratch/main/ch02/01_main-chapter-code/"
    "the-verdict.txt"
)

file_path = "the-verdict.txt"

response = requests.get(url, timeout=30)
response.raise_for_status()
with open(file_path, "wb") as f:
    f.write(response.content)