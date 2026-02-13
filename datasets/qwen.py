import requests
from prompt import easy_prompt_v3
import ast

url = "https://openai.qiniu.com/v1/chat/completions"
headers = {
    "Authorization": "sk-6fe3707a71173e3f6cf313bb843ff1b06963ce85fb062b325bbd409dc10a1059",
    "Content-Type": "application/json"
}

inputs = easy_prompt_v3.format("the left man")
payload = {
    "stream": False,
    "model": "deepseek-v3",
    "messages": [
        {
            "role": "user",
            "content": inputs
        }
    ]
}

response = requests.post(url, json=payload, headers=headers).json()
content = ast.literal_eval(response['choices'][0]['message']['content'])
print(content)