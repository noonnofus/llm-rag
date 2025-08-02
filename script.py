from transformers import AutoTokenizer, AutoModelForCausalLM
from rag import build_prompt_with_rag
import os
from dotenv import load_dotenv
from llm import generate_reponse

load_dotenv()

model_path =  os.getenv("MODEL_PATH")
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path)

usr_input = input("Ask anything: ")

prompt = build_prompt_with_rag(usr_input)

result = generate_reponse(prompt, model, tokenizer)

print(result)