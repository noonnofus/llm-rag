# RAG를 이용한 최신 정보 검색 기반 경량 챗봇

## 📜 Description
이 리포지토리는 **RAG(Retrieval-Augmented Generation)** 기술을 활용하여 **터미널 기반 챗봇**을 만든 프로젝트입니다. 사용자의 질문이 들어오면, 먼저 **Vector DB(FAISS)**에서 관련 문서를 검색하고, 이를 기반으로 **LLM 모델이 최적의 답변**을 생성합니다.
질문이 문서 없이도 답변 가능한 경우에는 **LLM 단독**으로 응답하며, 필요 시에만 **RAG를 적용해** 외부 자료를 활용합니다.

## 🧠 Code Flow
### 1. 문서/자료를 임베딩 후 벡터 DB에 저장
컴퓨터는 문서를 그대로 읽고 비교할수 없기에, **임베딩하여 컴퓨터가 이해할 수 있도록 벡터화**하여 저장합니다. LLM은 한 번에 처리할 수 있는 최대 토큰 수가 제한되어 있기 때문에, 문서를 약 300자 단위로 분할합니다. 이때 중요한 정보가 분할 경계에서 잘리는 것을 방지하기 위해 **30자 정도 겹치도록** 설정합니다.
```python3
# update_documents.py

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import CharacterTextSplitter

with open("documents/kt_faq_sample.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

# 텍스트 300자 단위로 쪼개기
text_split = CharacterTextSplitter(chunk_size = 300, chunk_overlap = 30)
docs = text_split.create_documents([raw_text])

# 자른 문장을 벡터로 바꾸는 설정
embedding = HuggingFaceEmbeddings(
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
)

# FAISS 벡터 DB 생성 및 저장
db = FAISS.from_documents(docs, embedding)

# 벡터 DB를 로컬에 저장
db.save_local("faiss_kt_faq")
```
### 2. 유저 질문 입력 & 챗봇 실행
사용자 질문을 입력받은 뒤, RAG에 전달하여 적절한 **프롬프트를 생성**하고, 이를 LLM에게 넘겨 **응답을 생성**합니다.
```python3
# script.py

from transformers import AutoTokenizer, AutoModelForCausalLM
from rag import build_prompt_with_rag
import os
from dotenv import load_dotenv
from llm import generate_reponse

load_dotenv()

model_path =  os.getenv("MODEL_PATH") # LLM 모델 경로
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path)

# 유저 질문
usr_input = input("Ask anything: ")

# RAG에 전달
prompt = build_prompt_with_rag(usr_input)

result = generate_reponse(prompt, model, tokenizer)

print(result)
```
### 3. RAG로 관련 문서 검색 및 프롬프트 구성
script.py 파일에서 받은 질문과 가장 **유사한 문서 3개**를 벡터 DB 에서 **검색** 후, 유사도 점수와 함께 가져옵니다. 만약 가져온 자료가 **0.75 이상** 유사도를 보이면, **RAG를 적용**하고 아니라면, LLM이 **단독으로 응답**합니다.
```python3
# rag.py

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

def build_prompt_with_rag(usr_input):
    # 임베딩 모델 설정
    embedding = HuggingFaceEmbeddings(
        model_name = "sentence-transformers/all-MiniLM-L6-v2"
    )

    # 저장된 벡터 DB 가져오기.
    db = FAISS.load_local("faiss_kt_faq", embedding, allow_dangerous_deserialization=True)

    # 질문과 가장 유사한 문서 3개를 벡터 DB에서 검색 (점수 포함)
    retrieved_docs = db.similarity_search_with_score(usr_input, k=3)
    _, top_score = retrieved_docs[0]

    # 유사도가 기준치(0.75) 이하인 경우, 문서 기반 RAG 사용
    if top_score < 0.75:
        print("RAG 사용")
        context = "\n\n".join([doc.page_content for doc, _ in retrieved_docs])
        return f"""### Instruction:
        {usr_input}

        ### Context:
        {context}

        ### Response:"""
    else:
        print("RAG 생략")
        return f"""### Instruction:
        {usr_input}

        ### Response:"""
```
### 4. LLM에 프롬프트 전달 및 응답 생성
rag.py에서 전달한 프롬프트를 받아서 토크나이저로 **토큰화**하고 LLM에 전달하여, 전달받은 LLM은 **이에 맞는 답변을 출력**합니다.
```python3
# llm.py

def generate_reponse(prompt, model, tokenizer):
    # 프롬프트 토큰화
    inputs = tokenizer(prompt, return_tensors="pt")

    # 모델 추론
    outputs = model.generate(
        **inputs,
        max_new_tokens=200,
        do_sample=True,
        top_p=0.95,
        temperature=0.7,
    )

    # 결과 출력
    return tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
```

## 📸 Demo
### 1. 사용자 질문 입력
<img width="1080" height="18" alt="Screenshot 2025-08-02 at 7 35 06 PM" src="https://github.com/user-attachments/assets/925c120b-bc7e-4d4f-adff-3ba7d18e9207" />
<br/>
예시: 


> Ask anything: I would like to change my mobile plan, because I realized that I don't use them all. How can I change my plan?

### 2. RAG를 통한 답변 생성
<img width="921" height="360" alt="Screenshot 2025-08-02 at 7 39 52 PM" src="https://github.com/user-attachments/assets/a928a101-d5d5-4aff-b99f-47cc9000df1e" />
<br/>
예시: 


> Response: You can change your mobile plan through the MyKT app or by contacting the KT customer center. When you run out of data, you can purchase additional data through the MyKT app or website. To check your membership level, open the MyKT app and go to the "Benefits" tab. You can also contact the KT customer center for more information.

## 📦 Installation
```bash
# 해당 리포지토리 클론후 이동
git clone https://github.com/noonnofus/llm-rag.git && cd llm-rag

# 의존성 설치
pip install -r requirements.txt

# RAG 문서 저장을 위한 documents 폴더 생성
mkdir documents
# 문서 파일(.txt 등)을 documents/ 폴더에 추가

# 문서 임베딩 및 벡터 DB 생성 (초기 1회 실행)
python3 update_documents.py

# 원하는 LLM 모델을 루트 폴더에 넣고, 해당 경로를 .env 파일에 설정
# 예시: .env 파일에 아래와 같이 입력
# MODEL_PATH=./tinyllama-lora

# 챗봇 실행
python3 script.py
```
