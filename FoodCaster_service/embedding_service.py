import time
import json
from google.genai import types
from google.genai.errors import ClientError
from config import EMBEDDING_MODEL_NAME, EMBEDDING_DIM, DATA_DIR

TEMP_INDEX_PATH = DATA_DIR / "embedding_index_temp.json"


def create_embedding(client, text):
    response = client.models.embed_content(
        model=EMBEDDING_MODEL_NAME,
        contents=text,
        config=types.EmbedContentConfig(
            output_dimensionality=EMBEDDING_DIM
        )
    )
    return response.embeddings[0].values


def prepare_doc_for_embedding(doc):
    title = doc.get("title", "")
    brand = doc.get("brand", "")
    category = doc.get("category", "")
    content = doc.get("content", "")
    return f"제품명: {title} | 브랜드: {brand} | 분류: {category}\n영양정보: {content}"


def prepare_question_for_embedding(question):
    return f"식품 영양성분 및 식단 추천 질문: {question}"


def build_embedding_index(client, documents, batch_size=50):
    """
    구글 무료 티어 분당 100개(RPM 100) 제한을 준수하며 안전하게 임베딩 생성 (1,000건 기준 약 9분 소요).
    중간 저장(TEMP_INDEX_PATH)을 지원해 끊겨도 이어서 진행 가능.
    """
    total = len(documents)
    index = []
    start_idx = 0

    if TEMP_INDEX_PATH.exists():
        with open(TEMP_INDEX_PATH, "r", encoding="utf-8") as f:
            index = json.load(f)
        start_idx = len(index)
        print(f"중간 저장된 임베딩 발견! {start_idx:,}건부터 이어서 진행합니다.")

    print(f"총 {total:,}건 식품 데이터 안전 배치 임베딩 시작 (무료 티어 분당 100건 속도 준수, 약 9분 소요)...")

    for start in range(start_idx, total, batch_size):
        end = min(start + batch_size, total)
        batch_docs = documents[start:end]
        batch_texts = [prepare_doc_for_embedding(doc) for doc in batch_docs]

        while True:
            try:
                response = client.models.embed_content(
                    model=EMBEDDING_MODEL_NAME,
                    contents=batch_texts,
                    config=types.EmbedContentConfig(
                        output_dimensionality=EMBEDDING_DIM
                    )
                )
                for doc, emb in zip(batch_docs, response.embeddings):
                    index.append({
                        "id": doc["id"],
                        "embedding": emb.values,
                        "document": doc
                    })

                with open(TEMP_INDEX_PATH, "w", encoding="utf-8") as f:
                    json.dump(index, f, ensure_ascii=False)

                print(f"   ✅ 임베딩 진행률: {end:,} / {total:,}건 완료 ({round(end/total*100, 1)}%)")
                break

            except ClientError as e:
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    print("   ⏳ 무료 티어 분당 한도 도달 -> 62초 대기 후 자동 재시도합니다...")
                    time.sleep(62)
                else:
                    raise

        if end < total:
            time.sleep(35)

    if TEMP_INDEX_PATH.exists():
        TEMP_INDEX_PATH.unlink()

    print("🎉 전체 1,000건 임베딩 인덱스 구축 완료!")
    return index