import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL_NAME = "gemini-3.5-flash-lite"
EMBEDDING_MODEL_NAME = "gemini-embedding-001"
EMBEDDING_DIM = 768

DATA_DIR = BASE_DIR / "data"
DOC_PATH = DATA_DIR / "food_docs.json"
INDEX_PATH = DATA_DIR / "embedding_index_temp.json"

# 1차 후보군 최대 압축 개수 (전체 1,000건 -> 1차 필터링으로 상위 200건 정예 압축)
MAX_CANDIDATES = 200

# 2차 코사인 유사도 최종 추출 개수 (여러 음식 조합 및 비교를 위해 6개 설정)
TOP_K = 6
MIN_SIMILARITY = 0.45

REJECTION_MESSAGE = (
    "죄송합니다. 현재 푸드캐스터(FoodCaster) 가공식품 영양 데이터베이스(1,000종)에서 "
    "해당 식품의 정확한 영양성분 정보를 찾을 수 없습니다. 정확한 브랜드명이나 제품명으로 다시 질문해 주세요!"
)