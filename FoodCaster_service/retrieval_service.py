import math
import re
from config import MAX_CANDIDATES
from embedding_service import create_embedding, prepare_question_for_embedding

# 검색 시 불필요한 일반 서술어/조사 제거용 불용어 사전
STOPWORDS = {
    "칼로리", "영양성분", "영양", "성분", "추천", "추천해줘", "알려줘", "얼마야", "몇",
    "먹었는데", "먹으면", "식단", "다이어트", "음식", "식품", "제품", "조합", "비교",
    "해줘", "어때", "좋은", "있는", "없는", "높은", "낮은", "적은", "많은", "것", "거"
}


def cosine_similarity(vector_a, vector_b):
    # 두 임베딩 벡터 간 내적을 벡터 크기의 곱으로 나누어 의미적 유사도(-1~1) 계산
    dot_product = sum(a * b for a, b in zip(vector_a, vector_b))
    magnitude_a = math.sqrt(sum(a * a for a in vector_a))
    magnitude_b = math.sqrt(sum(b * b for b in vector_b))

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0
    return dot_product / (magnitude_a * magnitude_b)


def parse_nutrition_filters(question):
    """질문에서 고단백, 저당, 저나트륨, 저칼로리 의도 감지"""
    filters = {}
    if any(k in question for k in ["고단백", "단백질", "프로틴", "근성장", "벌크업"]):
        filters["high_protein"] = True   # 단백질 >= 10g
    if any(k in question for k in ["저당", "무당", "제로", "당류", "혈당", "당뇨"]):
        filters["low_sugar"] = True      # 당류 <= 5g
    if any(k in question for k in ["저나트륨", "저염", "싱거운", "나트륨"]):
        filters["low_sodium"] = True     # 나트륨 <= 400mg
    if any(k in question for k in ["저칼로리", "다이어트", "가벼운", "살 안", "칼로리 낮"]):
        filters["low_kcal"] = True       # 열량 <= 300kcal
    return filters


def extract_query_keywords(question):
    """질문에서 브랜드·메뉴·재료 핵심 키워드 추출"""
    tokens = re.findall(r"[가-힣a-zA-Z0-9]{2,}", question)
    keywords = []
    for t in tokens:
        # 한국어 조사 제거 후 2글자 이상 의미 단어만 추출
        cleaned = re.sub(r"(이랑|으로|에서|은|는|이|가|을|를|의|랑|과|와|도|만)$", "", t)
        if len(cleaned) >= 2 and cleaned not in STOPWORDS:
            keywords.append(cleaned.lower())
    return list(dict.fromkeys(keywords))


def prefilter_candidates(doc_index, question):
    """
    [하이브리드 검색 1단계: 사전 필터링]
    전체 900건을 모두 벡터 계산하지 않고, 영양 조건 + 브랜드/메뉴 키워드로
    MAX_CANDIDATES(200건) 이하의 정예 후보군을 1차 압축해 속도와 정확도 향상
    """
    nut_filters = parse_nutrition_filters(question)
    keywords = extract_query_keywords(question)

    scored_candidates = []

    for item in doc_index:
        doc = item["document"]
        nutrients = doc.get("nutrients", {})

        # 영양성분 하드 필터링
        if nut_filters.get("high_protein") and (nutrients.get("protein") or 0) < 10.0:
            continue
        if nut_filters.get("low_sugar"):
            sugar = nutrients.get("sugar")
            if sugar is None or sugar > 5.0:
                continue
        if nut_filters.get("low_sodium") and (nutrients.get("sodium") or 9999) > 400.0:
            continue
        if nut_filters.get("low_kcal") and (nutrients.get("kcal") or 9999) > 300.0:
            continue

        # 키워드 매칭 가중치 부여
        score = 0
        brand_lower = doc.get("brand", "").lower()
        title_lower = doc.get("title", "").lower()
        cat_lower = doc.get("category", "").lower()
        doc_kw_lower = " ".join(doc.get("keywords", [])).lower()

        for kw in keywords:
            if kw in brand_lower:
                score += 10
            if kw in title_lower:
                score += 5
            elif kw in cat_lower or kw in doc_kw_lower:
                score += 2

        if keywords and score == 0 and not nut_filters:
            continue

        # 영양 조건 부합도에 따른 보너스 점수 부여
        if nut_filters.get("high_protein"):
            score += min((nutrients.get("protein") or 0) * 0.2, 5)
        if nut_filters.get("low_kcal"):
            score += max(0, (300 - (nutrients.get("kcal") or 300)) * 0.01)

        scored_candidates.append((score, item))

    # 영양 조건과 키워드를 동시에 만족하는 결과가 없으면 다른 키워드 일치 품목으로 완화
    if not scored_candidates and keywords and nut_filters:
        for item in doc_index:
            doc = item["document"]
            title_lower = doc.get("title", "").lower()
            brand_lower = doc.get("brand", "").lower()
            score = sum(10 if kw in brand_lower else (5 if kw in title_lower else 0) for kw in keywords)
            if score > 0:
                scored_candidates.append((score, item))

    if not scored_candidates:
        fallback_pool = doc_index[:MAX_CANDIDATES]
        print(f"[1차 필터링] 키워드/조건 미매칭 -> 기본 풀 {len(fallback_pool):,}건으로 폴백")
        return fallback_pool

    scored_candidates.sort(key=lambda x: x[0], reverse=True)
    candidate_pool = [item for _, item in scored_candidates[:MAX_CANDIDATES]]

    print(
        f"[1차 필터링 완료] 전체 {len(doc_index):,}건 -> {len(candidate_pool):,}건으로 압축 "
        f"(키워드: {keywords}, 영양조건: {list(nut_filters.keys())})"
    )
    return candidate_pool


def retrieve_docs_by_embedding(client, doc_index, question, top_k):
    # 영양 조건·키워드 기반 압축
    candidate_pool = prefilter_candidates(doc_index, question)

    try:
        # 압축된 후보군에 대해서만 코사인 유사도 계산
        question_text = prepare_question_for_embedding(question)
        question_embedding = create_embedding(client, question_text)
        retrieval_result = []

        for idx_item in candidate_pool:
            document = idx_item["document"]
            doc_embedding = idx_item["embedding"]
            similarity = cosine_similarity(question_embedding, doc_embedding)
            retrieval_result.append(
                {"similarity": similarity, "document": document}
            )

        retrieval_result.sort(key=lambda result: result["similarity"], reverse=True)
        return retrieval_result[:top_k]

    except Exception as e:
        # 429 에러 폴백. 무료 임베딩 API 일일 한도 초과 시 서버 중단 없이 1단계 키워드·영양 점수 검색으로 자동 전환
        print(f"⚠️ 임베딩 API 한도 초과 -> 키워드·영양성분 하이브리드 점수로 자동 전환: {e}")
        keywords = extract_query_keywords(question)
        fallback_results = []
        for idx_item in candidate_pool[:top_k]:
            doc = idx_item["document"]
            title_lower = doc.get("title", "").lower()
            brand_lower = doc.get("brand", "").lower()
            matched = sum(1 for kw in keywords if kw in title_lower or kw in brand_lower)
            sim_score = min(0.95, 0.72 + matched * 0.08)
            fallback_results.append({
                "similarity": sim_score,
                "document": doc
            })
        return fallback_results


def filter_results_by_similarity(retrieval_results, min_similarity):
    # 코사인 유사도가 기준치 미만인 문서를 차단해 DB에 없는 음식의 수치 추측 방지
    return [r for r in retrieval_results if r["similarity"] >= min_similarity]