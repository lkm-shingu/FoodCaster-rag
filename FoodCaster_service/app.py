import json
from pathlib import Path
from flask import Flask, jsonify, render_template, request
from google import genai

from config import DATA_DIR, GEMINI_API_KEY, INDEX_PATH, MIN_SIMILARITY, REJECTION_MESSAGE, TOP_K
from retrieval_service import filter_results_by_similarity, retrieve_docs_by_embedding
from llm_service import generate_answer

if not GEMINI_API_KEY:
    raise RuntimeError(".env 파일에 GEMINI_API_KEY가 설정되어 있지 않습니다.")

BASE_DIR = Path(__file__).resolve().parent
found_html = next(BASE_DIR.parent.rglob("index.html"), None)
TEMPLATE_DIR = found_html.parent if found_html else BASE_DIR

app = Flask(__name__, template_folder=str(TEMPLATE_DIR))
client = genai.Client(api_key=GEMINI_API_KEY)


def load_or_create_index():
    # 정제된 K-FIND 900건 벡터 인덱스 로드
    temp_path = DATA_DIR / "embedding_index_temp.json"
    target_path = INDEX_PATH if INDEX_PATH.exists() else temp_path

    if target_path.exists():
        with open(target_path, "r", encoding="utf-8") as file:
            saved_index = json.load(file)
        print(f"🎉 기존 임베딩 인덱스 로드 완료 ({len(saved_index):,}건) -> 파일: {target_path.name}")
        return saved_index

    raise FileNotFoundError(
        f"임베딩 인덱스 파일이 없습니다. ({INDEX_PATH.name} 또는 {temp_path.name} 확인 필요)"
    )


doc_index = load_or_create_index()


def build_reference_context(filtered_results):
    # 검색·임베딩용 요약 문장 / 오차 없는 수치 계산용 데이터
    blocks = []
    for idx, item in enumerate(filtered_results, start=1):
        doc = item["document"]
        blocks.append(
            f"[문서 {idx}] (유사도: {item['similarity']:.4f})\n"
            f"- 식품코드: {doc.get('id', '')}\n"
            f"- 제품명: {doc.get('title', '')}\n"
            f"- 브랜드: {doc.get('brand', '')}\n"
            f"- 분류: {doc.get('category', '')}\n"
            f"- 영양정보: {doc.get('content', '')}"
        )
    return "\n\n".join(blocks)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "indexed_documents": len(doc_index)
    })


@app.route("/api/chat", methods=["POST"])
@app.route("/api/ask", methods=["POST"])
def chat():
    payload = request.get_json(silent=True) or {}
    question = (payload.get("question") or "").strip()

    if not question:
        return jsonify({"error": "질문을 입력해 주세요."}), 400

    try:
        # 2단계 하이브리드 검색, 429 폴백, 영양 조건·키워드 1차 필터링 후 코사인 유사도 정렬 (API 한도 초과 시 키워드 점수로 자동 전환)
        retrieved = retrieve_docs_by_embedding(client, doc_index, question, TOP_K)

        # 환각 방지. 유사도가 기준치(MIN_SIMILARITY) 미만이면 수치 추측을 막고 거절 문구 반환
        filtered = filter_results_by_similarity(retrieved, MIN_SIMILARITY)

        if not filtered:
            return jsonify({
                "question": question,
                "answer": REJECTION_MESSAGE,
                "sources": []
            })

        reference_context = build_reference_context(filtered)
        answer = generate_answer(client, question, reference_context)

        sources = []
        for item in filtered:
            doc = item["document"]
            sim_val = round(float(item["similarity"]), 4)
            sources.append({
                "id": doc.get("id", ""),
                "title": doc.get("title", ""),
                "brand": doc.get("brand", ""),
                "category": doc.get("category", ""),
                "similarity": sim_val,
                "score": sim_val,
                "nutrients": doc.get("nutrients", {})
            })

        return jsonify({
            "question": question,
            "answer": answer,
            "sources": sources
        })
    except Exception as error:
        print(f"[에러 발생] {error}")
        return jsonify({"error": f"답변 생성 중 오류가 발생했습니다: {str(error)}"}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)