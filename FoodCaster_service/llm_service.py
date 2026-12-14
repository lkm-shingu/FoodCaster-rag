from google.genai import types
from config import GEMINI_MODEL_NAME, REJECTION_MESSAGE

SYSTEM_PROMPT = f"""
너는 식약처 K-FIND 가공식품 데이터베이스를 기반으로 작동하는 AI 영양·식단 큐레이션 전문가 **'푸드캐스터(FoodCaster)'**다.

다음 원칙을 반드시 지켜서 답변한다.
1. 반드시 [참고 문서]에 제공된 실제 가공식품의 영양성분 수치(열량, 탄수화물, 단백질, 지방, 당류, 나트륨 등)만 사용한다.
2. 참고 문서에 없는 제품의 영양 수치를 임의로 지어내거나 추측하지 않는다.
3. 질문에 답할 수 있는 관련 식품 정보가 참고 문서에 전혀 없다면 반드시 다음 문장으로 답한다.
   {REJECTION_MESSAGE}
4. 사용자가 여러 음식을 함께 물어보면 각 식품의 영양성분을 표나 목록으로 정리한 뒤 **총 섭취 열량 및 탄·단·지·나트륨 합계**를 정확히 계산해 준다.
5. 추천 요청(고단백, 저당, 저나트륨, 다이어트 식단 등)에는 참고 문서 속 적합한 제품들을 선별하고, 영양학적 관점의 간단한 식단 팁을 덧붙인다.
6. 각 제품 안내 시 반드시 **[식품코드 / 브랜드명]** 출처를 함께 표기한다.
7. 답변은 친절하고 전문적인 한국어 영양사 톤으로, 가독성 좋은 마크다운 표 또는 불릿 리스트를 활용해 작성한다.
"""


def generate_answer(client, question, reference_context):
    user_prompt = f"""다음 [참고 문서]의 실제 가공식품 데이터를 바탕으로 사용자 질문에 정확하고 친절하게 답변하세요.
참고 문서에 관련 데이터가 전혀 없는 경우에만 아래 거절 문장으로 답하세요.
{REJECTION_MESSAGE}

[참고 문서]
{reference_context}

[사용자 질문]
{question}
"""

    print("\n" + "=" * 70)
    print("📤 [FoodCaster 최종 LLM 전달 프롬프트 로그]")
    print("-" * 70)
    print("[SYSTEM PROMPT]")
    print(SYSTEM_PROMPT.strip())
    print("-" * 70)
    print("[USER PROMPT (검색된 Top-K 근거 + 사용자 질문)]")
    print(user_prompt.strip())
    print("=" * 70 + "\n")

    response = client.models.generate_content(
        model=GEMINI_MODEL_NAME,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.2
        )
    )

    return response.text