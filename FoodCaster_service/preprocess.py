import json
import re
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
EXCEL_PATH = DATA_DIR / "K-FIND 가공식품 DB.xlsx"
OUTPUT_PATH = DATA_DIR / "food_docs.json"

TARGET_COUNT = 1000

MAJOR_BRANDS = [
    "CJ", "씨제이", "오뚜기", "농심", "삼양", "팔도", "하림", "동원", "풀무원", "대상", "청정원",
    "비비고", "햇반", "고메", "스팸", "롯데", "해태", "오리온", "크라운", "빙그레", "매일",
    "서울우유", "남양", "연세", "파리바게뜨", "뚜레쥬르", "던킨", "배스킨라빈스", "스타벅스",
    "투썸", "이디야", "메가", "컴포즈", "빽다방", "공차", "서브웨이", "맥도날드", "버거킹",
    "롯데리아", "맘스터치", "KFC", "교촌", "BHC", "BBQ", "굽네", "네네", "도미노", "피자헛",
    "미스터피자", "GS25", "CU", "세븐일레븐", "이마트24", "피코크", "노브랜드", "곰곰", "프레시지",
    "마이셰프", "아워홈", "신세계푸드", "삼립", "SPC", "코카콜라", "칠성", "펩시", "웅진", "광동"
]


def clean_num(val):
    if pd.isna(val):
        return None
    s = str(val).strip()
    if s in ("", "-", "N/A", "nan", "None", "미검출", "흔적량"):
        return None
    s = re.sub(r"[^0-9.]", "", s)
    try:
        return round(float(s), 2)
    except ValueError:
        return None


def clean_str(val, default=""):
    if pd.isna(val):
        return default
    s = str(val).strip()
    if s in ("", "-", "해당없음", "알수없음", "nan", "None"):
        return default
    return s


def extract_keywords(title, brand, cat_mid, cat_sub):
    raw = f"{title} {brand} {cat_mid} {cat_sub}"
    tokens = re.findall(r"[가-힣a-zA-Z0-9]{2,}", raw)
    seen = set()
    keywords = []
    for t in tokens:
        t_low = t.lower()
        if t_low not in seen:
            seen.add(t_low)
            keywords.append(t)
    return keywords[:15]


def find_col(df, candidates):
    """엑셀 실제 컬럼명 중 후보 리스트와 일치하는 첫 번째 컬럼명 반환"""
    for c in candidates:
        if c in df.columns:
            return c
    return None


def main():
    if not EXCEL_PATH.exists():
        raise FileNotFoundError(f"엑셀 파일을 찾을 수 없습니다: {EXCEL_PATH}")

    print(f"1. 엑셀 파일 로딩 중: {EXCEL_PATH}")
    df = pd.read_excel(EXCEL_PATH)
    print(f"   원본 전체 데이터 수: {len(df):,}건")

    # 실제 엑셀 컬럼명 자동 매핑
    col_code = find_col(df, ["식품코드", "품목제조보고번호", "코드"])
    col_name = find_col(df, ["식품명", "제품명", "품목명"])
    col_brand = find_col(df, ["업체명", "제조사명", "유통업체명", "제조사", "브랜드", "수입업체명"])
    col_cat1 = find_col(df, ["식품대분류명", "대분류"])
    col_cat2 = find_col(df, ["식품중분류명", "중분류"])
    col_cat3 = find_col(df, ["식품소분류명", "소분류"])
    col_base = find_col(df, ["영양성분함량기준량", "기준량"])
    col_weight = find_col(df, ["식품중량", "내용량", "총내용량"])
    col_kcal = find_col(df, ["에너지(kcal)", "열량(kcal)", "에너지"])
    col_protein = find_col(df, ["단백질(g)", "단백질"])
    col_fat = find_col(df, ["지방(g)", "지방"])
    col_carbs = find_col(df, ["탄수화물(g)", "탄수화물"])
    col_sugar = find_col(df, ["당류(g)", "당류"])
    col_fiber = find_col(df, ["식이섬유(g)", "식이섬유"])
    col_sodium = find_col(df, ["나트륨(mg)", "나트륨"])
    col_chol = find_col(df, ["콜레스테롤(mg)", "콜레스테롤"])
    col_sat = find_col(df, ["포화지방산(g)", "포화지방(g)", "포화지방산"])
    col_trans = find_col(df, ["트랜스지방산(g)", "트랜스지방(g)", "트랜스지방산"])

    if not col_name or not col_kcal:
        raise ValueError(f"필수 컬럼(식품명/열량)을 찾을 수 없습니다. 현재 컬럼: {list(df.columns)}")

    # 필수 영양성분 결측치 제거 및 중복 제품명 정리
    required_cols = [c for c in [col_name, col_kcal, col_protein, col_carbs, col_fat] if c]
    df = df.dropna(subset=required_cols)
    df["식품명_정제"] = df[col_name].astype(str).str.strip()
    df = df.drop_duplicates(subset=["식품명_정제"], keep="first")

    # 브랜드 시리즈 안전 추출 (업체명 컬럼이 없어도 식품명에서 브랜드 탐지)
    brand_series = df[col_brand].fillna("").astype(str) if col_brand else pd.Series([""] * len(df), index=df.index)

    brand_pattern = "|".join(re.escape(b) for b in MAJOR_BRANDS)
    is_major = (
        brand_series.str.contains(brand_pattern, case=False, regex=True)
        | df["식품명_정제"].str.contains(brand_pattern, case=False, regex=True)
    )

    df_major = df[is_major]
    df_other = df[~is_major]

    # 주요 브랜드에서 최대 1,000건 우선 추출
    n_major = min(TARGET_COUNT, len(df_major))
    sampled_major = df_major.sample(n=n_major, random_state=42)

    n_remain = TARGET_COUNT - len(sampled_major)
    if n_remain > 0 and len(df_other) > 0:
        sampled_other = df_other.sample(n=min(n_remain, len(df_other)), random_state=42)
        final_df = pd.concat([sampled_major, sampled_other], ignore_index=True)
    else:
        final_df = sampled_major.reset_index(drop=True)

    print(f"2. 최종 추출 완료: {len(final_df):,}건 (주요 브랜드 우선 선별)")

    documents = []
    for idx, row in final_df.iterrows():
        code = clean_str(row[col_code], f"FOOD_{idx+1:04d}") if col_code else f"FOOD_{idx+1:04d}"
        title = clean_str(row["식품명_정제"])

        # 업체명 컬럼이 없거나 비어 있으면 제품명 앞단어/주요 브랜드에서 자동 추출
        brand = clean_str(row[col_brand]) if col_brand else ""
        if not brand:
            matched_b = next((b for b in MAJOR_BRANDS if b.lower() in title.lower()), "")
            brand = matched_b if matched_b else "식약처 등록식품"

        cat_large = clean_str(row[col_cat1]) if col_cat1 else ""
        cat_mid = clean_str(row[col_cat2]) if col_cat2 else ""
        cat_sub = clean_str(row[col_cat3]) if col_cat3 else ""
        category = " > ".join([c for c in [cat_large, cat_mid, cat_sub] if c])

        base_amt = clean_str(row[col_base], "100g") if col_base else "100g"
        weight = clean_str(row[col_weight]) if col_weight else ""

        kcal = clean_num(row[col_kcal]) if col_kcal else None
        protein = clean_num(row[col_protein]) if col_protein else None
        fat = clean_num(row[col_fat]) if col_fat else None
        carbs = clean_num(row[col_carbs]) if col_carbs else None
        sugar = clean_num(row[col_sugar]) if col_sugar else None
        fiber = clean_num(row[col_fiber]) if col_fiber else None
        sodium = clean_num(row[col_sodium]) if col_sodium else None
        chol = clean_num(row[col_chol]) if col_chol else None
        sat_fat = clean_num(row[col_sat]) if col_sat else None
        trans_fat = clean_num(row[col_trans]) if col_trans else None

        nut_parts = [f"기준량 {base_amt}"]
        if weight:
            nut_parts.append(f"총 내용량 {weight}")
        if kcal is not None:
            nut_parts.append(f"열량 {kcal}kcal")
        if carbs is not None:
            nut_parts.append(f"탄수화물 {carbs}g")
        if protein is not None:
            nut_parts.append(f"단백질 {protein}g")
        if fat is not None:
            nut_parts.append(f"지방 {fat}g")
        if sugar is not None:
            nut_parts.append(f"당류 {sugar}g")
        if sodium is not None:
            nut_parts.append(f"나트륨 {sodium}mg")
        if fiber is not None:
            nut_parts.append(f"식이섬유 {fiber}g")
        if sat_fat is not None:
            nut_parts.append(f"포화지방 {sat_fat}g")
        if trans_fat is not None:
            nut_parts.append(f"트랜스지방 {trans_fat}g")
        if chol is not None:
            nut_parts.append(f"콜레스테롤 {chol}mg")

        content = (
            f"제품명: {title} | 제조사/브랜드: {brand} | 분류: {category} | "
            f"영양성분({', '.join(nut_parts)})"
        )

        documents.append({
            "id": code,
            "title": title,
            "brand": brand,
            "category": category,
            "source": f"식약처 K-FIND DB ({brand})",
            "keywords": extract_keywords(title, brand, cat_mid, cat_sub),
            "nutrients": {
                "base_amount": base_amt,
                "weight": weight,
                "kcal": kcal,
                "carbs": carbs,
                "protein": protein,
                "fat": fat,
                "sugar": sugar,
                "sodium": sodium
            },
            "content": content
        })

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(documents, f, ensure_ascii=False, indent=2)

    print(f"3. 저장 완료! -> {OUTPUT_PATH} (총 {len(documents):,}건)")


if __name__ == "__main__":
    main()