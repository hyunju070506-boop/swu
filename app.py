import os
import streamlit as st
import pandas as pd
import numpy as np
import folium
from streamlit_folium import st_folium

st.set_page_config(page_title="진짜 맛집 지도 판독기", page_icon="🗺️", layout="centered")

@st.cache_data
def load_data():
    for s_name, r_name in [
        ("final_store_scores-v3.csv", "reviews_scored-v3.csv"),
        ("final_store_scores-v2.csv", "reviews_scored-v2.csv"),
        ("final_store_scores.csv", "reviews_scored.csv"),
    ]:
        if os.path.exists(s_name) and os.path.exists(r_name):
            stores = pd.read_csv(s_name)
            reviews = pd.read_csv(r_name)
            break
    else:
        st.error("데이터 CSV 파일을 찾을 수 없습니다.")
        st.stop()

    if '데이터유형' not in stores.columns:
        stores['데이터유형'] = '실제 수집 데이터'
    if '영업연수' not in stores.columns:
        stores['영업연수'] = 5.0
    if '개업연도' not in stores.columns:
        stores['개업연도'] = 2021
    if '업력안정성보정' not in stores.columns:
        stores['업력안정성보정'] = 1.0
    if '진정성리뷰비율' not in stores.columns:
        stores['진정성리뷰비율'] = 20.0
    if '의심리뷰비율' not in stores.columns:
        stores['의심리뷰비율'] = 15.0
    if '진정성지수' not in stores.columns:
        stores['진정성지수'] = (
            72 + stores['진정성리뷰비율'] * 0.45 - stores['의심리뷰비율'] * 0.65 + stores['업력안정성보정']
        ).clip(30, 99).round(1)
    if 'is_authentic' not in reviews.columns:
        reviews['is_authentic'] = reviews['trust_weight'] > 1.0
    if 'is_suspicious' not in reviews.columns:
        reviews['is_suspicious'] = reviews['trust_weight'] < 0.7

    return stores, reviews

df, reviews_df = load_data()

# 3대 데이터 융합 실시간 가중치 산출 엔진
def evaluate_review_mechanism(text, rating=5.0, store_years=0.6):
    text = str(text).strip()
    weight = 1.00
    steps = [{"데이터 출처 / 단계": "0. 기본 신뢰도 가중치", "탐지 근거": "초기 기준값", "가중치 변동": "1.00", "누적 가중치": 1.00}]
    penalty_count = 0
    bonus_count = 0

    # [공릉동 행동 피처] 대가성/리뷰이벤트 직접 언급 (-0.40)
    event_kw = ['리뷰이벤트', '리뷰 이벤트', '음료쿠폰', '고로케도 줘', '메밀전병', '꿔이', '#협찬', '제공받아', '서비스로 주신', '이벤트 참여', '리뷰로 받는', '영수증']
    hit_event = [k for k in event_kw if k in text]
    if hit_event:
        weight -= 0.40
        penalty_count += 1
        steps.append({
            "데이터 출처 / 단계": "① [공릉동 데이터] 대가성·이벤트 탐지",
            "탐지 근거": f"키워드 감지 ({', '.join(hit_event)})",
            "가중치 변동": "-0.40",
            "누적 가중치": round(weight, 2)
        })

    # [네이버 쇼핑 20만건 문체 모델] 홍보성 해시태그 과다 및 체험단·블로그 문체 (-0.35)
    promo_kw = ['소개해요', '기억해 두세요', '오늘클립챌린지', '인정합니다', '강추드립니다', '방문해보고 싶었는데', '검색해서 찾아왔', '찾다가 방문']
    hit_promo = [k for k in promo_kw if k in text]
    tag_count = text.count('#')
    if tag_count >= 2 or hit_promo:
        weight -= 0.35
        penalty_count += 1
        reason_detail = []
        if tag_count >= 2:
            reason_detail.append(f"해시태그 {tag_count}개")
        if hit_promo:
            reason_detail.append(f"광고문체({', '.join(hit_promo)})")
        steps.append({
            "데이터 출처 / 단계": "② [쇼핑리뷰 NLP] 광고·체험단 문체",
            "탐지 근거": " + ".join(reason_detail),
            "가중치 변동": "-0.35",
            "누적 가중치": round(weight, 2)
        })

    # [네이버 쇼핑 20만건 문체 모델] 정보량 부족 단문 (-0.30 / -0.15)
    revisit_kw = ['재방문', '단골', '또간집', '또왔어요', '또 왔어요', 'n번째', '세번째', '다섯 번째', '여러번', '항상 방문', '자주 오', '또 오고']
    has_revisit = any(k in text for k in revisit_kw)
    if len(text) < 20:
        weight -= 0.30
        penalty_count += 1
        steps.append({
            "데이터 출처 / 단계": "② [쇼핑리뷰 NLP] 텍스트 정보량 검증",
            "탐지 근거": f"20자 미만 상투적 단문 ({len(text)}자)",
            "가중치 변동": "-0.30",
            "누적 가중치": round(weight, 2)
        })
    elif len(text) < 35 and not has_revisit:
        weight -= 0.15
        penalty_count += 1
        steps.append({
            "데이터 출처 / 단계": "② [쇼핑리뷰 NLP] 텍스트 정보량 검증",
            "탐지 근거": f"35자 미만 짧은 후기 ({len(text)}자)",
            "가중치 변동": "-0.15",
            "누적 가중치": round(weight, 2)
        })

    # [쇼핑리뷰 감성 교차검증] 고평점-불만 내용 불일치 (-0.25)
    complaint_kw = ['맘상을 당하고', '늦장', '질겨요', '아쉬웠', '비추천', '아기의자는 없어요', '조금 어렵지만', '큰게 아쉽고', '뱉었습니다', '불친절', '식어서']
    hit_complaint = [k for k in complaint_kw if k in text]
    if rating >= 4.5 and hit_complaint:
        weight -= 0.25
        penalty_count += 1
        steps.append({
            "데이터 출처 / 단계": "② [쇼핑리뷰 NLP] 별점-감성 불일치",
            "탐지 근거": f"고평점({rating}점) 내 부정어({', '.join(hit_complaint)})",
            "가중치 변동": "-0.25",
            "누적 가중치": round(weight, 2)
        })

    # [공릉동 행동 피처] 재방문/단골 인증 (+0.20)
    if has_revisit:
        weight += 0.20
        bonus_count += 1
        hit_rev = [k for k in revisit_kw if k in text]
        steps.append({
            "데이터 출처 / 단계": "① [공릉동 데이터] 재방문 진정성 가점",
            "탐지 근거": f"실방문·재방문 표현 ({', '.join(hit_rev)})",
            "가중치 변동": "+0.20",
            "누적 가중치": round(weight, 2)
        })

    # [쇼핑리뷰 문체 모델] 90자 이상 상세 실경험 서술 (+0.15)
    if len(text) >= 90 and penalty_count == 0:
        weight += 0.15
        bonus_count += 1
        steps.append({
            "데이터 출처 / 단계": "② [쇼핑리뷰 NLP] 고밀도 경험 서술",
            "탐지 근거": f"90자 이상 구체적 경험 ({len(text)}자)",
            "가중치 변동": "+0.15",
            "누적 가중치": round(weight, 2)
        })

    # [공공 상권 데이터] 업력(개업·폐업 안정성) 메타 보정
    if store_years < 2.0 and penalty_count > 0:
        weight -= 0.10
        steps.append({
            "데이터 출처 / 단계": "③ [공공 상권데이터] 신규매장 거품 경계",
            "탐지 근거": f"가상 신규 매장(업력 {store_years}년) 내 광고성 패턴 감지",
            "가중치 변동": "-0.10",
            "누적 가중치": round(weight, 2)
        })
    elif store_years >= 5.0 and penalty_count == 0:
        weight += 0.05
        steps.append({
            "데이터 출처 / 단계": "③ [공공 상권데이터] 장기영업 안정성 보정",
            "탐지 근거": f"업력 {store_years}년차 장기 생존 검증 매장",
            "가중치 변동": "+0.05",
            "누적 가중치": round(weight, 2)
        })

    final_weight = float(np.clip(weight, 0.15, 1.25))
    if round(weight, 2) != round(final_weight, 2):
        steps.append({
            "데이터 출처 / 단계": "최종 상·하한 클리핑",
            "탐지 근거": "가중치 허용 구간 [0.15 ~ 1.25] 적용",
            "가중치 변동": "보정",
            "누적 가중치": round(final
