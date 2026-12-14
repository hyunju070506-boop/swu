@st.cache_data
def load_data():
    import os
    store_file = "final_store_scores-v2.csv" if os.path.exists("final_store_scores-v2.csv") else "final_store_scores.csv"
    review_file = "reviews_scored-v2.csv" if os.path.exists("reviews_scored-v2.csv") else "reviews_scored.csv"
    
    stores = pd.read_csv(store_file)
    reviews = pd.read_csv(review_file)

    # 구버전 CSV일 경우 누락된 컬럼 자동 계산 및 가상 비교군 추가
    if '데이터유형' not in stores.columns:
        stores['데이터유형'] = '실제 수집 데이터'
    if '진정성리뷰비율' not in stores.columns:
        if 'trust_weight' in reviews.columns:
            auth_map = reviews.groupby('정규화_가게명')['trust_weight'].apply(lambda x: (x > 1.0).mean() * 100)
            stores['진정성리뷰비율'] = stores['상호명'].map(auth_map).fillna(20.0)
        else:
            stores['진정성리뷰비율'] = 20.0
    if '의심리뷰비율' not in stores.columns:
        stores['의심리뷰비율'] = 10.0
    if '진정성지수' not in stores.columns:
        stores['진정성지수'] = (75 + (stores['진정성리뷰비율'] * 0.45) - (stores['의심리뷰비율'] * 0.65)).clip(35, 99).round(1)
    if 'is_authentic' not in reviews.columns:
        reviews['is_authentic'] = reviews['trust_weight'] > 1.0
    if 'is_suspicious' not in reviews.columns:
        reviews['is_suspicious'] = reviews['trust_weight'] < 0.7

    return stores, reviews
**로 조절합니다.
                - 결과적으로 대가성 리뷰나 단문 어뷰징이 대량 유입되더라도 가중치가 `0.15 ~ 0.65` 수준으로 억제되어, **실제 단골들의 상세 후기(가중치 `1.15 ~ 1.25`)가 식당의 진짜 평점을 주도**하게 됩니다.
                """)
