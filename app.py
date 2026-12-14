import os
import streamlit as st
import pandas as pd
import numpy as np
import folium
from streamlit_folium import st_folium

st.set_page_config(page_title="진짜 맛집 지도 판독기", page_icon="🗺️", layout="centered")

@st.cache_data
def load_data():
    store_file = "final_store_scores-v2.csv" if os.path.exists("final_store_scores-v2.csv") else "final_store_scores.csv"
    review_file = "reviews_scored-v2.csv" if os.path.exists("reviews_scored-v2.csv") else "reviews_scored.csv"

    stores = pd.read_csv(store_file)
    reviews = pd.read_csv(review_file)

    # 구버전 CSV일 경우 누락된 컬럼 자동 보완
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

df, reviews_df = load_data()

# 공릉동 795건 빅데이터 분석과 동일한 다차원 가중치 산출 엔진
def evaluate_review_mechanism(text, rating=5.0):
    text = str(text).strip()
    base_weight = 1.00
    weight = base_weight
    steps = [{"단계": "0. 기본 신뢰도 가중치", "탐지 근거": "초기 기준값", "가중치 변동": "1.00", "누적 가중치": 1.00}]
    penalty_count = 0
    bonus_count = 0

    # [감점 1] 대가성/리뷰이벤트 직접 언급 (-0.40)
    event_kw = ['리뷰이벤트', '리뷰 이벤트', '음료쿠폰', '고로케도 줘', '메밀전병', '꿔이', '#협찬', '제공받아', '서비스로 주신', '이벤트 참여', '리뷰로 받는', '영수증']
    hit_event = [k for k in event_kw if k in text]
    if hit_event:
        weight -= 0.40
        penalty_count += 1
        steps.append({"단계": "1. 대가성·이벤트 탐지", "탐지 근거": f"키워드 감지 ({', '.join(hit_event)})", "가중치 변동": "-0.40", "누적 가중치": round(weight, 2)})

    # [감점 2] 홍보성 해시태그 과다 및 체험단·블로그 문체 (-0.35)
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
            reason_detail.append(f"홍보문체({', '.join(hit_promo)})")
        steps.append({"단계": "2. 광고·체험단 패턴", "탐지 근거": " + ".join(reason_detail), "가중치 변동": "-0.35", "누적 가중치": round(weight, 2)})

    # [감점 3] 정보량 부족 단문 (-0.30 / -0.15)
    revisit_kw = ['재방문', '단골', '또간집', '또왔어요', '또 왔어요', 'n번째', '세번째', '다섯 번째', '여러번', '항상 방문', '자주 오', '또 오고']
    has_revisit = any(k in text for k in revisit_kw)
    if len(text) < 20:
        weight -= 0.30
        penalty_count += 1
        steps.append({"단계": "3. 텍스트 정보량 검증", "탐지 근거": f"20자 미만 단문 ({len(text)}자)", "가중치 변동": "-0.30", "누적 가중치": round(weight, 2)})
    elif len(text) < 35 and not has_revisit:
        weight -= 0.15
        penalty_count += 1
        steps.append({"단계": "3. 텍스트 정보량 검증", "탐지 근거": f"35자 미만 짧은 후기 ({len(text)}자)", "가중치 변동": "-0.15", "누적 가중치": round(weight, 2)})

    # [감점 4] 고평점-불만 내용 불일치 (-0.25)
    complaint_kw = ['맘상을 당하고', '늦장', '질겨요', '아쉬웠', '비추천', '아기의자는 없어요', '조금 어렵지만', '큰게 아쉽고', '뱉었습니다', '불친절', '식어서']
    hit_complaint = [k for k in complaint_kw if k in text]
    if rating >= 4.5 and hit_complaint:
        weight -= 0.25
        penalty_count += 1
        steps.append({"단계": "4. 별점-감성 불일치", "탐지 근거": f"고평점({rating}점) 내 부정어({', '.join(hit_complaint)})", "가중치 변동": "-0.25", "누적 가중치": round(weight, 2)})

    # [가점 1] 재방문/단골 인증 (+0.20)
    if has_revisit:
        weight += 0.20
        bonus_count += 1
        hit_rev = [k for k in revisit_kw if k in text]
        steps.append({"단계": "5. 재방문 진정성 가점", "탐지 근거": f"실방문·재방문 표현 ({', '.join(hit_rev)})", "가중치 변동": "+0.20", "누적 가중치": round(weight, 2)})

    # [가점 2] 90자 이상 상세 실경험 서술 (+0.15)
    if len(text) >= 90 and penalty_count == 0:
        weight += 0.15
        bonus_count += 1
        steps.append({"단계": "6. 고밀도 경험 서술 가점", "탐지 근거": f"90자 이상 구체적 경험 ({len(text)}자)", "가중치 변동": "+0.15", "누적 가중치": round(weight, 2)})

    final_weight = float(np.clip(weight, 0.15, 1.25))
    if round(weight, 2) != round(final_weight, 2):
        steps.append({"단계": "최종 상·하한 보정", "탐지 근거": "가중치 허용 범위 [0.15 ~ 1.25] 적용", "가중치 변동": "보정", "누적 가중치": round(final_weight, 2)})

    return final_weight, steps, penalty_count, bonus_count

st.title("🗺️ AI 진짜 맛집 지도 (True Score)")
st.caption("공릉동 실제 리뷰 795건 빅데이터 기반 · 다차원 가중치 모델 & 어뷰징 필터링 프로토타입")

tab1, tab2, tab3 = st.tabs(["📍 인터랙티브 맛집 지도", "📑 식당별 리뷰 진정성 검증", "🔍 실시간 가중치 판독 메커니즘"])

with tab1:
    filter_type = st.radio(
        "표시 대상 선택",
        ["전체 보기 (실제 15곳 + 가상 비교군 1곳)", "실제 수집 식당만 보기 (15곳)"],
        horizontal=True
    )
    filtered_df = df if "전체" in filter_type else df[df['데이터유형'] == '실제 수집 데이터']

    map_df = filtered_df.dropna(subset=['위도', '경도']).head(50)

    if not map_df.empty:
        center_lat = map_df['위도'].mean()
        center_lon = map_df['경도'].mean()

        m = folium.Map(location=[center_lat, center_lon], zoom_start=15)

        for _, row in map_df.iterrows():
            auth_score = row.get('진정성지수', 75.0)
            if auth_score >= 70:
                pin_color = "green"
                grade_label = "우수 (단골·상세후기 중심)"
            elif auth_score >= 50:
                pin_color = "orange"
                grade_label = "보통 (이벤트·단문 일부 혼재)"
            else:
                pin_color = "red"
                grade_label = "주의 (홍보·단문 비중 높음)"

            popup_html = f"""
            <div style="width:240px; font-family:sans-serif;">
                <b>{row['상호명']}</b><br>
                <span style="color:gray; font-size:12px;">{row.get('상권업종중분류명', '음식점')} | 수집 {int(row['총수집리뷰수'])}건</span><hr style="margin:5px 0;">
                기존 단순 별점: <b>{row['raw_rating']:.2f}점</b><br>
                AI 보정 평점: <b>{row['true_score']:.2f}점</b> (격차 -{row['rating_gap']:.2f})<br>
                리뷰 진정성 지수: <b style="color:{pin_color};">{auth_score:.1f}점 / 100점</b><br>
                <span style="font-size:11px;">판정: {grade_label}</span>
            </div>
            """
            folium.Marker(
                location=[row['위도'], row['경도']],
                popup=folium.Popup(popup_html, max_width=260),
                tooltip=f"{row['상호명']} | 진정성 {auth_score:.1f}점",
                icon=folium.Icon(color=pin_color, icon="cutlery", prefix="fa")
            ).add_to(m)

        st.info("🟢 초록(70점↑): 진정성 우수 / 🟠 주황(50~69점): 보통 / 🔴 빨강(50점↓): 홍보·단문 비중 높음 (핀 클릭 시 상세 정보)")
        st_folium(m, width=700, height=450)

    st.subheader("📋 공릉동 식당별 리뷰 진정성 & AI 보정 평점 비교표")
    display_cols = ['상호명', '상권업종중분류명', '총수집리뷰수', 'raw_rating', 'true_score', '진정성지수', '진정성리뷰비율', '의심리뷰비율']
    st.dataframe(
        filtered_df[display_cols]
        .rename(columns={
            '상권업종중분류명': '업종',
            '총수집리뷰수': '수집건수',
            'raw_rating': '기존별점',
            'true_score': 'AI보정평점',
            '진정성지수': '진정성지수(100)',
            '진정성리뷰비율': '단골·상세(%)',
            '의심리뷰비율': '단문·홍보(%)'
        })
        .sort_values(by='진정성지수(100)', ascending=False)
        .style.format({
            '기존별점': '{:.2f}',
            'AI보정평점': '{:.2f}',
            '진정성지수(100)': '{:.1f}',
            '단골·상세(%)': '{:.1f}%',
            '단문·홍보(%)': '{:.1f}%'
        }),
        use_container_width=True
    )

with tab2:
    st.subheader("📑 식당별 실제 수집 리뷰 & AI 가중치 상세 검증")
    selected_store = st.selectbox("검증할 식당을 선택하세요", df.sort_values(by='진정성지수', ascending=False)['상호명'].tolist())
    store_info = df[df['상호명'] == selected_store].iloc[0]
    store_reviews = reviews_df[reviews_df['정규화_가게명'] == selected_store].copy()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("리뷰 진정성 지수", f"{store_info['진정성지수']:.1f}점")
    col2.metric("기존 단순 별점", f"{store_info['raw_rating']:.2f}점")
    col3.metric("AI 보정 평점", f"{store_info['true_score']:.2f}점", delta=f"{store_info['true_score'] - store_info['raw_rating']:+.2f}")
    col4.metric("단골·상세 후기 비율", f"{store_info['진정성리뷰비율']:.1f}%")

    filter_mode = st.radio(
        "리뷰 필터링",
        ["전체 리뷰 보기", "🛡️ 단골·상세 진정성 리뷰만 보기", "🚨 단문·홍보·불일치 의심 리뷰만 보기"],
        horizontal=True
    )
    if "단골·상세" in filter_mode:
        store_reviews = store_reviews[store_reviews['is_authentic'] == True]
    elif "의심 리뷰" in filter_mode:
        store_reviews = store_reviews[store_reviews['is_suspicious'] == True]

    st.caption(f"표시 중인 리뷰: {len(store_reviews)}건 (전체 {int(store_info['총수집리뷰수'])}건 중)")
    st.dataframe(
        store_reviews[['리뷰_별점', 'trust_weight', '판독사유', '리뷰_내용']]
        .rename(columns={'리뷰_별점': '원본별점', 'trust_weight': '신뢰도가중치', '판독사유': 'AI 판독 근거', '리뷰_내용': '리뷰 본문'}),
        use_container_width=True,
        height=400
    )

with tab3:
    st.subheader("🔬 빅데이터 기반 리뷰 가중치 산정 & 어뷰징 선별 메커니즘")
    st.markdown("공릉동 실제 리뷰 **795건**에서 도출한 **6가지 언어·행동 피처**를 적용하여, 개별 리뷰가 식당 별점에 미치는 영향력을 실시간으로 시뮬레이션합니다.")

    st.caption("💡 시연용 샘플 문구 바로 넣기:")
    b1, b2, b3 = st.columns(3)
    if b1.button("🚨 영수증 이벤트·해시태그", use_container_width=True):
        st.session_state['sample_text'] = "영수증 리뷰이벤트 참여하면 음료쿠폰 주셔서 남깁니다~ 사장님 친절해요! #공릉맛집 #공릉역맛집 #핫플"
        st.session_state['sample_rating'] = 5.0
    if b2.button("⚠️ 별점-내용 불일치", use_container_width=True):
        st.session_state['sample_text'] = "음식은 괜찮은데 직원이 너무 불친절해서 맘상을 당하고 나왔네요 그래도 별점은 드립니다"
        st.session_state['sample_rating'] = 5.0
    if b3.button("🛡️ 단골 상세 실경험", use_container_width=True):
        st.session_state['sample_text'] = "벌써 세번째 재방문이에요! 대표 메뉴인 차돌숙주짬뽕은 불향이 진하고 숙주가 아삭해서 국물까지 다 비웠습니다. 다음에도 가족들과 또 오고 싶어요."
        st.session_state['sample_rating'] = 5.0

    default_text = st.session_state.get('sample_text', "정말 맛있고 다음번에는 가족들이랑 또 오고 싶어요!")
    default_rating = st.session_state.get('sample_rating', 5.0)

    # 기준 식당 선택 (가상 비교샘플 포함)
    target_store_name = st.selectbox(
        "시뮬레이션 기준 식당 선택 (이 식당에 새 리뷰가 등록된다고 가정)",
        df['상호명'].tolist(),
        index=len(df) - 1  # 기본값: [가상 비교샘플] 공릉 체험단집중 식당
    )
    target_row = df[df['상호명'] == target_store_name].iloc[0]

    col_in1, col_in2 = st.columns([3, 1])
    with col_in1:
        user_review = st.text_area("판독할 리뷰 본문 입력", value=default_text, height=110)
    with col_in2:
        user_rating = st.select_slider("부여된 별점", options=[1.0, 2.0, 3.0, 4.0, 4.5, 5.0], value=default_rating)

    if st.button("⚙️ 다차원 가중치 메커니즘 실행", type="primary", use_container_width=True):
        if user_review.strip() == "":
            st.warning("리뷰 내용을 먼저 입력해 주세요.")
        else:
            final_w, step_logs, p_cnt, b_cnt = evaluate_review_mechanism(user_review, user_rating)
            percentile = (reviews_df['trust_weight'] <= final_w).mean() * 100

            # 기준 식당의 기존 AI 보정 평점에 새 리뷰 1건(가중치 final_w)이 추가되었을 때의 실제 보정 별점 계산
            base_n = float(target_row['총수집리뷰수'])
            base_true = float(target_row['true_score'])
            base_raw = float(target_row['raw_rating'])

            new_raw_avg = (base_raw * base_n + user_rating * 1.0) / (base_n + 1.0)
            new_true_avg = (base_true * base_n + user_rating * final_w) / (base_n + final_w)

            st.divider()
            if final_w < 0.70:
                st.error(f"🚨 **가짜·어뷰징 의심 리뷰 판정** — 평점 반영 비중을 **{int(final_w*100)}%**로 축소합니다.")
            elif final_w > 1.00:
                st.success(f"🛡️ **고신뢰 진성 리뷰 판정** — 평점 반영 비중을 **{int(final_w*100)}%**로 우대 반영합니다.")
            else:
                st.info(f"✅ **일반 정상 리뷰 판정** — 평점 반영 비중 **{int(final_w*100)}%** 적용")

            # 직관적인 3단 핵심 지표 카드
            m1, m2, m3 = st.columns(3)
            m1.metric(
                "리뷰 반영 가중치",
                f"{final_w:.2f}배 (정상 1.0)",
                delta=f"{final_w - 1.00:+.2f} 가감"
            )
            m2.metric(
                "단순 합산 시 식당 별점",
                f"{new_raw_avg:.3f}점",
                delta=f"{new_raw_avg - base_raw:+.3f}점 (기존 {base_raw:.2f}점)",
                delta_color="off"
            )
            m3.metric(
                "AI 판정 후 실제 별점",
                f"{new_true_avg:.3f}점",
                delta=f"{new_true_avg - base_true:+.3f}점 (기존 {base_true:.2f}점)"
            )

            st.caption(f"※ 참고: 공릉동 수집 리뷰 795건 중 신뢰도 상위 {100 - percentile:.1f}% 수준 | 만약 이와 동일한 패턴의 리뷰 20건이 연속 유입될 경우, 단순 별점은 **{(base_raw*base_n + user_rating*20)/(base_n+20):.2f}점**까지 치솟지만 AI 보정 별점은 **{(base_true*base_n + user_rating*final_w*20)/(base_n+final_w*20):.2f}점**으로 방어됩니다.")

            st.markdown("#### 📊 단계별 가중치 산출 과정 (Algorithm Trace)")
            st.table(pd.DataFrame(step_logs))
