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

def evaluate_review_mechanism(text, rating=5.0, store_years=0.6):
    text = str(text).strip()
    weight = 1.00
    steps = [{"데이터 출처 / 단계": "0. 기본 신뢰도 가중치", "탐지 근거": "초기 기준값", "가중치 변동": "1.00", "누적 가중치": 1.00}]
    penalty_count = 0
    bonus_count = 0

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

    if len(text) >= 90 and penalty_count == 0:
        weight += 0.15
        bonus_count += 1
        steps.append({
            "데이터 출처 / 단계": "② [쇼핑리뷰 NLP] 고밀도 경험 서술",
            "탐지 근거": f"90자 이상 구체적 경험 ({len(text)}자)",
            "가중치 변동": "+0.15",
            "누적 가중치": round(weight, 2)
        })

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
            "누적 가중치": round(final_weight, 2)
        })

    return final_weight, steps, penalty_count, bonus_count

st.title("🗺️ AI 진짜 맛집 지도 (True Score)")
st.caption("① 네이버 쇼핑 20만건 NLP 감성·문체 + ② 공공 상권 개업·업력 데이터 + ③ 공릉동 실제 리뷰 795건 융합 모델")

tab1, tab2, tab3 = st.tabs(["📍 인터랙티브 맛집 지도", "📑 식당별 리뷰·업력 검증", "🔍 실시간 3중 가중치 판독기"])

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
            <div style="width:250px; font-family:sans-serif;">
                <b>{row['상호명']}</b><br>
                <span style="color:gray; font-size:12px;">{row.get('상권업종중분류명', '음식점')} | 업력 {row['영업연수']}년 ({int(row['개업연도'])}년 개업)</span><hr style="margin:5px 0;">
                기존 단순 별점: <b>{row['raw_rating']:.2f}점</b><br>
                AI 보정 평점: <b>{row['true_score']:.2f}점</b> (격차 -{row['rating_gap']:.2f})<br>
                종합 진정성 지수: <b style="color:{pin_color};">{auth_score:.1f}점 / 100점</b><br>
                <span style="font-size:11px;">상권 업력 보정: {row['업력안정성보정']:+.1f}점 | {grade_label}</span>
            </div>
            """
            folium.Marker(
                location=[row['위도'], row['경도']],
                popup=folium.Popup(popup_html, max_width=270),
                tooltip=f"{row['상호명']} | 진정성 {auth_score:.1f}점 (업력 {row['영업연수']}년)",
                icon=folium.Icon(color=pin_color, icon="cutlery", prefix="fa")
            ).add_to(m)

        st.info("🟢 초록(70점↑): 진정성 우수 / 🟠 주황(50~69점): 보통 / 🔴 빨강(50점↓): 홍보·단문 비중 높음 (핀 클릭 시 상세 정보)")
        st_folium(m, width=700, height=450)

    st.subheader("📋 공릉동 식당별 3중 데이터 융합 평점·진정성 비교표")
    display_cols = ['상호명', '상권업종중분류명', '영업연수', 'raw_rating', 'true_score', '진정성지수', '진정성리뷰비율', '의심리뷰비율']
    st.dataframe(
        filtered_df[display_cols]
        .rename(columns={
            '상권업종중분류명': '업종',
            '영업연수': '업력(년)',
            'raw_rating': '기존별점',
            'true_score': 'AI보정평점',
            '진정성지수': '진정성지수(100)',
            '진정성리뷰비율': '단골·상세(%)',
            '의심리뷰비율': '단문·홍보(%)'
        })
        .sort_values(by='진정성지수(100)', ascending=False)
        .style.format({
            '업력(년)': '{:.1f}',
            '기존별점': '{:.2f}',
            'AI보정평점': '{:.2f}',
            '진정성지수(100)': '{:.1f}',
            '단골·상세(%)': '{:.1f}%',
            '단문·홍보(%)': '{:.1f}%'
        }),
        use_container_width=True
    )

with tab2:
    st.subheader("📑 식당별 실제 수집 리뷰 & 공공 업력 데이터 상세 검증")
    selected_store = st.selectbox("검증할 식당을 선택하세요", df.sort_values(by='진정성지수', ascending=False)['상호명'].tolist())
    store_info = df[df['상호명'] == selected_store].iloc[0]
    store_reviews = reviews_df[reviews_df['정규화_가게명'] == selected_store].copy()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("종합 진정성 지수", f"{store_info['진정성지수']:.1f}점")
    col2.metric("기존 단순 별점", f"{store_info['raw_rating']:.2f}점")
    col3.metric("AI 보정 평점", f"{store_info['true_score']:.2f}점", delta=f"{store_info['true_score'] - store_info['raw_rating']:+.2f}")
    col4.metric("공공데이터 업력", f"{store_info['영업연수']:.1f}년", delta=f"보정 {store_info['업력안정성보정']:+.1f}점")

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
    st.subheader("🔬 3중 빅데이터 융합 리뷰 가중치 판독 메커니즘")
    st.markdown(
        "**① 네이버 쇼핑 20만 건(감성·문체 학습)** + **② 공릉동 리뷰 795건(행동 패턴)** + **③ 공공 상권데이터(개업·업력 안정성)**를 결합해 "
        "가상 테스트 매장에 리뷰가 등록되었을 때의 **가중치 변화와 평점 방어 효과**를 시뮬레이션합니다."
    )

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

    col_in1, col_in2 = st.columns([3, 1])
    with col_in1:
        user_review = st.text_area("판독할 리뷰 본문 입력", value=default_text, height=110)
    with col_in2:
        user_rating = st.select_slider("부여된 별점", options=[1.0, 2.0, 3.0, 4.0, 4.5, 5.0], value=default_rating)

    if st.button("⚙️ 3중 융합 가중치 메커니즘 실행", type="primary", use_container_width=True):
        if user_review.strip() == "":
            st.warning("리뷰 내용을 먼저 입력해 주세요.")
        else:
            sim_years = 0.6
            base_n = 50.0
            base_raw = 4.92
            base_true = 3.58

            final_w, step_logs, p_cnt, b_cnt = evaluate_review_mechanism(user_review, user_rating, sim_years)

            new_raw_avg = (base_raw * base_n + user_rating * 1.0) / (base_n + 1.0)
            new_true_avg = (base_true * base_n + user_rating * final_w) / (base_n + final_w)
            sim_raw_20 = (base_raw * base_n + user_rating * 20.0) / (base_n + 20.0)
            sim_true_20 = (base_true * base_n + user_rating * final_w * 20.0) / (base_n + final_w * 20.0)

            st.divider()
            if final_w < 0.70:
                st.error(f"🚨 **가짜·어뷰징 의심 리뷰 판정** — 평점 반영 비중을 **{int(final_w*100)}%**로 축소합니다.")
            elif final_w > 1.00:
                st.success(f"🛡️ **고신뢰 진성 리뷰 판정** — 평점 반영 비중을 **{int(final_w*100)}%**로 우대 반영합니다.")
            else:
                st.info(f"✅ **일반 정상 리뷰 판정** — 평점 반영 비중 **{int(final_w*100)}%** 적용")

            m1, m2, m3 = st.columns(3)
            m1.metric(
                "리뷰 반영 가중치",
                f"{final_w:.2f}배 (정상 1.0)",
                delta=f"{final_w - 1.00:+.2f} 가감"
            )
            m2.metric(
                "단순 합산 시 가상 별점",
                f"{new_raw_avg:.3f}점",
                delta=f"{new_raw_avg - base_raw:+.3f}점 (기준 {base_raw:.2f}점)",
                delta_color="off"
            )
            m3.metric(
                "AI 판정 후 보정 별점",
                f"{new_true_avg:.3f}점",
                delta=f"{new_true_avg - base_true:+.3f}점 (기준 {base_true:.2f}점)"
            )

            st.info(
                f"📌 **누적 유입 방어 시뮬레이션 (가상 테스트 매장 기준):** "
                f"동일 패턴 리뷰가 20건 연속 등록될 경우, 기존 단순 평균은 **{sim_raw_20:.2f}점**으로 왜곡되지만 "
                f"AI 보정 별점은 **{sim_true_20:.2f}점**으로 방어됩니다."
            )

            st.markdown("#### 📊 단계별 3중 데이터 가중치 산출 과정 (Algorithm Trace)")
            st.table(pd.DataFrame(step_logs))
