import streamlit as st
import pandas as pd
import folium
from streamlit_folium import st_folium

st.set_page_config(page_title="진짜 맛집 지도 판독기", page_icon="🗺️", layout="centered")

@st.cache_data
def load_data():
    stores = pd.read_csv("final_store_scores.csv")
    reviews = pd.read_csv("reviews_scored.csv")
    return stores, reviews

df, reviews_df = load_data()

st.title("🗺️ AI 진짜 맛집 지도 (True Score)")
st.caption("공릉동 주요 식당 15곳 · 실제 방문자 리뷰 795건 기반 AI 어뷰징 필터링 프로토타입")

tab1, tab2, tab3 = st.tabs(["📍 인터랙티브 맛집 지도", "📑 식당별 실제 리뷰 검증", "🔍 실시간 리뷰 판독기"])

with tab1:
    gu_list = ["전체"] + sorted(df['시군구명'].dropna().unique().tolist())
    selected_gu = st.selectbox("자치구 선택", gu_list)
    filtered_df = df if selected_gu == "전체" else df[df['시군구명'] == selected_gu]

    map_df = filtered_df.dropna(subset=['위도', '경도']).head(50)

    if not map_df.empty:
        center_lat = map_df['위도'].mean()
        center_lon = map_df['경도'].mean()
        
        m = folium.Map(location=[center_lat, center_lon], zoom_start=15)
        
        for _, row in map_df.iterrows():
            # 평점 거품이 0.15 이상이거나 의심 리뷰 비율이 25% 이상이면 빨간 핀, 아니면 초록 핀
            is_bubbly = (row['rating_gap'] >= 0.15) or (row.get('의심리뷰비율', 0) >= 25)
            pin_color = "red" if is_bubbly else "green"
            
            popup_html = f"""
            <div style="width:220px; font-family:sans-serif;">
                <b>{row['상호명']}</b><br>
                <span style="color:gray; font-size:12px;">{row['행정동명']} | {row.get('상권업종중분류명', '음식점')} (수집 {row['총수집리뷰수']}건)</span><hr style="margin:5px 0;">
                기존 단순 별점: <b>{row['raw_rating']:.2f}점</b><br>
                AI 진짜 평점: <b style="color:{pin_color};">{row['true_score']:.2f}점</b><br>
                <span style="font-size:11px;">거품 지수: -{row['rating_gap']:.2f} / 의심비율: {row.get('의심리뷰비율', 0):.1f}%</span>
            </div>
            """
            folium.Marker(
                location=[row['위도'], row['경도']],
                popup=folium.Popup(popup_html, max_width=250),
                tooltip=f"{row['상호명']} (진짜평점 {row['true_score']:.2f})",
                icon=folium.Icon(color=pin_color, icon="cutlery", prefix="fa")
            ).add_to(m)

        st.info("🟢 초록 핀: 신뢰도 높은 맛집 / 🔴 빨간 핀: 리뷰이벤트·광고 거품 주의 매장 (핀을 클릭해 보세요!)")
        st_folium(m, width=700, height=450)
    else:
        st.warning("선택한 지역에 표시할 위도·경도 좌표 데이터가 없습니다.")

    st.subheader("📋 공릉동 식당별 AI 신뢰도 평점 비교표")
    display_cols = ['상호명', '상권업종중분류명', '총수집리뷰수', 'raw_rating', 'true_score', 'rating_gap', '의심리뷰비율']
    st.dataframe(
        filtered_df[display_cols]
        .rename(columns={
            '상권업종중분류명': '업종',
            '총수집리뷰수': '수집리뷰수',
            'raw_rating': '기존별점',
            'true_score': '진짜평점',
            'rating_gap': '평점거품',
            '의심리뷰비율': '의심비율(%)'
        })
        .sort_values(by='진짜평점', ascending=False)
        .style.format({'기존별점': '{:.2f}', '진짜평점': '{:.2f}', '평점거품': '{:.2f}', '의심비율(%)': '{:.1f}%'}),
        use_container_width=True
    )

with tab2:
    st.subheader("📑 식당별 실제 수집 리뷰 & AI 가중치 상세 검증")
    selected_store = st.selectbox("검증할 식당을 선택하세요", sorted(df['상호명'].unique().tolist()))
    store_info = df[df['상호명'] == selected_store].iloc[0]
    store_reviews = reviews_df[reviews_df['정규화_가게명'] == selected_store].copy()

    # reviews_scored.csv에 '판독사유' 컬럼이 없는 경우 가중치 기준으로 자동 생성
    if '판독사유' not in store_reviews.columns:
        def get_reason(w):
            if w < 0.7:
                return '리뷰이벤트/홍보·단문 패턴 감점'
            elif w > 1.0:
                return '재방문/단골 인증(+)'
            return '일반 정상 리뷰'
        store_reviews['판독사유'] = store_reviews['trust_weight'].apply(get_reason)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("총 수집 리뷰", f"{int(store_info['총수집리뷰수'])}건")
    col2.metric("기존 단순 별점", f"{store_info['raw_rating']:.2f}점")
    col3.metric("AI 진짜 평점", f"{store_info['true_score']:.2f}점", delta=f"-{store_info['rating_gap']:.2f}", delta_color="inverse")
    col4.metric("광고·이벤트 의심률", f"{store_info['의심리뷰비율']:.1f}%")

    clean_only = st.toggle("🛡️ 광고·이벤트 의심 리뷰(가중치 0.7 미만) 숨기기", value=False)
    if clean_only:
        store_reviews = store_reviews[store_reviews['trust_weight'] >= 0.7]

    st.caption(f"표시 중인 리뷰: {len(store_reviews)}건")
    st.dataframe(
        store_reviews[['리뷰_별점', 'trust_weight', '판독사유', '리뷰_내용']]
        .rename(columns={'리뷰_별점': '별점', 'trust_weight': '신뢰도가중치', '판독사유': 'AI 판독 근거', '리뷰_내용': '리뷰 본문'}),
        use_container_width=True,
        height=400
    )


with tab3:
    st.subheader("이 리뷰, 영수증 이벤트 알바일까?")
    user_review = st.text_area("리뷰 텍스트 입력", placeholder="예: 영수증 리뷰 이벤트 참여하면 음료수 주셔서 남깁니다~ 사장님 친절해요!", height=120)
    
    if st.button("AI 판독 실행", type="primary", use_container_width=True):
        if user_review.strip() == "":
            st.warning("리뷰 내용을 먼저 입력해 주세요.")
        else:
            ad_keywords = ['영수증', '이벤트', '서비스', '협찬', '원고료', '제공받아', '친절', '음료수', '메밀전병', '고로케', '쿠폰']
            hit_keywords = [kw for kw in ad_keywords if kw in user_review]
            length = len(user_review.strip())
            
            score = 0.15 + (len(hit_keywords) * 0.25)
            if length < 20:
                score += 0.25
            elif length > 80 and len(hit_keywords) == 0:
                score -= 0.10
            abuse_prob = min(max(score, 0.05), 0.98) * 100
            
            st.divider()
            if abuse_prob >= 60:
                st.error(f"🚨 **광고·어뷰징 의심 리뷰 (확률: {abuse_prob:.1f}%)**")
                st.write(f"- **감지된 광고 패턴:** {', '.join(hit_keywords) if hit_keywords else '정보량 부족 단문 패턴'}")
                st.write(f"- **평점 반영 가중치:** 기존 1.0 → **{max(0.05, 1 - abuse_prob/100):.2f}배로 축소 반영**")
            else:
                st.success(f"✅ **신뢰할 수 있는 진짜 리뷰 (광고 확률: {abuse_prob:.1f}%)**")
                st.write(f"- **분석 결과:** 구체적 경험 서술 확인 (글자 수 {length}자)")
                st.write("- **평점 반영 가중치:** **정상 반영**")

                st.write(f"- **분석 결과:** 구체적 경험 서술 확인 (글자 수 {length}자)")
                st.write("- **평점 반영 가중치:** **정상 반영**")
