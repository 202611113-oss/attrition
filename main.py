import streamlit as st
import pandas as pd
import joblib
import numpy as np

# 페이지 설정
st.set_page_config(page_title="직원 이직 예측 시스템", layout="wide")

st.title("📊 직원 이직 예측 시스템")
st.write("직원 정보를 입력하여 이직 가능성을 예측합니다.")

# 1. 모델 및 스케일러 로드
@st.cache_resource
def load_assets():
    model = joblib.load('attrition_model.pkl')
    scaler = joblib.load('hr_attrition_scaler.pkl')
    return model, scaler

model, scaler = load_assets()

# 2. 사용자 입력 사이드바
st.sidebar.header("직원 정보 입력")
age = st.sidebar.number_input("나이", 18, 60, 30)
monthly_income = st.sidebar.number_input("월급 ($)", 500, 20000, 5000)
distance_from_home = st.sidebar.number_input("출퇴근 거리 (km)", 0, 50, 10)
total_working_years = st.sidebar.number_input("총 경력 (년)", 0, 40, 5)
years_at_company = st.sidebar.number_input("근속 연수 (년)", 0, 40, 2)
job_satisfaction = st.sidebar.selectbox("직무 만족도 (1~4)", [1, 2, 3, 4])
work_life_balance = st.sidebar.selectbox("워라밸 (1~4)", [1, 2, 3, 4])
years_since_last_promotion = st.sidebar.number_input("마지막 승진 후 경과 (년)", 0, 20, 1)
years_in_current_role = st.sidebar.number_input("현 직무 경력 (년)", 0, 20, 1)
overtime = st.sidebar.selectbox("초과 근무 여부", ["No", "Yes"])

# 3. 예측 로직
if st.button("이직 가능성 예측하기"):
    # 입력값 데이터프레임 구성 (기존 모델 학습 시 사용된 컬럼 순서 맞추기)
    # 실제 환경에서는 모델 학습 시의 'X_train2.columns'를 리스트로 저장해두고 사용하는 것이 가장 안전합니다.
    input_data = pd.DataFrame({
        '나이': [age], '월급': [monthly_income], '출퇴근거리': [distance_from_home],
        '총경력': [total_working_years], '근속연수': [years_at_company],
        '직무만족도': [job_satisfaction], '워라밸': [work_life_balance],
        '승진후경과': [years_since_last_promotion], '현직무경력': [years_in_current_role],
        '초과근무_Yes': [1 if overtime == "Yes" else 0]
    })
    
    # 파생 변수 계산
    input_data['경력대비월급'] = input_data['월급'] / (input_data['총경력'] + 1)
    input_data['승진정체여부'] = (input_data['승진후경과'] >= 4).astype(int)
    input_data['장거리통근여부'] = (input_data['출퇴근거리'] >= 10).astype(int) # 예시 임계값
    input_data['직무안정비율'] = input_data['현직무경력'] / (input_data['근속연수'] + 1)
    
    # 예측 수행
    prediction = model.predict(input_data)
    prob = model.predict_proba(input_data)
    
    # 결과 출력
    st.divider()
    if prediction[0] == 1:
        st.error(f"⚠️ 이직 가능성이 높습니다. (확률: {prob[0][1]*100:.1f}%)")
    else:
        st.success(f"✅ 현재 재직 상태를 유지할 가능성이 높습니다. (이직 확률: {prob[0][1]*100:.1f}%)")