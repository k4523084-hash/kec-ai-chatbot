from datetime import datetime, timedelta, timezone
import json
import os
import re
from google import genai
from google.genai import types
import gspread
import numpy as np
import streamlit as st

st.set_page_config(page_title="KEC AI 규정 검색기", page_icon="⚡", layout="centered")

st.markdown(
    """
    <style>
    [data-testid="stMainBlockContainer"] {
        flex-grow: 0 !important;
        padding-top: 2rem !important;
        padding-bottom: 1rem !important;
    }
    h1 {
        font-size: clamp(1.4rem, 3vw, 2.1rem) !important;
        word-break: keep-all;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("⚡ KEC(한국전기설비규정) AI 어시스턴트")
st.caption("1,233페이지 분량의 현행 KEC 원문 및 표 데이터를 기반으로 조항과 기준 수치를 찾아드립니다. (시험 일정·타 규정은 제외)")

# 1. API 키 로드
api_key = ""
try:
    if "GEMINI_API_KEY" in st.secrets:
        api_key = st.secrets["GEMINI_API_KEY"]
except Exception:
    pass

if not api_key:
    api_key = os.environ.get("GEMINI_API_KEY", "")

# 2. 사이드바 설정
with st.sidebar:
    if not api_key:
        st.subheader("🔑 API 키 설정")
        api_key = st.text_input(
            "Gemini API 키를 입력하세요",
            type="password",
            placeholder="발급받은 API 키 붙여넣기",
        )
        st.divider()

    st.header("⚙️ 답변 모드 설정")
    answer_mode = st.radio(
        "답변 방식을 선택하세요",
        ["⚡ 빠른 답변 (기본)", "🔍 정밀 분석 (복합 조항)"],
        index=0,
    )
    st.caption("일반 조항·수치 조회는 '빠른 답변', 여러 단서 조항과 연관 규정 비교가 필요할 때는 '정밀 분석'을 선택하세요.")
    st.divider()

    st.header("💡 사용 안내")
    st.markdown("- 실무 기준, 절연내력 시험전압, 접지, 전선관, ESS 시설 기준 등을 질문해 보세요.\n- 답변 하단의 **[근거 KEC 원문 조항 보기]**를 누르면 실제 규정 조항과 표를 확인할 수 있습니다.")
    st.divider()

    st.subheader("자주 묻는 예시 질문")
    sample_questions = [
        "저압 전로 누설전류 기준 알려줘",
        "22.9kV 다중접지 전로 절연내력 시험전압은?",
        "전기저장장치(ESS) 제어 및 보호장치 기준은?",
    ]
    selected_sample = None
    for sq in sample_questions:
        if st.button(sq, use_container_width=True):
            selected_sample = sq

if not api_key:
    st.info("👈 왼쪽 사이드바에 Gemini API 키를 입력하면 바로 챗봇을 사용할 수 있습니다.")
    st.stop()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 3. 데이터, AI 클라이언트 및 구글 시트 로거 캐싱
@st.cache_resource
def load_resources(key: str):
    client = genai.Client(api_key=key)
    with open(os.path.join(BASE_DIR, "kec_chunks.json"), "r", encoding="utf-8") as f:
        chunks = json.load(f)
    vectors = np.load(os.path.join(BASE_DIR, "kec_vectors.npz"))["vectors"]
    return client, chunks, vectors

@st.cache_resource(ttl=3600)
def get_log_worksheet():
    if "GCP_SERVICE_ACCOUNT_JSON" not in st.secrets:
        return None
    raw_secret = st.secrets["GCP_SERVICE_ACCOUNT_JSON"]
    creds_dict = json.loads(raw_secret) if isinstance(raw_secret, str) else dict(raw_secret)
    gc = gspread.service_account_from_dict(creds_dict)
    return gc.open("KEC_챗봇_사용기록").sheet1

def log_question(question: str, mode_label: str, answer_text: str):
    try:
        ws = get_log_worksheet()
        if ws is None:
            return
        kst = timezone(timedelta(hours=9))
        now_str = datetime.now(kst).strftime("%Y-%m-%d %H:%M:%S")
        summary = (answer_text or "").replace("\n", " ").strip()[:150]
        ws.append_row([now_str, mode_label, question, summary], value_input_option="USER_ENTERED")
    except Exception:
        pass

@st.cache_data(ttl=3600)
def get_candidate_models(_client, prefer_lite: bool = True):
    if prefer_lite:
        base = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-2.5-flash-lite", "gemini-3.8-flash"]
    else:
        base = ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-2.5-flash-lite"]

    candidates = []
    available = []
    try:
        for m in _client.models.list():
            name = m.name.replace("models/", "")
            if "gemini" in name and not any(
                x in name for x in ["embedding", "imagen", "veo", "tts",
