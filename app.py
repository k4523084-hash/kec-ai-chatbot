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
st.caption("현행 KEC 원문 및 표 데이터를 기반으로 조항과 기준 수치를 찾아드립니다. (시험 일정·타 규정 제외)")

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
    st.caption("일반 조항·수치 조회는 '빠른 답변', 복합 조항 비교는 '정밀 분석'을 선택하세요.")
    st.divider()

    st.header("💡 사용 안내")
    st.markdown(
        "- 실무 기준, 절연내력 시험전압, 접지, 전선관, ESS 기준 등을 질문해 보세요.\n"
        "- 하단 **[근거 KEC 원문 조항 보기]**에서 실제 규정 원문을 확인할 수 있습니다."
    )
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

    excluded = ("embedding", "imagen", "veo", "tts", "audio", "live", "computer", "pro")
    candidates = []
    available = []
    try:
        for m in _client.models.list():
            name = m.name.replace("models/", "")
            if "gemini" in name and not any(x in name for x in excluded):
                available.append(name)
    except Exception:
        return base

    if available:
        for b in base:
            if b in available and b not in candidates:
                candidates.append(b)
        others = [n for n in available if n not in candidates]
        if prefer_lite:
            others.sort(key=lambda x: (0 if "lite" in x else 1))
        else:
            others.sort(key=lambda x: (0 if "lite" not in x else 1))
        candidates.extend(others)

    return candidates if candidates else base

client, chunks, vectors = load_resources(api_key)

SYSTEM_PROMPT = """당신은 한국전기설비규정(KEC) 전문 AI 어시스턴트입니다.
반드시 아래 제공된 [참고 KEC 규정]의 내용과 표 수치만을 근거로 정확하게 답변하세요.
1. 근거가 된 KEC 조항 번호와 제목(예: **KEC 132**)을 반드시 명시하되, **원문에 명확히 적힌 항 번호만 표기하고 불확실한 항 번호는 임의로 세어 적지 마세요.**
2. [직전 사용자 질문]이 함께 주어진 경우, 현재 질문이 직전 설비나 주제를 이어서 묻는 후속 질문인지 파악하여 해당 설비와 관련된 규정만 선별해 답하세요. 무관한 설비(예: 전선관 질문에 압력용기 등)는 절대 가져오지 마세요.
3. 특정 설비 규정에 고정 수치(예: 동일 전압 케이블 간 이격거리, 가요전선관 내부 점유율 등)가 명시되어 있지 않은 경우, 그 사실을 먼저 명확히 밝히고 연관 기준이 검색 결과에 있다면 함께 안내하세요.
4. 가독성을 위해 **핵심 기준 수치(전압, 전류, 단면적, 저항값, 거리, 시간 등), 조항 번호, 중요한 예외·단서 조건(**다만, ~인 경우**)**은 반드시 굵은 글씨(`**강조**`)로 진하게 표시하세요.
5. 제공된 규정 내용에 없는 사항은 추측하지 말고, '제공된 KEC 규정 데이터에서 해당 내용을 찾을 수 없습니다'라고 답하세요."""

# [개선 1] 구어체·현장용어·영문약어 확장 및 후속질문 맥락 보정
SYNONYM_MAP = {
    "ess": "ESS 전기저장장치 이차전지",
    "ecc": "ECC 등전위본딩도체 보호도체 접지",
    "조가용선": "조가용선 조가선 가공전선",
    "크레인": "크레인 호이스트 이동기중기 시설",
    "집": "주택 주거용 옥내배선",
    "가정집": "주택 주거용 옥내배선",
    "누전차단기": "누전차단기 지락차단장치",
    "글로벌": "글로벌접지시스템 접지",
    "내부단면적": "내부단면적 전선 단면적 점유율",
}

def build_search_query(question: str, chat_history: list) -> str:
    q_clean = question.strip()
    expanded_terms = [q_clean]

    q_lower = q_clean.lower()
    for key, val in SYNONYM_MAP.items():
        if re.search(rf"(?<![a-zA-Z0-9]){re.escape(key)}(?![a-zA-Z0-9])", q_lower) or key in q_clean:
            expanded_terms.append(val)

    # 이전 대화 맥락 반영: 후속 질문이 짧거나 비율·수치 등을 이어 묻는 경우 직전 질문 결합
    user_msgs = [m["content"] for m in chat_history if m["role"] == "user"]
    follow_up_cues = (
        "얼만큼", "얼마나", "몇%", "몇 %", "비율", "차지",
        "그럼", "그러면", "그거", "그건", "기준은", "수치는", "어떻게",
    )
    if len(user_msgs) >= 2 and (len(q_clean) <= 28 or any(c in q_clean for c in follow_up_cues)):
        prev_q = user_msgs[-2].strip()
        if prev_q != q_clean and len(prev_q) >= 4:
            expanded_terms.insert(0, prev_q)

    combined = " ".join(dict.fromkeys(expanded_terms))
    if len(combined) <= 8 and not re.fullmatch(r"[\d\.]+", combined):
        combined = f"{combined} KEC 규정 시설 기준"
    return combined

# [개선 2] 하이브리드 검색(조항번호 직접 매칭 + 설비명 키워드 가산점 + 벡터 유사도)
def retrieve_kec_sources(question: str, chat_history: list, top_k: int = 5):
    q_clean = question.strip()

    # 모호한 광범위 입력 사전 차단
    if q_clean in {"전체내용", "전체", "전체 내용", "목차", "요약", "전부", "다 알려줘"}:
        return [], ""

    clause_nums = re.findall(r"\b\d{3}(?:\.\d+)*\b", q_clean)
    exact_indices = []
    if clause_nums:
        for idx, c in enumerate(chunks):
            title = c.get("title", "")
            if any(num in title for num in clause_nums):
                exact_indices.append(idx)

    search_query = build_search_query(q_clean, chat_history)
    stopwords = {
        "kec", "기준", "알려줘", "규정", "어떻게", "무엇", "관련", "내용",
        "설비", "시설", "방법", "대해", "궁금해", "전로", "공사", "전체내용",
        "전체", "단면적", "얼만큼", "차지해야", "되는", "비율",
    }
    raw_words = re.findall(r"[가-힣a-zA-Z0-9]{2,}", search_query)
    keywords = [w.lower() for w in raw_words if w.lower() not in stopwords and not re.fullmatch(r"\d+", w)]

    q_res = client.models.embed_content(
        model="gemini-embedding-001",
        contents=search_query,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=768,
        ),
    )
    q_vec = np.array(q_res.embeddings[0].values, dtype=np.float32)
    q_vec = q_vec / np.maximum(np.linalg.norm(q_vec), 1e-12)
    scores = np.dot(vectors, q_vec)

    lexical_bonus = np.zeros(len(chunks), dtype=np.float32)
    if keywords:
        for idx, c in enumerate(chunks):
            title_low = c.get("title", "").lower()
            content_low = c.get("content", "").lower()
            if any(kw in title_low for kw in keywords):
                lexical_bonus[idx] = 0.35
            elif any(kw in content_low for kw in keywords):
                lexical_bonus[idx] = 0.15

    hybrid_scores = scores + lexical_bonus

    if not exact_indices and float(np.max(lexical_bonus)) == 0.0 and float(np.max(scores)) < 0.43:
        return [], ""

    vec_indices = [int(i) for i in np.argsort(hybrid_scores)[::-1][: top_k * 2]]
    merged_indices = []
    for idx in exact_indices + vec_indices:
        if idx not in merged_indices:
            merged_indices.append(idx)
        if len(merged_indices) >= top_k:
            break

    context_list = []
    sources = []
    for idx in merged_indices:
        c = chunks[idx]
        sources.append({"title": c["title"], "content": c["content"]})
        context_list.append(f"### 조항: {c['title']}\n{c['content']}")

    return sources, "\n\n".join(context_list)

def stream_kec_answer(question: str, context_text: str, chat_history: list, prefer_lite: bool = True):
    user_msgs = [m["content"] for m in chat_history if m["role"] == "user"]
    prev_context = ""
    if len(user_msgs) >= 2:
        prev_context = f"[직전 사용자 질문 (맥락 참고용)]\n{user_msgs[-2].strip()}\n\n"

    prompt = f"[참고 KEC 규정]\n{context_text}\n\n{prev_context}[현재 사용자 질문]\n{question}"
    last_err = None

    for model_name in get_candidate_models(client, prefer_lite=prefer_lite):
        try:
            response_stream = client.models.generate_content_stream(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.1,
                ),
            )
            iterator = iter(response_stream)
            first_chunk = next(iterator)
            if first_chunk.text:
                yield first_chunk.text
            for chunk in iterator:
                if chunk.text:
                    yield chunk.text
            return
        except StopIteration:
            return
        except Exception as e:
            last_err = e
            if any(code in str(e) for code in ["503", "UNAVAILABLE", "404", "NOT_FOUND", "429"]):
                continue
            raise e

    if last_err:
        raise last_err

# 4. 대화 기록 및 세션당 질문 횟수 제한
if "messages" not in st.session_state:
    st.session_state.messages = []
if "q_count" not in st.session_state:
    st.session_state.q_count = 0

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg and msg["sources"]:
            with st.expander("📖 근거 KEC 원문 조항 보기"):
                for s in msg["sources"]:
                    st.markdown(f"**{s['title']}**")
                    st.text(s["content"])
                    st.divider()

user_input = st.chat_input("KEC 규정에 대해 궁금한 점을 입력하세요...")
prompt_to_run = selected_sample or user_input

if prompt_to_run:
    if st.session_state.q_count >= 20:
        st.warning("베타 테스트 기간 중 1회 접속당 최대 20회까지 질문할 수 있습니다. 새로고침 후 다시 이용해 주세요.")
    else:
        prefer_lite = "빠른" in answer_mode
        top_k = 5 if prefer_lite else 7

        st.session_state.messages.append({"role": "user", "content": prompt_to_run})
        with st.chat_message("user"):
            st.markdown(prompt_to_run)

        with st.chat_message("assistant"):
            try:
                with st.spinner("KEC 관련 조항을 찾는 중..."):
                    sources, context_text = retrieve_kec_sources(
                        prompt_to_run,
                        st.session_state.messages,
                        top_k=top_k,
                    )

                if not sources:
                    answer = (
                        "입력하신 내용과 일치하는 **현행 KEC 규정 조항**을 찾지 못했습니다.\n\n"
                        "- **설비명 + 기준** 형태로 구체적으로 입력해 보세요. *(예: `크레인 시설 기준`, `저압 전로 누설전류 기준`, `KEC 142.6`)*\n"
                        "- 시험 일정이나 내선규정 등 KEC 외의 내용은 지원하지 않습니다."
                    )
                    st.markdown(answer)
                else:
                    answer = st.write_stream(
                        stream_kec_answer(
                            prompt_to_run,
                            context_text,
                            st.session_state.messages,
                            prefer_lite=prefer_lite,
                        )
                    )
                    with st.expander("📖 근거 KEC 원문 조항 보기"):
                        for s in sources:
                            st.markdown(f"**{s['title']}**")
                            st.text(s["content"])
                            st.divider()

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                })
                st.session_state.q_count += 1
                log_question(
                    prompt_to_run,
                    "빠른 답변" if prefer_lite else "정밀 분석",
                    answer,
                )
            except Exception as e:
                st.error(f"일시적인 서버 혼잡이 발생했습니다. 잠시 후 다시 시도해 주세요. ({e})")
