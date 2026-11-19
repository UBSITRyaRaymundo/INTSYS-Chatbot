import streamlit as st
import traceback

st.set_page_config(
    page_title="UB Health Chatbot",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

#SESSION STATE

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False

if "messages" not in st.session_state:
    st.session_state.messages = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

dark = st.session_state.dark_mode

#THEME COLORS

if dark:
    page = "#17191D"
    surface = "#22262C"
    text = "#F1F3F5"
    muted = "#B4BDC7"
    line = "#3A414A"
    user_bg = "#30262A"
    assistant_bg = "#22262C"
    input_bg = "#22262C"
    accent_soft = "#43272E"
    source_bg = "#292F36"
    header_bg = "rgba(23,25,29,.96)"
else:
    page = "#F6F7F8"
    surface = "#FFFFFF"
    text = "#25282D"
    muted = "#68717B"
    line = "#E1E4E8"
    user_bg = "#F7ECEE"
    assistant_bg = "#FFFFFF"
    input_bg = "#FFFFFF"
    accent_soft = "#FCECEF"
    source_bg = "#F3F5F6"
    header_bg = "rgba(246,247,248,.96)"

#CSS
st.markdown(f"""
<style>
:root {{
    color-scheme: {"dark" if dark else "light"};
    --page: {page};
    --surface: {surface};
    --ink: {text};
    --muted: {muted};
    --line: {line};
    --accent: #C8102E;
    --accent-soft: {accent_soft};
    --user-bg: {user_bg};
    --assistant-bg: {assistant_bg};
    --input-bg: {input_bg};
    --source-bg: {source_bg};
}}

html, body,
[data-testid="stAppViewContainer"],
.stApp {{
    background: var(--page) !important;
    color: var(--ink) !important;
}}

.stApp p,
.stApp h1,
.stApp h2,
.stApp h3,
.stApp strong,
.stApp label,
.stApp [data-testid="stMarkdownContainer"] {{
    color: var(--ink);
}}

[data-testid="stHeader"] {{
    background: {header_bg} !important;
}}

[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"] {{
    display: none !important;
}}

.st-key-dark_mode,
[data-testid="stToggle"] {{
    position: fixed !important;
    top: 12px !important;
    right: 190px !important;
    left: auto !important;
    bottom: auto !important;
    width: auto !important;
    z-index: 1000000;
    background: transparent;
    padding: 4px 8px;
}}

.ub-wordmark {{
    text-align: center;
}}

.ub-wordmark-main {{
    color: var(--ink) !important;
    font-size: 40px;
    font-weight: 800;
    letter-spacing: .06em;
    line-height: 1.15;
}}

.ub-wordmark-sub {{
    color: var(--muted) !important;
    font-size: 15px;
    letter-spacing: .14em;
    margin-top: 8px;
    text-transform: uppercase;
}}

.header-rule {{
    border-bottom: 1px solid var(--line);
    margin: 14px 0 6px;
}}

.welcome {{
    text-align: center;
    padding: 26px 10px 14px;
}}

.welcome-icon {{
    display: inline-flex;
    width: 48px;
    height: 48px;
    align-items: center;
    justify-content: center;
    border-radius: 14px;
    background: var(--accent-soft);
    color: #C8102E !important;
    font-size: 23px;
    margin-bottom: 12px;
}}

.welcome-title {{
    color: var(--ink) !important;
    font-size: 21px;
    font-weight: 700;
}}

.welcome-copy {{
    color: var(--muted) !important;
    font-size: 12px;
    margin-top: 6px;
}}

.suggestion-label {{
    color: var(--muted) !important;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: .1em;
    margin: 15px 0 8px;
}}

.stButton > button {{
    min-height: 46px;
    white-space: normal;
    text-align: left;
    background: var(--surface) !important;
    color: var(--ink) !important;
    border: 1px solid var(--line) !important;
    border-radius: 8px !important;
    font-size: 12px;
    font-weight: 600;
}}

.stButton > button:hover {{
    border-color: #C8102E !important;
    background: var(--accent-soft) !important;
}}

div[data-testid="stChatMessage"] {{
    background: var(--assistant-bg) !important;
    color: var(--ink) !important;
    border: 1px solid var(--line) !important;
    border-radius: 11px !important;
    padding: 14px 16px !important;
    margin-bottom: 11px !important;
}}

div[data-testid="stChatMessage"] * {{
    color: var(--ink) !important;
}}

div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {{
    background: var(--user-bg) !important;
    border-color: {"#65434B" if dark else "#EBD3D7"} !important;
}}

[data-testid="stChatInput"],
[data-testid="stChatInput"] > div,
[data-testid="stChatInput"] form,
[data-testid="stChatInput"] div[data-baseweb="textarea"],
[data-testid="stChatInput"] div[data-baseweb="base-input"] {{
    background: var(--input-bg) !important;
    background-color: var(--input-bg) !important;
    border-radius: 11px !important;
}}

[data-testid="stChatInput"] {{
    border: 1px solid var(--line) !important;
}}

[data-testid="stChatInput"] textarea {{
    background: var(--input-bg) !important;
    color: var(--ink) !important;
    -webkit-text-fill-color: var(--ink) !important;
    caret-color: #C8102E !important;
}}

[data-testid="stChatInput"] textarea::placeholder {{
    color: var(--muted) !important;
    -webkit-text-fill-color: var(--muted) !important;
    opacity: 1 !important;
}}

[data-testid="stChatInput"] button {{
    color: #FFFFFF !important;
    background: #C8102E !important;
    border-radius: 8px !important;
}}

[data-testid="stBottom"],
[data-testid="stBottom"] > div,
[data-testid="stBottom"] > div > div,
[data-testid="stBottomBlockContainer"],
[data-testid="stBottomBlockContainer"] > div,
[data-testid="stBottomBlockContainer"] > div > div,
.stBottom,
.stBottomBlockContainer {{
    background: var(--page) !important;
    background-color: var(--page) !important;
    background-image: none !important;
}}

[data-testid="stBottomBlockContainer"]::after {{
    content: "UB Health Chatbot can make mistakes. Please check with the University of Baguio Medical-Dental Clinic.";
    display: block;
    text-align: center;
    color: var(--muted) !important;
    font-size: 11px;
    padding: 8px 0 4px;
    background: var(--page) !important;
}}

.source-panel {{
    background: var(--source-bg);
    border: 1px solid var(--line);
    border-radius: 7px;
    padding: 9px 12px;
    margin-top: 9px;
    color: var(--muted) !important;
    font-size: 11px;
    line-height: 1.5;
}}

.source-panel strong {{
    color: var(--ink) !important;
}}

.typing-dots {{
    display: flex;
    gap: 5px;
    padding: 10px 0;
}}

.typing-dots span {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--muted);
    animation: typing-bounce 1.2s infinite ease-in-out;
}}

.typing-dots span:nth-child(2) {{
    animation-delay: .2s;
}}

.typing-dots span:nth-child(3) {{
    animation-delay: .4s;
}}

@keyframes typing-bounce {{
    0%, 60%, 100% {{ opacity: .3; transform: translateY(0); }}
    30% {{ opacity: 1; transform: translateY(-4px); }}
}}

@media(max-width:700px) {{
    .ub-wordmark-main {{ font-size: 26px; }}
    .welcome {{ padding-top: 14px; }}
}}
</style>
""", unsafe_allow_html=True)


#BACKEND

@st.cache_resource(show_spinner="Connecting to the UB Health Chatbot...")
def load_chatbot():
    import rag
    return rag


#HEADER

left_spacer_column, header_title_column, header_toggle_column = st.columns([1.5, 7, 1.5])

with header_title_column:
    st.markdown("""
    <div class="ub-wordmark">
        <div class="ub-wordmark-main">UNIVERSITY OF BAGUIO</div>
        <div class="ub-wordmark-sub">Medical-Dental Clinic Health Chatbot</div>
    </div>
    """, unsafe_allow_html=True)

st.toggle("Dark mode", key="dark_mode")

try:
    rag = load_chatbot()

except Exception as exc:

    st.error(
        "The assistant could not connect to Ollama or the knowledge base."
    )

    with st.expander("Technical details"):
        st.code(
            "".join(
                traceback.format_exception(
                    type(exc), exc, exc.__traceback__
                )
            )
        )

    st.stop()


#WELCOME SCREEN

if not st.session_state.messages:

    st.markdown("""
    <div class="welcome">
        <div class="welcome-icon">✚</div>
        <div class="welcome-title">How can we help?</div>
        <div class="welcome-copy">
            Ask a health or clinic-related question.
        </div>
    </div>

    <div class="suggestion-label">
        SUGGESTED QUESTIONS
    </div>
    """, unsafe_allow_html=True)

    suggestions = [
        "Clinic hours",
        "What should I do if I have a fever?",
        "Healthy lifestyle tips",
    ]

    cols = st.columns(3)

    for col, question in zip(cols, suggestions):
        with col:
            if st.button(question, use_container_width=True):
                st.session_state.pending_prompt = question
                st.rerun()


#MESSAGE DISPLAY

def render_message(message):

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


for saved_message in st.session_state.messages:
    render_message(saved_message)


#CHAT PROCESSING

prompt = st.chat_input("Ask UB Health Chatbot...")

if prompt is None and st.session_state.pending_prompt:
    prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None


if prompt:

    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        loading_placeholder = st.empty()
        loading_placeholder.markdown(
            '<div class="typing-dots"><span></span><span></span><span></span></div>',
            unsafe_allow_html=True
        )

        def stream_answer_and_hide_loading():
            for answer_text_piece in rag.stream_answer_to_question(
                prompt,
                st.session_state.chat_history
            ):
                if answer_text_piece.startswith("\n\nSources: "):
                    continue

                loading_placeholder.empty()
                yield answer_text_piece

        try:
            response = st.write_stream(stream_answer_and_hide_loading())

        except Exception as exc:

            response = (
                "I couldn't complete that request. "
                "Please try again or contact the clinic."
            )

            st.error(response)

            with st.expander("Technical details"):
                st.code(str(exc))

        loading_placeholder.empty()

        if response is None:
            response = ""

        st.session_state.messages.append({
            "role": "assistant",
            "content": response
        })

    # Preserve the existing RAG conversation handling.
    answer_for_history = response.split(
        "\n\nSources:"
    )[0]

    answer_for_history = answer_for_history.replace(
        rag.CLINIC_VISIT_REMINDER, ""
    )

    answer_for_history = answer_for_history.replace(
        rag.NO_INFORMATION_CLINIC_REMINDER, ""
    )

    for sympathy_reply in rag.SYMPATHY_REPLIES:
        answer_for_history = answer_for_history.replace(
            sympathy_reply, ""
        )

    st.session_state.chat_history.extend([
        ("human", prompt),
        ("ai", answer_for_history.strip()),
    ])

    st.session_state.chat_history = (
        st.session_state.chat_history[-6:]
    )

    st.rerun()