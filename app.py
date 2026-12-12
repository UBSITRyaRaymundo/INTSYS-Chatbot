import os
import uuid
import json
import threading
import traceback
import time

from flask import Flask, request, session, jsonify, Response, stream_with_context, render_template_string
import rag

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "ub-health-assistant-development-key")

chat_sessions = {}
chat_lock = threading.Lock()

HTML_PAGE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>UB Health Chatbot</title>

<style>
:root {
    color-scheme: light;
    --page: #F6F7F8;
    --surface: #FFFFFF;
    --ink: #25282D;
    --muted: #68717B;
    --line: #E1E4E8;
    --accent: #C8102E;
    --accent-soft: #FCECEF;
    --user-bg: #F7ECEE;
    --assistant-bg: #FFFFFF;
    --input-bg: #FFFFFF;
    --source-bg: #F3F5F6;
}

body.dark {
    color-scheme: dark;
    --page: #17191D;
    --surface: #22262C;
    --ink: #F1F3F5;
    --muted: #B4BDC7;
    --line: #3A414A;
    --accent-soft: #43272E;
    --user-bg: #30262A;
    --assistant-bg: #22262C;
    --input-bg: #22262C;
    --source-bg: #292F36;
}

* {
    box-sizing: border-box;
}

html, body {
    margin: 0;
    min-height: 100%;
    background: var(--page);
    color: var(--ink);
    font-family: Arial, Helvetica, sans-serif;
}

body {
    min-height: 100vh;
    transition: background .2s, color .2s;
}

.main-container {
    width: 100%;
    max-width: 1200px;
    min-height: 100vh;
    margin: auto;
    padding: 20px 35px 12px;
    display: flex;
    flex-direction: column;
}

.top-header {
    position: relative;
    padding: 15px 0 20px;
    border-bottom: 1px solid var(--line);
}

.ub-wordmark {
    text-align: center;
}

.ub-wordmark-main {
    color: var(--ink);
    font-size: 40px;
    font-weight: 800;
    letter-spacing: .06em;
    line-height: 1.15;
}

.ub-wordmark-sub {
    color: var(--muted);
    font-size: 15px;
    letter-spacing: .14em;
    margin-top: 8px;
    text-transform: uppercase;
}

.theme-button {
    position: fixed;
    top: 12px;
    right: 20px;
    z-index: 1000;
    padding: 8px 13px;
    border: 1px solid var(--line);
    border-radius: 7px;
    background: var(--surface);
    color: var(--ink);
    cursor: pointer;
    font-size: 12px;
}

.theme-button:hover {
    border-color: var(--accent);
}

.welcome {
    text-align: center;
    padding: 26px 10px 14px;
}

.welcome-icon {
    display: inline-flex;
    width: 48px;
    height: 48px;
    align-items: center;
    justify-content: center;
    border-radius: 14px;
    background: var(--accent-soft);
    color: #C8102E;
    font-size: 23px;
    margin-bottom: 12px;
}

.welcome-title {
    color: var(--ink);
    font-size: 21px;
    font-weight: 700;
}

.welcome-copy {
    color: var(--muted);
    font-size: 12px;
    margin-top: 6px;
}

.suggestion-label {
    color: var(--muted);
    font-size: 10px;
    font-weight: 800;
    letter-spacing: .1em;
    margin: 15px 0 8px;
}

.suggestions {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin-top: 12px;
}

.suggestion-button {
    min-height: 46px;
    white-space: normal;
    text-align: left;
    background: var(--surface);
    color: var(--ink);
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: 12px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
}

.suggestion-button:hover {
    border-color: #C8102E;
    background: var(--accent-soft);
}

.chat-area {
    flex: 1;
    padding: 12px 0 24px;
}

.message {
    border: 1px solid var(--line);
    border-radius: 11px;
    padding: 14px 16px;
    margin-bottom: 11px;
    background: var(--assistant-bg);
    color: var(--ink);
    overflow-wrap: anywhere;
}

.message.user {
    background: var(--user-bg);
    border-color: #EBD3D7;
    margin-left: auto;
    max-width: 85%;
}

body.dark .message.user {
    border-color: #65434B;
}

.message.assistant {
    max-width: 100%;
}

.message-role {
    color: #C8102E;
    font-size: 11px;
    font-weight: 700;
    margin-bottom: 7px;
}

.message-content {
    color: var(--ink);
    font-size: 14px;
    line-height: 1.6;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
}

.source-panel {
    background: var(--source-bg);
    border: 1px solid var(--line);
    border-radius: 7px;
    padding: 9px 12px;
    margin-top: 9px;
    color: var(--muted);
    font-size: 11px;
    line-height: 1.5;
}

.source-panel strong {
    color: var(--ink);
}

.typing-dots {
    display: flex;
    gap: 5px;
    padding: 10px 0;
}

.typing-dots span {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--muted);
    animation: typing-bounce 1.2s infinite ease-in-out;
}

.typing-dots span:nth-child(2) {
    animation-delay: .2s;
}

.typing-dots span:nth-child(3) {
    animation-delay: .4s;
}

@keyframes typing-bounce {
    0%, 60%, 100% {
        opacity: .3;
        transform: translateY(0);
    }
    30% {
        opacity: 1;
        transform: translateY(-4px);
    }
}

.chat-input-container {
    position: sticky;
    bottom: 0;
    background: var(--page);
    padding: 10px 0 0;
}

.chat-form {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 8px 12px;
    border: 1px solid var(--line);
    border-radius: 11px;
    background: var(--input-bg);
}

.chat-form textarea {
    flex: 1;
    min-height: 42px;
    max-height: 140px;
    resize: vertical;
    border: none;
    outline: none;
    background: transparent;
    color: var(--ink);
    font-family: inherit;
    font-size: 14px;
    padding: 12px 5px;
    caret-color: #C8102E;
}

.chat-form textarea::placeholder {
    color: var(--muted);
    opacity: 1;
}

.send-button {
    color: #FFFFFF;
    background: #C8102E;
    border: none;
    border-radius: 8px;
    padding: 12px 20px;
    cursor: pointer;
    font-weight: 600;
}

.send-button:disabled {
    opacity: .5;
    cursor: wait;
}

.footer {
    text-align: center;
    color: var(--muted);
    font-size: 11px;
    padding: 8px 0 4px;
    background: var(--page);
}

@media(max-width: 700px) {
    .main-container {
        padding: 12px;
    }

    .ub-wordmark-main {
        font-size: 26px;
    }

    .ub-wordmark-sub {
        font-size: 10px;
    }

    .welcome {
        padding-top: 14px;
    }

    .suggestions {
        grid-template-columns: 1fr;
    }

    .theme-button {
        right: 12px;
        top: 12px;
    }

    .top-header {
        padding-top: 55px;
    }

    .message.user {
        max-width: 95%;
    }
}
</style>
</head>

<body class="{{ 'dark' if dark_mode else '' }}">

<button class="theme-button" id="themeButton">
    {{ "Light mode" if dark_mode else "Dark mode" }}
</button>

<main class="main-container">

    <header class="top-header">
        <div class="ub-wordmark">
            <div class="ub-wordmark-main">UNIVERSITY OF BAGUIO</div>
            <div class="ub-wordmark-sub">
                Medical-Dental Clinic Health Chatbot
            </div>
        </div>
    </header>

    <section class="chat-area" id="chatArea">

        {% if not messages %}
        <div class="welcome" id="welcome">

            <div class="welcome-icon">✚</div>

            <div class="welcome-title">
                How can we help?
            </div>

            <div class="welcome-copy">
                Ask a health or clinic-related question.
            </div>

            <div class="suggestion-label">
                SUGGESTED QUESTIONS
            </div>

            <div class="suggestions">
                <button class="suggestion-button" type="button">
                    What time does the clinic open?
                </button>

                <button class="suggestion-button" type="button">
                    What should I do if I have a fever?
                </button>

                <button class="suggestion-button" type="button">
                    What should I not do if I have dengue?
                </button>
            </div>

        </div>
        {% endif %}

        {% for message in messages %}

        <article class="message {{ message.role }}">

            <div class="message-role">
                {{ "You" if message.role == "user" else "UB Health Assistant" }}
            </div>

            <div class="message-content">{{ message.content }}</div>

        </article>

        {% endfor %}

    </section>

    <div class="chat-input-container">

        <form class="chat-form" id="chatForm">

            <textarea
                id="messageInput"
                autocomplete="off"
                placeholder="Ask UB Health Chatbot..."
                rows="1"
                required
            ></textarea>

            <button class="send-button" id="sendButton" type="submit">
                Send
            </button>

        </form>

        <footer class="footer">
            UB Health Chatbot can make mistakes. Please check with the University of Baguio Medical-Dental Clinic.
        </footer>

    </div>

</main>

<script>
const chatArea = document.getElementById("chatArea");
const chatForm = document.getElementById("chatForm");
const messageInput = document.getElementById("messageInput");
const sendButton = document.getElementById("sendButton");

window.addEventListener("pageshow", function(event) {
    if (event.persisted) {
        window.location.reload();
        return;
    }
    messageInput.value = "";
});

window.addEventListener("beforeunload", function(event) {
    if ((chatArea && chatArea.querySelector(".message")) ||
        (messageInput && messageInput.value.trim()) ||
        (sendButton && sendButton.disabled)) {
        event.preventDefault();
        event.returnValue = "";
    }
});

function addMessage(role, content) {

    const welcome = document.getElementById("welcome");

    if (welcome) {
        welcome.remove();
    }

    const article = document.createElement("article");
    article.className = "message " + role;

    const roleLabel = document.createElement("div");
    roleLabel.className = "message-role";
    roleLabel.textContent = role === "user"
        ? "You"
        : "UB Health Assistant";

    const messageContent = document.createElement("div");
    messageContent.className = "message-content";
    messageContent.textContent = content;

    article.appendChild(roleLabel);
    article.appendChild(messageContent);

    chatArea.appendChild(article);

    article.scrollIntoView({
        behavior: "smooth",
        block: "end"
    });

    return messageContent;
}

function addTypingIndicator() {

    const article = document.createElement("article");
    article.className = "message assistant";
    article.id = "typingIndicator";

    const roleLabel = document.createElement("div");
    roleLabel.className = "message-role";
    roleLabel.textContent = "UB Health Assistant";

    const dots = document.createElement("div");
    dots.className = "typing-dots";

    for (let i = 0; i < 3; i++) {
        const dot = document.createElement("span");
        dots.appendChild(dot);
    }

    article.appendChild(roleLabel);
    article.appendChild(dots);

    chatArea.appendChild(article);

    article.scrollIntoView({
        behavior: "smooth",
        block: "end"
    });
}

messageInput.addEventListener("keydown", function(event) {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
        event.preventDefault();

        if (messageInput.value.trim() && !sendButton.disabled) {
            chatForm.requestSubmit();
        }
    }
});

const chatObserver = new MutationObserver(function() {
    window.scrollTo({
        top: document.documentElement.scrollHeight,
        behavior: "smooth"
    });
});

chatObserver.observe(chatArea, {
    childList: true,
    subtree: true,
    characterData: true
});

chatForm.addEventListener("submit", async function(event) {

    event.preventDefault();

    const prompt = messageInput.value.trim();

    if (!prompt) {
        return;
    }

    addMessage("user", prompt);

    messageInput.value = "";
    sendButton.disabled = true;

    addTypingIndicator();

    let assistantMessage = null;

    try {

        const response = await fetch("/chat", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                message: prompt
            })
        });

        if (!response.ok || !response.body) {
            throw new Error("Unable to connect to the health assistant.");
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder();

        let buffer = "";

        while (true) {

            const result = await reader.read();

            if (result.done) {
                break;
            }

            buffer += decoder.decode(result.value, {
                stream: true
            });

            const events = buffer.split("\n\n");

            buffer = events.pop();

            for (const eventText of events) {

                const line = eventText
                    .split("\n")
                    .find(item => item.startsWith("data: "));

                if (!line) {
                    continue;
                }

                const data = JSON.parse(line.substring(6));

                if (data.type === "start") {

                    const indicator = document.getElementById("typingIndicator");

                    if (indicator) {
                        indicator.remove();
                    }

                    assistantMessage = addMessage("assistant", "");
                }

                if (data.type === "chunk" && assistantMessage) {

                    assistantMessage.textContent += data.text;

                    chatArea.scrollTop = chatArea.scrollHeight;
                }

                if (data.type === "error") {

                    const indicator = document.getElementById("typingIndicator");

                    if (indicator) {
                        indicator.remove();
                    }

                    if (!assistantMessage) {
                        assistantMessage = addMessage("assistant", "");
                    }

                    assistantMessage.textContent = data.text;
                }
            }
        }

        const indicator = document.getElementById("typingIndicator");

        if (indicator) {
            indicator.remove();
        }

    } catch (error) {

        const indicator = document.getElementById("typingIndicator");

        if (indicator) {
            indicator.remove();
        }

        if (!assistantMessage) {
            assistantMessage = addMessage("assistant", "");
        }

        assistantMessage.textContent =
            "I couldn't complete that request. Please try again or contact the clinic.";
    }

    sendButton.disabled = false;
    messageInput.focus();

});

document.querySelectorAll(".suggestion-button").forEach(button => {

    button.addEventListener("click", function() {

        messageInput.value = this.textContent.trim();

        chatForm.requestSubmit();

    });

});

document.getElementById("themeButton").addEventListener("click", async function() {

    const dark = !document.body.classList.contains("dark");

    document.body.classList.toggle("dark", dark);

    this.textContent = dark ? "Light mode" : "Dark mode";

    await fetch("/theme", {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify({
            dark_mode: dark
        })
    });

});

</script>

</body>
</html>
"""


def get_chat_session():

    if "chat_id" not in session:
        session["chat_id"] = str(uuid.uuid4())

    chat_id = session["chat_id"]

    with chat_lock:
        if chat_id not in chat_sessions:
            chat_sessions[chat_id] = {
                "messages": [],
                "chat_history": []
            }

    return chat_id


@app.route("/", methods=["GET"])
def home():

    previous_chat_id = session.get("chat_id")
    chat_id = str(uuid.uuid4())
    session["chat_id"] = chat_id

    with chat_lock:
        if previous_chat_id:
            chat_sessions.pop(previous_chat_id, None)
        chat_sessions[chat_id] = {
            "messages": [],
            "chat_history": []
        }

    return Response(
        render_template_string(
            HTML_PAGE,
            messages=[],
            dark_mode=session.get("dark_mode", False)
        ),
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0"
        },
        mimetype="text/html"
    )


@app.route("/theme", methods=["POST"])
def change_theme():

    data = request.get_json(silent=True) or {}

    session["dark_mode"] = bool(data.get("dark_mode", False))

    return jsonify({
        "success": True,
        "dark_mode": session["dark_mode"]
    })


@app.route("/new-chat", methods=["POST"])
def new_chat():

    chat_id = get_chat_session()

    with chat_lock:
        chat_sessions[chat_id] = {
            "messages": [],
            "chat_history": []
        }

    return jsonify({
        "success": True
    })


@app.route("/chat", methods=["POST"])
def chat():

    data = request.get_json(silent=True) or {}

    prompt = data.get("message", "").strip()

    if not prompt:
        return jsonify({
            "error": "Please enter a question."
        }), 400

    chat_id = get_chat_session()

    with chat_lock:
        history = list(chat_sessions[chat_id]["chat_history"])

        chat_sessions[chat_id]["messages"].append({
            "role": "user",
            "content": prompt
        })

    def generate_answer():

        full_response = ""
        started = False
        request_start_time = time.time()   


        try:

            for answer_piece in rag.stream_answer_to_message(
                prompt,
                history
            ):

                if not answer_piece:
                    continue

                if not started:
                    started = True
                    print(f"[timing] seconds until first piece: {time.time() - request_start_time:.1f}") 
                    yield "data: " + json.dumps({
                        "type": "start"
                    }) + "\n\n"

                full_response += answer_piece

                yield "data: " + json.dumps({
                    "type": "chunk",
                    "text": answer_piece
                }) + "\n\n"
            print(f"[timing] total seconds: {time.time() - request_start_time:.1f}")

            answer_for_history = full_response.split(
                "\n\nSources:"
            )[0]

            replies_that_should_not_enter_history = [
                rag.INJECTION_REPLY, rag.PROFANITY_REPLY, rag.OUT_OF_SCOPE_REPLY,
                rag.NO_INFORMATION_REPLY, rag.GREETING_REPLY, rag.FAREWELL_REPLY,
                rag.CRISIS_REPLY_FOR_SELF
            ]
            reply_should_be_skipped = any(
                fixed_reply in full_response
                for fixed_reply in replies_that_should_not_enter_history
            )

            if not reply_should_be_skipped:
                with chat_lock:
                    current_session = chat_sessions.get(chat_id)

                    if current_session is not None:
                        current_session["messages"].append({
                            "role": "assistant",
                            "content": full_response
                        })
                        current_session["chat_history"].extend([
                            ("human", prompt),
                            ("ai", answer_for_history.strip())
                        ])
                        current_session["chat_history"] = (
                            current_session["chat_history"][-rag.NUMBER_OF_HISTORY_MESSAGES_TO_KEEP:]
                        )

            yield "data: " + json.dumps({
                "type": "done"
            }) + "\n\n"

        except Exception:

            app.logger.error(traceback.format_exc())

            yield "data: " + json.dumps({
                "type": "error",
                "text": "I couldn't complete that request. Please try again or contact the clinic."
            }) + "\n\n"

    return Response(
        stream_with_context(generate_answer()),
        content_type="text/event-stream; charset=utf-8",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )


@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "running",
        "framework": "Flask",
        "rag_loaded": True
    })


if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5001,
        debug=False,
        threaded=True
    )
