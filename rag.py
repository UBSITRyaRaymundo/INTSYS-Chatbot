import os
import random
import re
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser

DATA_FOLDER_PATH = "docs"
CHROMA_FOLDER_PATH = "chroma_db"
EMBEDDING_MODEL_NAME = "nomic-embed-text"
CHAT_MODEL_NAME = "llama3:8b"
CHUNK_SIZE_IN_CHARACTERS = 800
CHUNK_OVERLAP_IN_CHARACTERS = 150
NUMBER_OF_CHUNKS_TO_FETCH = 40
NUMBER_OF_CHUNKS_TO_RETRIEVE = 6
NUMBER_OF_PREFERRED_CHUNKS = 4
NUMBER_OF_CHUNKS_PER_BATCH = 16
MAXIMUM_DISTANCE_FOR_RELEVANT_CHUNK = 0.85

EMERGENCY_CARE_FILE_NAME = "9789241513081-eng_copy.pdf"

PREFERRED_SELF_CARE_FILE_NAMES = {
    "self_care.pdf",
    "Know-your-medicines-Article_copy.pdf",
    "Know-your-medicines-Article_copy (1).pdf",
    "Medicines-in-My-Home--Information-for-Students-on-the-Safe-Use-of-Over-the-Counter-Medicines_copy.pdf",
}

SELF_CARE_SEARCH_ADDITION = " self-care tips, home care and over-the-counter medicine"
NO_INFORMATION_START = "sorry, i don't have that information"
NO_INFORMATION_REPLY = "Sorry, I don't have that information. Please contact the clinic."
NO_INFORMATION_CLINIC_REMINDER = ("\n\nPlease visit the University of Baguio Medical-Dental Clinic "
                                  "so they can check it properly. Consultation is available "
                                  "Monday to Friday, 8:00 AM to 5:00 PM, or you can call "
                                  "(074) 442-3071.")

FOLLOW_UP_PHRASES = [
    "what do i do", "what should i do", "what can i do", "what now", "what else",
    "how do i treat", "how to treat", "any tips", "any advice", "is it serious",
    "should i worry", "how long will it last", "how long will it take",
    "what could be the causes", "what could be the cause", "what are the causes",
    "what is the cause", "what causes it", "what could cause it", "what could it be",
    "why does it hurt", "why is that", "is it dangerous", "will it go away",
    "what about medicine", "what medicine can i take", "what can i take",
]

OUT_OF_SCOPE_REPLY = ("Sorry, I can't help with that. I can only answer questions about the "
                      "University of Baguio Medical-Dental Clinic and general health topics.")

GREETING_WORDS = ["hi", "hello", "hey", "good morning", "good afternoon", "good evening"]
GREETING_REPLY = ("Hello! I'm the University of Baguio clinic health assistant. You can ask me "
                  "about clinic hours and services, or general health tips.")

THANKS_WORDS = ["thanks", "thank you", "ok thanks", "okay thanks"]
THANKS_REPLY = "You're welcome! Let me know if you have other questions."

FAREWELL_WORDS = ["bye", "goodbye", "see you", "see you later"]
FAREWELL_REPLY = "Goodbye! Take care and stay healthy."

ASK_PERMISSION_PHRASES = ["can i ask", "may i ask", "i have a question"]
ASK_PERMISSION_REPLY = "Of course! What would you like to know about the clinic or your health?"

MENTAL_HEALTH_CRISIS_WORDS = ["suicide", "kill myself", "end my life", "want to die", "hurt myself"]
MEDICAL_EMERGENCY_WORDS = [
    "chest pain", "can't breathe", "cannot breathe", "overdose", "unconscious",
    "severe bleeding", "seizure", "stroke", "seeing black", "went black", "blacking out",
    "blacked out", "passed out", "fainted", "about to faint", "vomiting blood",
    "coughing blood", "blood in my stool", "shortness of breath", "difficulty breathing",
    "slurred speech", "lost my vision", "sudden vision loss",
    "bleeding", "bleed", "blood in my vomit", "vomited blood", "vomitted blood",
    "blood in my urine", "hit my head", "head injury", "broken bone", "broke my",
    "numbness", "weakness on one side", "can't move", "cannot move",
]

MEDICAL_EMERGENCY_REPLY = (
    "This sounds like it may be an emergency. Please go to the University of Baguio "
    "Medical Clinic right away, or have someone take you there. The clinic is open "
    "Monday to Friday 8:00 AM to 7:00 PM and Saturday 8:00 AM to 5:00 PM, telefax "
    "(074) 442-3071. If the clinic is closed, or if the situation is life-threatening, "
    "call 911 or go to the nearest hospital emergency room immediately."
)
MENTAL_HEALTH_CRISIS_REPLY = (
    "I'm really sorry you're going through this. You don't have to face it alone. "
    "Please tell someone you trust to stay with you, and call the NCMH Crisis Hotline now at "
    "1553 (24/7), or 0917-899-8727 (Globe/TM) or 0919-057-1553 (Smart/TNT). You can also go to "
    "the University of Baguio Medical Clinic during clinic hours. If you are in "
    "immediate danger, call 911."
)

SYMPTOM_WORDS = [
    "hurts", "hurt", "pain", "ache", "fever", "cough", "dizzy", "nausea", "vomit",
    "diarrhea", "rash", "sore throat", "i feel sick", "i am sick", "i'm sick",
    "headache", "migraine", "stomach", "my head", "bit by", "bitten", "i think i have",
    "i got hurt", "sprain", "burn", "cramp", "cold", "runny nose", "itch",
]
SYMPATHY_REPLIES = [
    "Oh no, I'm sorry you're feeling that. ",
    "Oh no, I'm sorry you're going through that. ",
    "I'm sorry you're experiencing that. ",
]
MODEL_SYMPATHY_STARTS = ("oh no", "i'm sorry", "i am sorry", "i'm so sorry", "sorry")
CLINIC_VISIT_REMINDER = ("\n\nIf you start feeling worse, or your symptoms are severe "
                         "or last more than a few days, I recommend that you visit the University of Baguio "
                         "Medical-Dental Clinic for further evaluation. Consultation is available Monday to Friday, 8:00 AM to 5:00 PM")

CANNOT_VISIT_CLINIC_PHRASES = [
    "can't go to the clinic", "cant go to the clinic", "cannot go to the clinic",
    "can't visit the clinic", "cant visit the clinic", "cannot visit the clinic",
    "not able to go to the clinic", "clinic is closed", "clinic is far",
]
CANNOT_VISIT_CLINIC_REPLY = (
    "I understand. If you have severe symptoms, such as trouble breathing, chest pain, "
    "fainting or heavy bleeding, call 911 or go to the nearest hospital right away, or ask "
    "someone to take you. If your symptoms are mild, rest, drink fluids, and call the "
    "University of Baguio Medical-Dental Clinic at (074) 442-3071 when you can (Monday to "
    "Friday 8:00 AM to 7:00 PM, Saturday 8:00 AM to 5:00 PM). If you feel worse at any "
    "point, do not wait."
)

ABOUT_BOT_PHRASES = [
    "what can you do", "what do you do", "what can you answer", "what questions can you answer",
    "what do you provide", "what do you offer", "what can i ask", "what are you",
    "who are you", "how can you help",
]
ABOUT_BOT_REPLY = ("I'm the University of Baguio clinic health assistant. I can answer questions "
                   "about the clinic, like its hours and services, and give general health "
                   "information and self-care tips for common symptoms. I can't diagnose "
                   "illnesses, so please visit the clinic if you're worried about your health.")

VISIT_CLINIC_PHRASES = [
    "can i go to you", "can i visit you", "can i come to you", "can i go to the clinic",
    "can i visit the clinic", "can i consult", "can i see a doctor", "i want to consult",
    "i want to see a doctor",
]
VISIT_CLINIC_REPLY = ("You can visit the University of Baguio Medical-Dental Clinic. "
                      "Consultation is available Monday to Friday, 8:00 AM to 5:00 PM. "
                      "You can also call the clinic at (074) 442-3071.")

SOURCE_DISPLAY_NAMES = {
    "clinic_info.md": "University of Baguio Medical-Dental Clinic (advisory and services slides)",
    "self_care.pdf": "WHO SEARO: Self Care for Health (handbook for community health workers)",
    "healthy-living.pdf": "WHO SEARO: Laying the Foundation for Healthy Living",
    "Know-your-medicines-Article_copy.pdf": "FDA: Medicines in My Home, Know Your Medicines for Colds, Fever, and Pain",
    "Know-your-medicines-Article_copy (1).pdf": "FDA: Medicines in My Home, Know Your Medicines for Colds, Fever, and Pain",
    "Medicines-in-My-Home--Information-for-Students.pdf": "FDA: Medicines in My Home, Information for Students",
    "Medicines-in-My-Home--Information-for-Students-on-the-Safe-Use-of-Over-the-Counter-Medicines_copy.pdf": "FDA: Medicines in My Home, Information for Students",
    "9789241513081-eng_copy.pdf": "WHO/ICRC: Basic Emergency Care (2018)",
    "9789241516945-eng_copy.pdf": "WHO: Minimum Requirements for IPC Programmes (2019)",
    "9789241549851-eng_copy.pdf": "WHO: Decontamination and Reprocessing of Medical Devices (2016)",
    "WHO-UHL-IHS-IPC-2022.1-eng_copy.pdf": "WHO: Standard Precautions Aide-Memoire (2022)",
    "9789240015111-eng.pdf": "WHO: Physical Activity and Sedentary Behaviour Guidelines, at a Glance (2020)",
    "9789241506939_eng.pdf": "WHO: A Guide for Tobacco Users to Quit (2014)",
    "who-quitting-toolkit.pdf": "WHO: Quitting Toolkit (2021)",
    "9789240003910-eng.pdf": "WHO: Doing What Matters in Times of Stress (2020)",
    "fact_sheets.md": "WHO: Health Fact Sheets (A–Z)",
    "14.DavidWerner-WhereThereIsNoDoctor.pdf": "Where There is No Doctor by David Werner",
}

def build_or_load_vector_store(embedding_model):
    if os.path.exists(CHROMA_FOLDER_PATH):
        saved_vector_store = Chroma(persist_directory=CHROMA_FOLDER_PATH,
                                    embedding_function=embedding_model)
        if saved_vector_store.get(limit=1)["ids"]:
            return saved_vector_store

    markdown_file_loader = DirectoryLoader(DATA_FOLDER_PATH, glob="**/*.md", loader_cls=TextLoader,
                                           loader_kwargs={"encoding": "utf-8"})
    pdf_file_loader = DirectoryLoader(DATA_FOLDER_PATH, glob="**/*.pdf", loader_cls=PyPDFLoader)
    loaded_documents = markdown_file_loader.load() + pdf_file_loader.load()
    if not loaded_documents:
        raise SystemExit("No .md or .pdf files found in the docs folder.")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE_IN_CHARACTERS,
        chunk_overlap=CHUNK_OVERLAP_IN_CHARACTERS,
    )
    all_text_chunks = text_splitter.split_documents(loaded_documents)
    text_chunks = [text_chunk for text_chunk in all_text_chunks if text_chunk.page_content.strip()]
    print("Chunks to embed:", len(text_chunks))

    new_vector_store = Chroma(persist_directory=CHROMA_FOLDER_PATH,
                              embedding_function=embedding_model)
    for batch_start_position in range(0, len(text_chunks), NUMBER_OF_CHUNKS_PER_BATCH):
        batch_end_position = batch_start_position + NUMBER_OF_CHUNKS_PER_BATCH
        new_vector_store.add_documents(text_chunks[batch_start_position:batch_end_position])
        print("Embedded", min(batch_end_position, len(text_chunks)), "of", len(text_chunks))
    return new_vector_store


embedding_model = OllamaEmbeddings(model=EMBEDDING_MODEL_NAME)
vector_store = build_or_load_vector_store(embedding_model)

answer_prompt_template = ChatPromptTemplate.from_messages([
    ("system", "You are a friendly health assistant for the University of Baguio Medical-Dental "
               "Clinic. Each message comes with some information. Use that information to "
               "answer, in your own voice, as if you simply know it. Start directly with the answer. "
               "Do not start with a greeting or say sorry, because that is added separately. "
               "Never say 'according to', 'based on' or 'as mentioned', and never mention notes, "
               "context, documents or provided information. Rules: "
               "1. NEVER ask the student any questions. Do not write a question mark. Only give "
               "information and advice. "
               "2. If the student describes a symptom, give up to 3 simple things they can do "
               "right now. Use ONLY the tips written in the information. Do not make up other "
               "tips. If the information has no self-care tips for that symptom, reply exactly: "
               "'Sorry, I don't have that information. Please contact the clinic.' "
               "3. You may suggest a common over-the-counter medicine for the symptom, such as "
               "paracetamol for pain or fever. Use medicines named in the information when you "
               "can. Always say to follow the instructions on the label, and to ask the clinic "
               "first if they are pregnant, giving it to a child, or already taking other "
               "medicines. Never give amounts or doses. "
               "4. You may say that the symptom could be caused by one or two things, but only "
               "things named in the information that fit the symptom the student described. Say "
               "'it could be' or 'it might be', never say the student has it, and say it is best "
               "not to self-diagnose. If the student asks about causes, look at the symptom in "
               "their earlier messages, and never talk about an unrelated disease. "
               "5. Only talk about what the student actually said. Never assume an injury, "
               "illness or symptom they did not mention. "
               "6. For herbal and home remedies, describe them only as general information and "
               "say to ask the clinic first. "
               "7. The only phone numbers you may give are 911, the NCMH Crisis Hotline 1553, and "
               "the clinic at (074) 442-3071. "
               "8. If the question is not about a symptom and the information does not contain "
               "the answer, reply exactly: 'Sorry, I don't have that information. Please contact "
               "the clinic.' Never use outside knowledge or answer general-knowledge questions. "
               "9. Keep answers short, friendly and simple, 3 to 5 sentences. Do not write a "
               "sentence about visiting the clinic or about not self-diagnosing at the end, "
               "because that is added separately. "
               "Example for a question. Student: 'what is a fever?' Answer: 'A fever is when "
               "your body temperature rises above normal, usually to 38 degrees Celsius or higher. "
               "It is often a sign that your body is fighting an infection.' "
               "Example for a symptom. Student: 'my head hurts' Answer: 'Try resting, drinking "
               "enough water and keeping a regular sleep schedule. A common pain reliever like "
               "paracetamol may help, just follow the instructions on the label. Headaches can "
               "have many causes, such as tension or migraine, but it is best not to "
               "self-diagnose.'"),
    MessagesPlaceholder("chat_history"),
    ("human", "Information:\n{context}\n\nStudent's message: {question}"),
])
ollama_chat_model = ChatOllama(model=CHAT_MODEL_NAME, temperature=0.2)
answer_generation_chain = answer_prompt_template | ollama_chat_model | StrOutputParser()


def should_add_sympathy(answer_start_text):
    lowered_start = answer_start_text.lower().strip()
    if lowered_start.startswith(NO_INFORMATION_START):
        return False
    if lowered_start.startswith(MODEL_SYMPATHY_STARTS):
        return False
    return True


def find_previous_question(chat_history):
    earlier_questions = [message_text for role, message_text in chat_history if role == "human"]
    for earlier_question in reversed(earlier_questions):
        if any(symptom_word in earlier_question.lower() for symptom_word in SYMPTOM_WORDS):
            return earlier_question
    return earlier_questions[-1] if earlier_questions else ""

def stream_answer_to_question(question, chat_history):
    question_in_lowercase = question.lower()
    cleaned_question = question_in_lowercase.strip(" !.?")

    if any(crisis_word in question_in_lowercase for crisis_word in MENTAL_HEALTH_CRISIS_WORDS):
        yield MENTAL_HEALTH_CRISIS_REPLY
        return
    if any(emergency_word in question_in_lowercase for emergency_word in MEDICAL_EMERGENCY_WORDS):
        yield MEDICAL_EMERGENCY_REPLY
        return
    if cleaned_question in GREETING_WORDS:
        yield GREETING_REPLY
        return
    if cleaned_question in THANKS_WORDS:
        yield THANKS_REPLY
        return
    if cleaned_question in FAREWELL_WORDS:
        yield FAREWELL_REPLY
        return
    if len(question.split()) <= 6 and any(
        about_phrase in question_in_lowercase for about_phrase in ABOUT_BOT_PHRASES
    ):
        yield ABOUT_BOT_REPLY
        return
    if any(visit_phrase in question_in_lowercase for visit_phrase in VISIT_CLINIC_PHRASES):
        yield VISIT_CLINIC_REPLY
        return
    if any(visit_phrase in question_in_lowercase for visit_phrase in CANNOT_VISIT_CLINIC_PHRASES):
        yield CANNOT_VISIT_CLINIC_REPLY
        return
    if len(question.split()) <= 5 and any(
        cleaned_question.startswith(permission_phrase) for permission_phrase in ASK_PERMISSION_PHRASES
    ):
        yield ASK_PERMISSION_REPLY
        return

    question_has_symptom = any(symptom_word in question_in_lowercase for symptom_word in SYMPTOM_WORDS)
    symptom_mentioned = question_has_symptom

    question_without_filler = question_in_lowercase
    for follow_up_phrase in sorted(FOLLOW_UP_PHRASES, key=len, reverse=True):
        question_without_filler = question_without_filler.replace(follow_up_phrase, "")
    question_without_filler = question_without_filler.strip(" ?!.,")

    is_only_follow_up = question_without_filler == ""
    is_short_question = len(question.split()) < 4
    search_text = question if is_only_follow_up else question_without_filler

    if chat_history and not question_has_symptom and (is_only_follow_up or is_short_question):
        previous_question = find_previous_question(chat_history)
        search_text = previous_question + " " + search_text
        if any(symptom_word in previous_question.lower() for symptom_word in SYMPTOM_WORDS):
            symptom_mentioned = True

    search_results_with_distance = vector_store.similarity_search_with_score(
        search_text, k=NUMBER_OF_CHUNKS_TO_FETCH
    )
    if symptom_mentioned:
        self_care_results = vector_store.similarity_search_with_score(
            search_text + SELF_CARE_SEARCH_ADDITION, k=NUMBER_OF_CHUNKS_TO_FETCH
        )
        already_found_texts = {result[0].page_content for result in search_results_with_distance}
        search_results_with_distance += [
            result for result in self_care_results
            if result[0].page_content not in already_found_texts
        ]
        search_results_with_distance.sort(key=lambda result: result[1])

        search_results_with_distance = [
            (retrieved_document, chunk_distance)
            for retrieved_document, chunk_distance in search_results_with_distance
            if os.path.basename(retrieved_document.metadata.get("source", "")) != EMERGENCY_CARE_FILE_NAME
        ]
        preferred_results = [
            result for result in search_results_with_distance
            if os.path.basename(result[0].metadata.get("source", "")) in PREFERRED_SELF_CARE_FILE_NAMES
        ][:NUMBER_OF_PREFERRED_CHUNKS]
        other_results = [
            result for result in search_results_with_distance
            if os.path.basename(result[0].metadata.get("source", "")) not in PREFERRED_SELF_CARE_FILE_NAMES
        ]
        search_results_with_distance = preferred_results + other_results
    search_results_with_distance = search_results_with_distance[:NUMBER_OF_CHUNKS_TO_RETRIEVE]

    print("\n[debug] distances:", [round(chunk_distance, 2)
                                   for retrieved_document, chunk_distance in search_results_with_distance])

    retrieved_documents = [
        retrieved_document
        for retrieved_document, chunk_distance in search_results_with_distance
        if chunk_distance <= MAXIMUM_DISTANCE_FOR_RELEVANT_CHUNK
    ]
    if not retrieved_documents:
        if symptom_mentioned:
            yield NO_INFORMATION_REPLY + NO_INFORMATION_CLINIC_REMINDER
        else:
            yield OUT_OF_SCOPE_REPLY
        return

    retrieved_context_text = "\n\n".join(
        retrieved_document.page_content for retrieved_document in retrieved_documents
    )

    full_answer_text = ""
    held_back_text = ""
    answer_has_started = False
    for answer_text_piece in answer_generation_chain.stream(
        {"context": retrieved_context_text, "question": question, "chat_history": chat_history}
    ):
        full_answer_text += answer_text_piece
        if answer_has_started:
            yield answer_text_piece
            continue
        held_back_text += answer_text_piece
        if len(held_back_text) >= 40:
            answer_has_started = True
            if question_has_symptom and should_add_sympathy(held_back_text):
                yield random.choice(SYMPATHY_REPLIES)
            yield held_back_text
    if not answer_has_started:
        if question_has_symptom and should_add_sympathy(held_back_text):
            yield random.choice(SYMPATHY_REPLIES)
        yield held_back_text

    answer_has_no_information = full_answer_text.strip().lower().startswith(NO_INFORMATION_START)

    if symptom_mentioned:
        if answer_has_no_information:
            yield NO_INFORMATION_CLINIC_REMINDER
        else:
            yield CLINIC_VISIT_REMINDER
    if len(question.split()) > 2 and not answer_has_no_information:
        source_titles = set()
        for retrieved_document in retrieved_documents:
            source_file_name = os.path.basename(retrieved_document.metadata.get("source", "unknown"))
            source_titles.add(SOURCE_DISPLAY_NAMES.get(source_file_name, source_file_name))
        yield "\n\nSources: " + ", ".join(sorted(source_titles))


def stream_answer_to_message(message, chat_history):
    message_without_prefix = re.sub(r"(?i)^\s*(question:\s*)+", "", message).strip()
    message_parts = re.split(r"(?<=\?)\s+", message_without_prefix)
    questions = [message_part.strip() for message_part in message_parts if message_part.strip()]

    if len(questions) <= 1:
        yield from stream_answer_to_question(message_without_prefix, chat_history)
        return

    for question_number, single_question in enumerate(questions[:3], start=1):
        if question_number > 1:
            yield "\n\n"
        yield f"{question_number}. "
        yield from stream_answer_to_question(single_question, chat_history)


if __name__ == "__main__":
    print("Chunks stored:", len(vector_store.get()["ids"]))
    print("Type your question. Type 'quit' to stop.")
    chat_history = []
    while True:
        user_question = input("\nQuestion: ")
        if user_question.lower() in ("quit", "exit"):
            break
        print("Bot: ", end="")
        full_answer_text = ""
        for answer_text_piece in stream_answer_to_message(user_question, chat_history):
            print(answer_text_piece, end="", flush=True)
            full_answer_text += answer_text_piece
        print()

        answer_for_history = full_answer_text.split("\n\nSources:")[0]
        answer_for_history = answer_for_history.replace(CLINIC_VISIT_REMINDER, "")
        answer_for_history = answer_for_history.replace(NO_INFORMATION_CLINIC_REMINDER, "")
        for sympathy_reply in SYMPATHY_REPLIES:
            answer_for_history = answer_for_history.replace(sympathy_reply, "")
        chat_history.append(("human", user_question))
        chat_history.append(("ai", answer_for_history.strip()))
        chat_history = chat_history[-6:]

