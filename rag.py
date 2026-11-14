import os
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
NUMBER_OF_CHUNKS_TO_RETRIEVE = 3
NUMBER_OF_CHUNKS_PER_BATCH = 16
MAXIMUM_DISTANCE_FOR_RELEVANT_CHUNK = 0.85  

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
MEDICAL_EMERGENCY_WORDS = ["chest pain", "can't breathe", "cannot breathe", "overdose",
                           "unconscious", "severe bleeding", "seizure", "stroke"]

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

SOURCE_DISPLAY_NAMES = {
    "clinic_info.md": "University of Baguio Medical-Dental Clinic (advisory and services slides)",
    "self_care.pdf": "WHO SEARO: Self Care for Health (handbook for community health workers)",
    "healthy-living.pdf": "WHO SEARO: Laying the Foundation for Healthy Living",
    "Know-your-medicines-Article_copy.pdf": "FDA: Medicines in My Home, Know Your Medicines for Colds, Fever, and Pain",
    "Medicines-in-My-Home--Information-for-Students.pdf": "FDA: Medicines in My Home, Information for Students",
    "9789241513081-eng_copy.pdf": "WHO/ICRC: Basic Emergency Care (2018)",
    "9789241516945-eng_copy.pdf": "WHO: Minimum Requirements for IPC Programmes (2019)",
    "9789241549851-eng_copy.pdf": "WHO: Decontamination and Reprocessing of Medical Devices (2016)",
    "WHO-UHL-IHS-IPC-2022.1-eng_copy.pdf": "WHO: Standard Precautions Aide-Memoire (2022)",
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
    ("system", "You are the health information assistant of the University of Baguio "
               "Medical-Dental Clinic. Rules: "
               "1. Answer ONLY from the reference notes below. Never say the words 'context', "
               "'reference notes', 'provided information' or 'documents'. Just answer naturally. "
               "2. Only talk about what the user actually said. Never assume an injury, illness "
               "or symptom they did not mention. "
               "3. Never diagnose or name a likely illness. Never tell the user to take a medicine "
               "or give doses. If asked what a medicine is for, describe it from the notes and "
               "say to ask the clinic physician before taking any medicine. "
               "4. If the user describes a symptom, give only general self-care tips from the "
               "notes and recommend visiting the university clinic, especially if it is severe, "
               "lasts long, or gets worse. "
               "5. Keep answers short, friendly and simple, 3 to 5 sentences. "
               "6. If the reference notes do not contain the answer, reply exactly: "
               "'Sorry, I don't have that information. Please contact the clinic.' "
               "Never use outside knowledge and never answer general-knowledge questions."),
    MessagesPlaceholder("chat_history"),
    ("human", "Reference notes:\n{context}\n\nQuestion: {question}"),
])
ollama_chat_model = ChatOllama(model=CHAT_MODEL_NAME)
answer_generation_chain = answer_prompt_template | ollama_chat_model | StrOutputParser()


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
    if len(question.split()) <= 5 and any(
        cleaned_question.startswith(permission_phrase) for permission_phrase in ASK_PERMISSION_PHRASES
    ):
        yield ASK_PERMISSION_REPLY
        return
    
    search_text = question
    if len(question.split()) < 4 and chat_history:
        previous_user_question = chat_history[-2][1]
        search_text = previous_user_question + " " + question

    search_results_with_distance = vector_store.similarity_search_with_score(
        search_text, k=NUMBER_OF_CHUNKS_TO_RETRIEVE
    )
    print("\n[debug] distances:", [round(chunk_distance, 2)
                                   for retrieved_document, chunk_distance in search_results_with_distance])

    retrieved_documents = [
        retrieved_document
        for retrieved_document, chunk_distance in search_results_with_distance
        if chunk_distance <= MAXIMUM_DISTANCE_FOR_RELEVANT_CHUNK
    ]
    if not retrieved_documents:
        yield OUT_OF_SCOPE_REPLY
        return
    retrieved_context_text = "\n\n".join(
        retrieved_document.page_content for retrieved_document in retrieved_documents
    )

    for answer_text_piece in answer_generation_chain.stream(
        {"context": retrieved_context_text, "question": question, "chat_history": chat_history}
    ):
        yield answer_text_piece

    if len(question.split()) > 2:
        source_titles = set()
        for retrieved_document in retrieved_documents:
            source_file_name = os.path.basename(retrieved_document.metadata.get("source", "unknown"))
            source_titles.add(SOURCE_DISPLAY_NAMES.get(source_file_name, source_file_name))
        yield "\n\nSources: " + ", ".join(sorted(source_titles))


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
        for answer_text_piece in stream_answer_to_question(user_question, chat_history):
            print(answer_text_piece, end="", flush=True)
            full_answer_text += answer_text_piece
        print()

        answer_without_sources = full_answer_text.split("\n\nSources:")[0]
        chat_history.append(("human", user_question))
        chat_history.append(("ai", answer_without_sources))
        chat_history = chat_history[-6:]