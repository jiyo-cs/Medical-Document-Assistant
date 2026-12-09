import ollama

MODEL = "qwen2.5:7b"
UNKNOWN_ANSWER = "I don't know based on the provided documents."


def _message_content(response):
    message = response.get("message") if isinstance(response, dict) else getattr(response, "message", None)
    if isinstance(message, dict):
        return str(message.get("content", "")).strip()
    return str(getattr(message, "content", "")).strip() if message is not None else ""


def _history_messages(chat_history, limit=6):
    cleaned = []
    for item in (chat_history or [])[-limit:]:
        role = item.get("role")
        content = str(item.get("content", "")).strip()
        if role in {"user", "assistant"} and content:
            cleaned.append({"role": role, "content": content})
    return cleaned


def build_search_query(question, chat_history=None):
    question = str(question).strip()
    if not question:
        return ""
    history = _history_messages(chat_history)
    if not history:
        return question
    messages = [{
        "role": "system",
        "content": (
            "Rewrite the latest user question as a concise standalone search query. "
            "Use earlier messages only to resolve references. Do not answer. "
            "Return only the search query."
        ),
    }]
    messages.extend(history)
    messages.append({"role": "user", "content": question})
    response = ollama.chat(model=MODEL, messages=messages, options={"temperature": 0})
    query = _message_content(response)
    return query or question


def generate_answer(question, chunks, chat_history=None):
    if not chunks:
        return {"answer": UNKNOWN_ANSWER, "sources": []}

    context_parts = []
    sources = []
    for number, chunk in enumerate(chunks, start=1):
        source = str(chunk.get("source", "Unknown document"))
        page = chunk.get("page", "?")
        text = str(chunk.get("text", "")).strip()
        if not text:
            continue
        context_parts.append(f"[Document {number} | Source: {source} | Page: {page}]\n{text}")
        reference = {"source": source, "page": page}
        if reference not in sources:
            sources.append(reference)

    if not context_parts:
        return {"answer": UNKNOWN_ANSWER, "sources": []}

    # Keep the prompt bounded to avoid unexpectedly large context windows.
    context = "\n\n".join(context_parts)[:24000]
    history_text = "\n".join(
        f"{m['role']}: {m['content']}" for m in _history_messages(chat_history)
    )
    prompt = f"""You are MedicalRAG, an assistant that answers questions about the user's uploaded documents.

Strict rules:
1. Answer only with information explicitly supported by the document excerpts below.
2. Do not use outside medical knowledge to fill gaps.
3. Never invent diagnoses, symptoms, causes, dosages, or treatments.
4. If the excerpts do not answer the question, reply exactly: {UNKNOWN_ANSWER}
5. Do not diagnose a person or prescribe medication.
6. Be clear, concise, and distinguish facts from uncertainty.
7. Do not claim that a document says something unless it appears in the excerpts.

Recent conversation (for resolving references only):
{history_text}

Document excerpts:
{context}

Question:
{question}

Answer:"""
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.1},
    )
    answer = _message_content(response)
    return {"answer": answer or UNKNOWN_ANSWER, "sources": sources}
