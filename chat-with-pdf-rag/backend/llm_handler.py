"""Optional OpenAI chat-completion integration."""
import os
from dotenv import load_dotenv
load_dotenv()

def get_llm_status():
    return "OpenAI API connected by environment key." if os.getenv("OPENAI_API_KEY") else "No API key detected — excerpt-based answers are enabled."

def generate_answer(question, context, history=None):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    conversation = "\n".join(f"{m['role']}: {m['content']}" for m in (history or []))
    prompt = f"""You answer questions using only the supplied PDF context. If the answer is not present, clearly say that the uploaded documents do not contain the information. Do not invent facts. Cite sources as [filename, page N].

Previous conversation (for follow-up context):
{conversation or 'None'}

PDF context:
{context}

Question: {question}
Answer:"""
    response = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        messages=[{"role": "system", "content": "Be accurate, concise, and grounded only in the provided PDF excerpts."}, {"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return response.choices[0].message.content
