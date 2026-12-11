
import os
import re
import time
from pathlib import Path
from typing import List, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.responses import Response
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

app = FastAPI(title="Bangladesh TravelAI API", version="2.0")

# Bangladesh tourism knowledge base
KNOWLEDGE = [
    {
        "title": "Cox's Bazar",
        "keywords": "cox bazar beach himchari inani marine drive seafood",
        "content": "Cox's Bazar is a major coastal destination. A 2–3 day starter plan can include the main beach, Himchari, Inani and Marine Drive. Confirm local transport, beach conditions, weather and accommodation prices before travel."
    },
    {
        "title": "Sundarbans",
        "keywords": "sundarbans mangrove forest khulna mongla boat permit wildlife",
        "content": "The Sundarbans is a mangrove forest ecosystem explored through guided boat trips. Arrange travel with an authorized operator and confirm permits, route, boat safety, meals and overnight arrangements. Wildlife sightings are not guaranteed."
    },
    {
        "title": "Sylhet and Sreemangal",
        "keywords": "sylhet sreemangal tea gardens jaflong bichanakandi wetland",
        "content": "The Sylhet region offers tea gardens, rivers, wetlands and scenic countryside. Sreemangal is associated with tea estates and forest areas. Check rainfall, river levels, access and local transport before day trips."
    },
    {
        "title": "Chattogram Hill Tracts",
        "keywords": "bandarban rangamati hill tracts kaptai lake waterfall security",
        "content": "Bandarban and Rangamati offer hill landscapes, lake scenery and community-based cultural experiences. Access rules and security guidance can change; check current local administration guidance and use authorized local guides and transport."
    },
    {
        "title": "Dhaka heritage",
        "keywords": "dhaka old dhaka lalbagh fort ahsan manzil sadarghat food",
        "content": "Dhaka and Old Dhaka offer historic architecture, markets, riverfront life and food culture. Common heritage stops include Lalbagh Fort, Ahsan Manzil and Sadarghat. Allow extra time for traffic and verify opening hours."
    },
    {
        "title": "Bagerhat and Paharpur",
        "keywords": "bagerhat sixty dome mosque paharpur somapura mahavihara heritage",
        "content": "Bagerhat is known for historic mosque architecture including the Sixty Dome Mosque. Paharpur is known for Somapura Mahavihara, an important Buddhist archaeological site. Check visitor hours and transport before travelling."
    },
    {
        "title": "Food",
        "keywords": "food kacchi biryani ilish hilsa bhuna khichuri bakarkhani fuchka chotpoti shutki",
        "content": "Food ideas include Old Dhaka kacchi biryani, bakarkhani, kebab, chotpoti and fuchka; coastal seafood and shutki; and dishes such as ilish curry, bhuna khichuri and panta bhat. Ask about ingredients and allergies and choose hygienic food vendors."
    },
    {
        "title": "Transport and budget",
        "keywords": "transport bus train flight launch cng price cost budget taka bdt",
        "content": "Transport options include intercity buses, Bangladesh Railway trains, domestic flights, launches/boats, CNG/auto-rickshaws and ride-hailing in operating cities. Indicative ranges shown in this student project are not live quotes; fares vary by route, class, date and operator. Verify directly before booking."
    },
    {
        "title": "Coastal destinations",
        "keywords": "kuakata saint martin inani beach coast sea island",
        "content": "Kuakata is a southern coastal destination. Saint Martin's Island travel is subject to current government permissions and seasonal vessel operations; verify official access rules before planning. Always check weather, sea conditions and local safety advice."
    }
]


class ChatMessage(BaseModel):
    role: Literal["user", "model"]
    text: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: List[ChatMessage] = Field(default_factory=list, max_length=20)


def retrieve_context(question: str, limit: int = 4) -> str:
    terms = set(re.findall(r"[a-zA-Z]+", question.lower()))
    ranked = []

    for item in KNOWLEDGE:
        words = set(
            (
                item["title"] + " " +
                item["keywords"] + " " +
                item["content"]
            ).lower().split()
        )

        score = sum(
            1 for term in terms
            if any(term in word for word in words)
        )

        if score:
            ranked.append((score, item))

    ranked.sort(key=lambda pair: pair[0], reverse=True)

    return "\n".join(
        f"[{item['title']}] {item['content']}"
        for _, item in ranked[:limit]
    ) or "No matching local knowledge entry was found. Be transparent and ask a clarifying question."


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "gemini_configured": bool(os.getenv("GEMINI_API_KEY")),
        "knowledge_entries": len(KNOWLEDGE)
    }


@app.post("/api/chat")
def chat(req: ChatRequest):
    context = retrieve_context(req.message)

    system_instruction = (
        "You are TravelAI, a helpful general-purpose AI assistant. "
        "Answer questions about education, technology, writing, science, "
        "daily knowledge and travel. Be especially helpful about Bangladesh "
        "tourism, destinations, heritage, food, transport, itineraries and "
        "budgets. Never invent live prices, schedules, weather, citations "
        "or availability. Explain when current information needs checking. "
        "Use the Bangladesh knowledge notes only when relevant. "
        "Be friendly, direct and clear. "
        f"\n\nBANGLADESH TRAVEL KNOWLEDGE:\n{context}"
    )

    force_openai = os.getenv(
        "TRAVELAI_FORCE_OPENAI", ""
    ).strip().lower() in {"1", "true", "yes"}

    gemini_key = os.getenv("GEMINI_API_KEY")
    gemini_error = None

    # Try Gemini first unless test mode forces OpenAI.
    if gemini_key and not force_openai:
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=gemini_key)

            contents = []

            for item in req.history[-20:]:
                contents.append({
                    "role": item.role,
                    "parts": [{"text": item.text}]
                })

            contents.append({
                "role": "user",
                "parts": [{"text": req.message}]
            })

            model = os.getenv(
                "GEMINI_MODEL", "gemini-3.8-flash"
            )

            result = client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.7,
                    max_output_tokens=2048,
                ),
            )

            answer = (result.text or "").strip()

            if not answer:
                raise RuntimeError("Gemini returned an empty answer.")

            print("AI PROVIDER: Gemini", flush=True)

            return {"answer": answer, "model": model}

        except Exception as exc:
            gemini_error = str(exc)
            print("GEMINI FAILED:", type(exc).__name__, str(exc), flush=True)

    elif force_openai:
        print("TEST MODE: Trying OpenAI directly.", flush=True)

    else:
        gemini_error = "Gemini API key is missing."

    # Use OpenAI when Gemini fails or is unavailable.
    openai_key = os.getenv("OPENAI_API_KEY")

    if not openai_key:
        raise HTTPException(
            status_code=503,
            detail="Gemini is unavailable and the OpenAI backup key is missing."
        )

    try:
        from openai import OpenAI

        client = OpenAI(api_key=openai_key)
        history = []

        for item in req.history[-20:]:
            history.append({
                "role": (
                    "assistant" if item.role == "model" else "user"
                ),
                "content": item.text
            })

        history.append({
            "role": "user",
            "content": req.message
        })

        model = os.getenv("OPENAI_MODEL", "gpt-6-luna")

        response = client.responses.create(
            model=model,
            instructions=system_instruction,
            input=history,
            max_output_tokens=2048,
        )

        answer = (response.output_text or "").strip()

        if not answer:
            raise RuntimeError("OpenAI returned an empty answer.")

        print("AI PROVIDER: OpenAI fallback", flush=True)

        return {"answer": answer, "model": model}

    except Exception as exc:
        print(
            "OPENAI FALLBACK FAILED:",
            type(exc).__name__,
            str(exc),
            flush=True
        )

        raise HTTPException(
            status_code=503,
            detail="Both AI providers are currently unavailable. Please try again later."
        ) from exc
