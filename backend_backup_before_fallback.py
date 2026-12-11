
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

    key = os.getenv("GEMINI_API_KEY")

    if not key:
        raise HTTPException(
            status_code=503,
            detail="AI is not configured yet. Add your Gemini API key to the server .env file."
        )

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=key)

        context = retrieve_context(req.message)

        system_instruction = (
            "You are TravelAI, a helpful, conversational AI assistant similar "
            "in interaction style to a general-purpose AI chatbot. "
            "Answer a wide range of questions: education, technology, writing, "
            "science, daily knowledge, and travel. "
            "You are especially knowledgeable and useful about Bangladesh "
            "tourism, destinations, heritage, food, transport, itineraries "
            "and trip budgets. Do not claim to have live internet access or "
            "real-time data unless a connected tool provides it. "
            "For current prices, schedules, weather, opening hours, permits "
            "or safety conditions, explain that these must be verified with "
            "current official/local sources. Never invent facts, citations, "
            "live availability or exact prices. Clearly label estimates. "
            "Use the retrieved Bangladesh notes only when relevant; they are "
            "background context, not a limit on the subjects you can answer. "
            "If a question is unclear, ask one concise follow-up. Be friendly, "
            "direct, and organize longer answers with headings or bullets. "
            f"\n\nOPTIONAL BANGLADESH TRAVEL KNOWLEDGE "
            f"(use only if relevant):\n{context}"
        )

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

        # Retry temporary Gemini overload errors up to 3 times
        result = None

        for attempt in range(3):
            try:
                result = client.models.generate_content(
                    model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=0.7,
                        max_output_tokens=2048,
                    ),
                )

                break


            except Exception as exc:
                error_text = str(exc).upper()

                print(
                    "GEMINI ERROR:",
                    type(exc).__name__,
                    str(exc),
                    flush=True
                )

                if "429" in error_text or "RESOURCE_EXHAUSTED" in error_text:
                    raise HTTPException(
                        status_code=429,
                        detail="Gemini daily API quota has been reached. Please try again after the quota resets or check your Google AI Studio limits."
                    ) from exc

                if "503" in error_text or "UNAVAILABLE" in error_text:
                    raise HTTPException(
                        status_code=503,
                        detail="Gemini is temporarily busy. Please try again later."
                    ) from exc

                raise HTTPException(
                    status_code=502,
                    detail="Gemini request failed. Please check the server logs."
                ) from exc

    except HTTPException:
        raise

    except Exception as exc:
        print("CHAT HANDLER ERROR:", str(exc), flush=True)
        raise HTTPException(
            status_code=500,
            detail="Chat request failed. Please check the server logs."
        ) from exc
