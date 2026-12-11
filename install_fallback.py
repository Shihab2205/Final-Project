
import ast
from pathlib import Path

backend = Path(__file__).with_name("backend.py")
source = backend.read_text(encoding="utf-8")

# Find the exact chatbot function and its line boundaries.
tree = ast.parse(source)
matches = []

for node in ast.walk(tree):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        if node.name != "chat":
            continue

        for dec in node.decorator_list:
            if (
                isinstance(dec, ast.Call)
                and isinstance(dec.func, ast.Attribute)
                and isinstance(dec.func.value, ast.Name)
                and dec.func.value.id == "app"
                and dec.func.attr == "post"
                and dec.args
                and isinstance(dec.args[0], ast.Constant)
                and dec.args[0].value == "/api/chat"
            ):
                matches.append((dec.lineno, node.end_lineno))

if len(matches) != 1:
    print("STOP: Could not identify exactly one chatbot function.")
    raise SystemExit(1)

start, end = matches[0]

# Preserve a second backup before modifying the file.
backup = backend.with_name("backend_before_safe_fallback.py")

if not backup.exists():
    backup.write_text(source, encoding="utf-8")

new_route = r'''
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
'''

lines = source.splitlines(keepends=True)

# Keep every original line before and after the chatbot function.
prefix = "".join(lines[:start - 1])
suffix = "".join(lines[end:])

updated = prefix + new_route.lstrip("\n").rstrip() + "\n" + suffix

# Check the resulting Python code before saving.
ast.parse(updated)

backend.write_text(updated, encoding="utf-8")

print("SUCCESS: Safe Gemini + OpenAI fallback installed.")
print("Other original backend code was preserved.")
print("Original backup: backend_before_safe_fallback.py")

