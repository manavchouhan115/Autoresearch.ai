from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from main import run_pipeline
import os

app = FastAPI(title="Autoresearch.ai Frontend API")

# Ensure templates directory exists for Jinja
os.makedirs("templates", exist_ok=True)
templates = Jinja2Templates(directory="templates")

class QueryRequest(BaseModel):
    query: str

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    # Serves the gorgeous front-end
    return templates.TemplateResponse(name="index.html", request=request)

@app.post("/api/research")
async def perform_research(req: QueryRequest):
    # Run the entire LangGraph pipeline
    final_report = await run_pipeline(req.query)
    return {"report": final_report}
