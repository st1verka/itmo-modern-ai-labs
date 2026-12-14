from contextlib import asynccontextmanager
from time import perf_counter
from fastapi import FastAPI, HTTPException
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from swagger_ui_bundle import swagger_ui_path
from tokenizers import Tokenizer
from model import Decoder, torch, N


class Schema(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid",
                              str_strip_whitespace=True)


class Prompt(Schema):
    prompt: str = Field(min_length=1, max_length=200)
    max_new_tokens: int = Field(default=16, ge=1, le=64)


class Result(Schema):
    model_config = ConfigDict(str_strip_whitespace=False)
    prompt: str
    continuation: str
    tokens: int = Field(ge=1, le=64)
    inference_ms: float = Field(ge=0)


class Health(Schema):
    status: str
    model_loaded: bool


@asynccontextmanager
async def lifespan(app):
    torch.set_num_threads(1)
    data = torch.load("Scratch.pt", map_location="cpu", weights_only=True)
    state = app.state
    state.model = Decoder()
    state.model.load_state_dict(data["weights"])
    state.model.eval()
    state.vocab = data["vocab"].tolist()
    state.index = {v: i for i, v in enumerate(state.vocab)}
    state.tok = Tokenizer.from_file("tokenizer.json")
    yield


app = FastAPI(title="Tiny Shakespeare", version="1.0", lifespan=lifespan,
              docs_url=None, redoc_url=None)
app.openapi_version = "3.0.3"
app.mount("/static", StaticFiles(directory=swagger_ui_path))


@app.get("/docs", include_in_schema=False)
def docs():
    return get_swagger_ui_html(
        openapi_url="/openapi.json", title="Tiny Shakespeare | Swagger UI",
        swagger_js_url="/static/swagger-ui-bundle.js",
        swagger_css_url="/static/swagger-ui.css",
        swagger_favicon_url="/static/favicon-32x32.png",
        swagger_ui_parameters={"defaultModelsExpandDepth": -1})


@app.get("/health")
def health() -> Health:
    return Health(status="ok", model_loaded=not app.state.model.training)


@app.post("/predict")
@torch.no_grad()
def predict(body: Prompt) -> Result:
    start = perf_counter()
    s = app.state
    try:
        ids = [s.index[i] for i in s.tok.encode(body.prompt).ids]
    except KeyError:
        raise HTTPException(422, "Token outside Tiny Shakespeare vocabulary")
    out = []
    for _ in range(body.max_new_tokens):
        logits = s.model(torch.tensor([ids[-N:]]))
        next_id = logits[0, -1].argmax().item()
        ids.append(next_id)
        out.append(s.vocab[next_id])
    return Result(prompt=body.prompt, continuation=s.tok.decode(out),
                  tokens=len(out), inference_ms=round((perf_counter()-start)*1000, 3))


