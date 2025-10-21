from fastapi import FastAPI
from fastapi.responses import RedirectResponse, JSONResponse
from .api_upload import router as upload_router
from .api_meetings import router as meetings_router
from fastapi.middleware.cors import CORSMiddleware
app = FastAPI(title="Meeting Intelligence API")
app.add_middleware(
CORSMiddleware,
allow_origins=["*"],
allow_methods=["*"],
allow_headers=["*"]
)
app.include_router(upload_router, prefix="/api")
app.include_router(meetings_router, prefix="/api")


@app.get("/")
def root():
    return RedirectResponse(url="/docs")
