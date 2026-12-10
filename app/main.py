from fastapi import Depends, FastAPI
from app.api.routes import public_router, router
from app.core.auth import require_api_key

app = FastAPI(
    title="Claims Adjudication Studio",
    description="AI-powered healthcare claims adjudication system for emerging markets.",
    version="1.0.0",
)

app.include_router(public_router, prefix="/api/v1")
app.include_router(router, prefix="/api/v1", dependencies=[Depends(require_api_key)])


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)