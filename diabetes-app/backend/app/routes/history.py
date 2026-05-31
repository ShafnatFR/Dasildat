from fastapi import APIRouter, Query
from app import database

router = APIRouter(tags=["History"])


@router.get("/history")
async def get_history(limit: int = Query(default=20, ge=1, le=500)):
    records = database.get_history(limit)
    return {"data": records, "total": len(records)}
