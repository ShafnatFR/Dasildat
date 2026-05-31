import os
from supabase import create_client, Client
from dotenv import load_dotenv

load_dotenv()

_client: Client | None = None

def get_client() -> Client:
    global _client
    if _client is None:
        url = os.getenv("SUPABASE_URL")
        key = os.getenv("SUPABASE_KEY")
        if not url or not key:
            raise RuntimeError("SUPABASE_URL dan SUPABASE_KEY belum diset di .env")
        _client = create_client(url, key)
    return _client

def save_prediction(data: dict) -> dict:
    client = get_client()
    response = client.table("predictions").insert(data).execute()
    return response.data[0] if response.data else {}

def get_history(limit: int = 20) -> list:
    client = get_client()
    response = (
        client.table("predictions")
        .select("*")
        .order("created_at", desc=True)
        .limit(limit)
        .execute()
    )
    return response.data or []
