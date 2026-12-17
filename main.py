"""Start CampusCaption: python main.py   (run.bat does this for you on Windows)."""
from pathlib import Path

import uvicorn

from app.config import get_settings


def download_default_model(cfg) -> None:
    """Fetch the default Parakeet / Nemotron model before the server starts, with progress in the terminal,
    so the first caption is instant. Other models are downloaded by the console when they are chosen."""
    from app.stt.engines import nemotron, parakeet

    engine = {"parakeet": parakeet, "nemotron": nemotron}.get(cfg.stt_local_model)
    if engine is None or not cfg.stt_preload:
        return
    shown = set()

    def progress(p: float, msg: str) -> None:
        pct = int(p * 100) // 5 * 5
        if pct not in shown:
            shown.add(pct)
            print(f"{msg}: {pct}%", flush=True)

    engine.ensure_model(Path(cfg.stt_model_dir), progress)


if __name__ == "__main__":
    cfg = get_settings()
    download_default_model(cfg)
    print(f"CampusCaption: http://127.0.0.1:{cfg.port}/")
    uvicorn.run("app.main:app", host=cfg.host, port=cfg.port)
