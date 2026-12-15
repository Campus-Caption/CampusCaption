from pydantic import BaseModel, Field

from app.stt.types import SessionSettings


class CaptionSession(BaseModel):
    session_id: str
    language: str = "de"
    settings: SessionSettings | None = None
    code: str = ""       # short room code students type or scan, e.g. K7P42Q (shown as K7P-42Q)
    join_url: str = ""   # what the QR code opens


class SessionCreate(BaseModel):
    settings: SessionSettings | None = None


class SettingsPatch(BaseModel):
    """Partial update: only the fields that are sent change."""

    local_model: str | None = None
    language: str | None = Field(None, pattern=r"^(auto|[a-z]{2})$")
    polish: bool | None = None
    mic_labels: list[str] | None = None
    diarize: bool | None = None



class VoiceRename(BaseModel):
    name: str = Field(max_length=60)


class VoiceMerge(BaseModel):
    into: int


class DesktopOverlayOptions(BaseModel):
    theme: str | None = Field(None, pattern=r"^(transparent|dark|light|contrast)$")
    size: int | None = Field(None, ge=16, le=160)
    lines: int | None = Field(None, ge=1, le=5)


