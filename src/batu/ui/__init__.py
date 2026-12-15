"""Lightweight native UI: static status orb, Windows tray icon, chimes & offline TTS."""
from .chimes import ChimePlayer, SpeechSpeaker
from .tray_orb import ORB_COLORS, StatusOrb, TrayController

__all__ = ["ChimePlayer", "SpeechSpeaker", "ORB_COLORS", "StatusOrb", "TrayController"]
