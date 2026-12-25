"""Async scrapers for public Eitaa and Bale news channels."""

from .bale import scrape_bale_channel
from .eitaa import scrape_eitaa_channel

__all__ = ["scrape_eitaa_channel", "scrape_bale_channel"]
