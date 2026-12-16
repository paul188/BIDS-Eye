"""
routers/catalogue.py
--------------------
GET /catalogue: what the search covers, for the start page. Public: the page
shows it before anyone signs in, also with GUEST_SEARCH off.
"""

from __future__ import annotations

from fastapi import APIRouter

from routers.deps import AsyncSessionDep
from routers.schemas import Catalogue
from security.rate_limits import Category, rate_limit
from services import catalogue_summary

catalogue_router = APIRouter(prefix="/catalogue", tags=["catalogue"])


@catalogue_router.get("", dependencies=[rate_limit(Category.LIGHT)])
async def catalogue(session: AsyncSessionDep) -> Catalogue:
    """How many OpenNeuro datasets are searched, and when the newest data came in."""
    summary = await catalogue_summary.read(session)
    return Catalogue(datasets=summary.datasets, last_updated=summary.last_updated)
