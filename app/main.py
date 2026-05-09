import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.interval import IntervalTrigger
from dotenv import load_dotenv
from fastapi import FastAPI

from app.core.database import seed_categories
from app.scrapers.rss import run_all_scrapers
from app.synthesis.synthesis_workflow import run_synthesis_workflow

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger("choto")

scheduler = AsyncIOScheduler(timezone="UTC")
SCRAPE_JOB_ID = "rss_scrape"
SYNTHESIS_JOB_ID = "article_synthesis"


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        await seed_categories()
    except Exception as exc:
        logger.error("Category seeding failed: %s", exc)

    scheduler.add_job(
        run_all_scrapers,
        trigger=IntervalTrigger(minutes=15),
        id=SCRAPE_JOB_ID,
        max_instances=1,
        coalesce=True,
        replace_existing=True,
        next_run_time=datetime.now(timezone.utc),
    )
    
    # Add synthesis job that runs every 1 hour
    scheduler.add_job(
        run_synthesis_job,
        trigger=IntervalTrigger(hours=2),
        id=SYNTHESIS_JOB_ID,
        max_instances=1,
        coalesce=True,
        replace_existing=True,
        next_run_time=datetime.now(timezone.utc),
    )
    
    scheduler.start()
    logger.info("Scheduler started; scrape and synthesis jobs queued.")
    try:
        yield
    finally:
        scheduler.shutdown(wait=False)
        logger.info("Scheduler shut down.")


app = FastAPI(title="Choto", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "ok", "time": datetime.now(timezone.utc).isoformat()}


@app.get("/admin/scheduler")
async def scheduler_status():
    jobs = []
    for job in scheduler.get_jobs():
        jobs.append(
            {
                "id": job.id,
                "name": job.name,
                "next_run_time": job.next_run_time.isoformat() if job.next_run_time else None,
                "trigger": str(job.trigger),
            }
        )
    return {"running": scheduler.running, "jobs": jobs}


@app.post("/admin/scrape-now")
async def scrape_now():
    result = await run_all_scrapers(triggered_by="manual")
    return {"ok": True, "result": result}


async def run_synthesis_job():
    """Run synthesis workflow after RSS scrape completes."""
    logger.info("Starting post-scrape synthesis workflow")
    try:
        result = await run_synthesis_workflow(target_count=10)
        logger.info(
            "Synthesis complete: %d synthesized, %d failed",
            result.get("articles_synthesized", 0),
            result.get("articles_failed", 0),
        )
        return result
    except Exception as exc:
        logger.exception("Synthesis job failed: %s", exc)
        return {"error": str(exc)}


@app.post("/admin/synthesis-now")
async def synthesis_now():
    """Manually trigger synthesis workflow."""
    result = await run_synthesis_job()
    return {"ok": True, "result": result}
