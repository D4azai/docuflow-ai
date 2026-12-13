"""Explicitly launched local worker; no implicit thread in the API server."""
import argparse
import asyncio
import hashlib
import logging
import math

from ai_engine.inference.policy import LABELS, MODEL_VERSION
from backend.app.core.settings import Settings
from backend.app.schemas.prediction import PredictionResponse
from backend.app.services.classification import InvalidUpload, load_classifier
from backend.app.services.supabase import UpstreamFailure
from backend.app.services.uploads import validate_image
from backend.app.services.worker_gateway import IntegrityMismatch, WorkerGateway

logger = logging.getLogger(__name__)


def prediction_payload(prediction):
    result = PredictionResponse.model_validate(prediction.to_dict())
    scores = result.scores
    if (result.model_version != MODEL_VERSION or {s.label for s in scores} != set(LABELS)
            or not math.isclose(sum(s.confidence for s in scores), 1, abs_tol=1e-5)
            or not math.isclose(result.confidence, max(s.confidence for s in scores),
                                abs_tol=1e-7)
            or not any(s.label == result.label and math.isclose(s.confidence, result.confidence,
                       abs_tol=1e-7) for s in scores)
            or not math.isfinite(result.elapsed_ms)):
        raise ValueError("Invalid prediction")
    expected_route = ("auto_archive_candidate" if result.ocr_status == "usable"
                      and result.confidence >= .7 else "review")
    if result.routing != expected_route:
        raise ValueError("Invalid review routing")
    return result.model_dump(mode="json", exclude={"explanation"})


async def process_one(gateway, classifier):
    job = await gateway.claim()
    if job is None:
        return "idle"
    try:
        data = await gateway.download(job)
        if len(data) != job.size_bytes or hashlib.sha256(data).hexdigest() != job.sha256:
            raise IntegrityMismatch("Original checksum mismatch")
        await asyncio.to_thread(validate_image, data, job.media_type)
    except IntegrityMismatch:
        return "failed" if await gateway.fail(job, "integrity_mismatch", False) else "stale"
    except InvalidUpload:
        return "failed" if await gateway.fail(job, "invalid_image", False) else "stale"
    except UpstreamFailure:
        return "retry_or_failed" if await gateway.fail(job, "storage_unavailable", True) else "stale"
    try:
        prediction = await asyncio.to_thread(classifier.predict, data, False)
        payload = prediction_payload(prediction)
    except InvalidUpload:
        return "failed" if await gateway.fail(job, "invalid_image", False) else "stale"
    except Exception as exc:  # noqa: BLE001 -- job boundary, never log private inference details
        logger.error("Inference failed (%s)", type(exc).__name__)
        return "retry_or_failed" if await gateway.fail(job, "inference_failed", True) else "stale"
    # A timeout here may mean success already committed. Do not mark it failed.
    return "succeeded" if await gateway.finish(job, payload) else "stale"


async def run(watch: bool):
    settings = Settings.from_env()
    if not settings.supabase_enabled or not settings.inference_enabled:
        raise ValueError("Enable Supabase and inference explicitly before launching the worker")
    classifier = await asyncio.to_thread(load_classifier, settings)
    gateway = WorkerGateway(settings)
    try:
        while True:
            try:
                outcome = await process_one(gateway, classifier)
                logger.info("Worker outcome: %s", outcome)
            except UpstreamFailure:
                logger.warning("Queue operation unavailable; lease recovery may be required")
                if not watch:
                    return 1
                outcome = "unavailable"
            if not watch:
                return 0 if outcome in ("succeeded", "idle") else 1
            await asyncio.sleep(5 if outcome in ("idle", "unavailable") else 1)
    finally:
        await gateway.close()


def main():
    parser = argparse.ArgumentParser(description="DocuFlow local processing worker")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--once", action="store_true", help="Process at most one job (default)")
    modes.add_argument("--watch", action="store_true", help="Poll until interrupted")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        return asyncio.run(run(args.watch))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # noqa: BLE001 -- CLI boundary, suppress sensitive upstream details
        logger.error("Worker stopped (%s)", type(exc).__name__)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
