import json
import logging
import sys

logger = logging.getLogger("knowledge-search")
logger.setLevel(logging.INFO)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        log_data = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        for field in (
                "event",
                "document_id",
                "generation_id",
                "coordinator",
                "exception_type",
                "error",
        ):
            value = getattr(record, field, None)
            if value is not None:
                log_data[field] = value

        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)

        return json.dumps(log_data, ensure_ascii=False)


def setup_logging():
    if logger.handlers:
        return

    handler = logging.StreamHandler(sys.stdout)

    # formatter = logging.Formatter(
    #     "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    # )
    formatter = JsonFormatter()

    handler.setFormatter(formatter)

    logger.addHandler(handler)
    logger.propagate = False