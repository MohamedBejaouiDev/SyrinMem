"""
Logging Utilities
================

Centralized logging configuration and utilities.
"""

import logging
import logging.config
import sys
from pathlib import Path
from typing import Optional

def setup_logging(
    level: int = logging.INFO,
    log_file: Optional[str] = None,
    format_string: Optional[str] = None
):
    """
    Setup centralized logging configuration.

    Args:
        level: Logging level
        log_file: Optional log file path
        format_string: Optional custom format string
    """

    if format_string is None:
        format_string = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'

    # Create logs directory
    logs_dir = Path('logs')
    logs_dir.mkdir(exist_ok=True)

    # Configure handlers
    handlers = [logging.StreamHandler(sys.stdout)]

    if log_file:
        handlers.append(logging.FileHandler(logs_dir / log_file))

    # Setup logging
    logging.basicConfig(
        level=level,
        format=format_string,
        handlers=handlers
    )

    # Set third-party loggers to WARNING to reduce noise
    logging.getLogger('matplotlib').setLevel(logging.WARNING)
    logging.getLogger('urllib3').setLevel(logging.WARNING)
    logging.getLogger('requests').setLevel(logging.WARNING)

def get_logger(name: str) -> logging.Logger:
    """
    Get logger instance.

    Args:
        name: Logger name

    Returns:
        Logger instance
    """
    return logging.getLogger(name)

class PerformanceLogger:
    """Logger for performance monitoring."""

    def __init__(self, name: str):
        """Initialize performance logger."""
        self.logger = get_logger(f"performance.{name}")

    def log_execution_time(self, function_name: str, execution_time: float):
        """Log function execution time."""
        self.logger.info(f"{function_name} executed in {execution_time:.4f} seconds")

    def log_memory_usage(self, function_name: str, memory_mb: float):
        """Log memory usage."""
        self.logger.info(f"{function_name} used {memory_mb:.2f} MB memory")

    def log_data_size(self, data_name: str, size_info: str):
        """Log data size information."""
        self.logger.info(f"{data_name} size: {size_info}")
